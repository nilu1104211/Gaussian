"""Train the 98-parameter geometry head on the original repaired weld partition."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from fluid18_refine.metrics import curves, measure, summarize
from fluid19.common import (ROOT, digest, exclusive, guard_config, read, save_checkpoint,
                            save_json, seed, stamp)
from fluid19.refinement import weld_rows
from fluid21.head import FORMAT, GeometryHead, prepare
from fluid21.loss import prepare_target
from fluid21.train import choose, movement, publish, source_id, train_epoch

from .backbone import BASE, B_SHA, PRIOR_SHA, load_prior, materialize, read_inputs
from .evaluation import evaluate

OUTPUT = ROOT / "compare/phys-liquid-runs/weld21-v1"


def setup(row, weights, split):
    row["prep"] = prepare(*read_inputs(row), weights)
    if split == "train":
        prepare_target(row)
    elif split == "val":
        ids = np.sort(np.random.default_rng(row["seed"]).choice(8192, 1024, replace=False))
        row["sites"] = row["sr"][ids]
        row["truth"] = curves(row["sr"], row["sites"], row["radii"])
        row["baseline"] = measure(row, row["prep"][0].numpy())


def validate(head, rows, pool):
    """All weld frames have equal weight, even for unequal temporal groups."""
    @torch.inference_mode()
    def one(row):
        ref_cd, ref_size, ref = row["baseline"]
        cd, size, err = (row["baseline"] if head is None else
                         measure(row, head(row["prep"]).numpy()))
        mask = row["mask"] & np.isfinite(ref).all(0) & np.isfinite(err).all(0)
        if mask.sum() < 717:
            raise ValueError("Too few paired weld curvature sites: " + row["id"])
        return dict(group=row["group"], sites=int(mask.sum()), CD_x1000=cd,
                    MCFE=float(err[:, mask].mean()), extent_RMSE_percent=size,
                    fixed_CD_x1000=ref_cd, fixed_MCFE=float(ref[:, mask].mean()),
                    fixed_extent_RMSE_percent=ref_size)

    return summarize("weld", list(pool.map(one, rows)))


def fit(dest, cfg, train, val, pool, weights, state):
    head = GeometryHead(weights)
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg["lr"])
    if state is None:
        zero = dict(epoch=0, train_cd=None, train_surface=None, train_extent=None,
                    **movement(head), **validate(None, val, pool))
        state = dict(config=cfg, history=[zero], best=None)
        print("Initial weld support_rank", zero, flush=True)
    else:
        head.load_state_dict(state["final"]["head"])
        optimizer.load_state_dict(state["adam"])
        print("Resume after epoch", state["final"]["epoch"], flush=True)

    for epoch in range(len(state["history"]), cfg["epochs"]+1):
        cd, surface, extent = train_epoch(head, optimizer, train, pool, cfg, epoch)
        changes = movement(head)
        if epoch == 1 and any(v == 0 for v in changes.values()):
            raise RuntimeError(f"Inactive branch: {changes}")
        item = dict(epoch=epoch, train_cd=cd, train_surface=surface, train_extent=extent,
                    **changes, **validate(head.eval(), val, pool))
        current = dict(format=FORMAT, config=cfg, epoch=epoch, metrics=item,
                       head={k: v.clone() for k, v in head.state_dict().items()})
        state["history"].append(item)
        state.update(best=choose(state["best"], current), final=current, adam=optimizer.state_dict())
        save_checkpoint(dest/"last.pth", state)
        publish(dest, state)
        print(f"Epoch {epoch}/{cfg['epochs']}  CDx1000={item['CD_x1000']:.8f}  "
              f"MCFE={item['MCFE']:.8f}  extent={item['extent_RMSE_percent']:.8f}%  "
              f"best={state['best']['epoch']}", flush=True)
    return state


def check_state(state, cfg):
    history = state["history"]
    n = len(history)-1
    if (state["config"] != cfg or not 1 <= n <= cfg["epochs"]
            or [m["epoch"] for m in history] != list(range(n+1))
            or any(m["frames"] != (2 if cfg["smoke"] else 81) for m in history)):
        raise ValueError("Incompatible weld checkpoint or incomplete validation")
    winner = min(history[1:], key=lambda m: m["CD_x1000"])
    for key, metrics in (("best", winner), ("final", history[-1])):
        obj = state[key]
        if (obj["config"] != cfg or obj["format"] != FORMAT or obj["metrics"] != metrics
                or obj["epoch"] != metrics["epoch"]):
            raise ValueError(f"Invalid {key} weld selection")


def prepare_rows(split, samples, dest, pool, weights):
    rows = materialize(split, samples, dest)
    for i, _ in enumerate(pool.map(lambda row: setup(row, weights, split), rows), 1):
        if i == 1 or i % 100 == 0 or i == len(rows):
            print("Prepared", split, i, "/", len(rows), flush=True)
    return rows


def run(args, out):
    check = args.check_only
    if args.test:
        for name in ("protocol.json", "per_frame.csv", "errors.npz"):
            if not (BASE/"test"/name).is_file():
                raise FileNotFoundError(f"Restore {BASE/'test'/name} or omit --test to train only")
    weights = load_prior()
    print("Checking weld train/val and frozen B75", args.root, flush=True)
    train_data = weld_rows(args.root, "train", 8 if check else None)
    val_data = weld_rows(args.root, "val", 2 if check else None)
    seen = {r["id"] for r in train_data + val_data}
    if len(seen) != len(train_data)+len(val_data):
        raise ValueError("Training and validation frames overlap")
    splits = dict(train=digest(args.root/"train/whole_4x.h5"), val=digest(args.root/"val/eval_4x.h5"))
    if splits != read(BASE/"refine/config.json")["splits"]:
        raise ValueError("Weld training or validation data differ from the original run")
    files = [p for p in (ROOT/"weld21").glob("*.py") if not p.name.startswith("test")]
    files.extend(ROOT/p for p in ("fluid19/data19.py", "fluid19/refinement.py", "fluid19/join_fluid.py",
                                  "weld5c/weldset.py", "fluid18_refine/train.py",
                                  "compare/phys_liquid/fluid_test_common.py", "weld5c/checksums.txt"))
    cfg = dict(protocol=FORMAT, dataset="weld", backbone_sha256=B_SHA, head_sha256=PRIOR_SHA,
               epochs=1 if check else args.epochs, seed=42, batch=8, lr=args.lr, smoke=check,
               surface_weight=args.surface_weight, extent_weight=args.extent_weight,
               splits=splits, code=stamp(files), geometry_code=source_id(),
               aggregation="equal frame weights", loss="CD + weighted tangent-plane MSE + span RMSE")
    dest = out/"refine"
    with exclusive(dest), ThreadPoolExecutor(args.workers) as pool:
        guard_config(dest, cfg)
        last = dest/"last.pth"
        state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
        if state is not None:
            check_state(state, cfg)
        elif (dest/"best.pth").exists():
            raise ValueError("Missing last.pth for existing weld run")
        val = prepare_rows("val", val_data, dest, pool, weights)
        if state is None or len(state["history"]) <= cfg["epochs"]:
            train = prepare_rows("train", train_data, dest, pool, weights)
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            seed(cfg["seed"])
            state = fit(dest, cfg, train, val, pool, weights, state)
            del train
        check_state(state, cfg)
        publish(dest, state)
        save_checkpoint(dest/"final.pth", state["final"])
        rec = read(dest/"selection.json")
        if rec["completed_epochs"] != cfg["epochs"] or digest(dest/"best.pth") != rec["sha256"]:
            raise ValueError("Weld selection incomplete")
        selected = torch.load(dest/"best.pth", map_location="cpu", weights_only=True)
        if selected["config"] != cfg or selected["metrics"] != rec["validation"]:
            raise ValueError("Saved weld weights disagree with the selected run")
        best = GeometryHead(weights).eval().requires_grad_(False)
        best.load_state_dict(selected["head"], strict=True)
        print("Selected by validation CD: epoch", rec["best_epoch"], flush=True)
        summary = evaluate(val, out/"val", best, args.workers)
        scores = {r["model"]: r["CD_x1000"] for r in summary}
        for key, ref in (("initial", rec["initial"]), ("best", rec["validation"])):
            if not np.isclose(scores[key], ref["CD_x1000"], rtol=0., atol=1.e-10):
                raise ValueError("Joint evaluation disagrees with validation CD for " + key)
        print("Validation", summary, flush=True)
        if args.test and not check:
            test_data = weld_rows(args.root, "test")
            if seen.intersection(r["id"] for r in test_data):
                raise ValueError("Test overlap with train or validation")
            rows = prepare_rows("test", test_data, dest, pool, weights)
            target = out/"test"
            results = evaluate(rows, target, best, args.workers, archive=BASE/"test")
            protocol = read(target/"protocol.json")
            protocol.update(selected_epoch=rec["best_epoch"], selected_sha256=rec["sha256"],
                            test_surface_sha256=digest(args.root/"test/eval_4x.h5"),
                            criterion=rec["criterion"], validation_CD_x1000=scores["best"])
            save_json(target/"protocol.json", protocol)
            print("Test", results, flush=True)
        print("CHECK OK" if check else f"DONE {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1.e-4)
    p.add_argument("--surface-weight", type=float, default=.5)
    p.add_argument("--extent-weight", type=float, default=.002)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--check-only", action="store_true", help="Temporary training batch and 2 validation frames")
    choice.add_argument("--test", action="store_true", help="After selection, score the 82 frames with archived baselines")
    args = p.parse_args()
    if (min(args.epochs, args.workers) < 1 or not 0 < args.lr < float("inf")
            or not all(0 <= x < float("inf") for x in (args.surface_weight, args.extent_weight))):
        p.error("Check epochs, workers, learning rate and loss weights")
    if args.root is None:
        candidates = [d/"weld5c_v1" for d in (ROOT.parent, ROOT/"data", ROOT, ROOT.parent/"data")]
        args.root = next((d for d in candidates if (d/"train/whole_4x.h5").is_file()), None)
        if args.root is None:
            p.error("No weld5c_v1. Provide --root /path/to/weld5c_v1")
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    if args.check_only:
        with TemporaryDirectory(prefix="weld21-check-") as tmp:
            run(args, Path(tmp))
    else:
        run(args, args.out)


if __name__ == "__main__":
    main()
