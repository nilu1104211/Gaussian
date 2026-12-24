"""Tune one shared boundary architecture independently on the weld and fluid partitions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from fluid18_refine.metrics import curves, measure
from fluid19.common import (ROOT, digest, exclusive, guard_config, read, save_checkpoint,
                            save_json, save_rows, seed, stamp)
from fluid21.loss import prepare_target
from fluid21.train import choose, publish, source_id, validate as fluid_validate
from weld21.train import validate as weld_validate

from refine22.data import B_SHA, RUNS, PREVIOUS, load_test, iter_cached
from refine22.evaluation import evaluate
from refine22.head import PARENTS, previous_head
from .audit import ACTIONS, audit
from .head import FORMAT, DirectionHead, load_head
from .labels import BOUNDS_SHA, load_data
from .loss import targets, balance, train_epoch

OUTPUT = RUNS/"refine23-v1"
TOLERANCE = .10
COUNTS = {"weld": (650, 81, 82), "fluid": (6247, 810, 732)}
VALIDATE = {"weld": weld_validate, "fluid": fluid_validate}


def config(args, domain, splits):
    files = [p for folder in ("refine23", "refine22", "weld21") for p in (ROOT/folder).glob("*.py")
             if not p.name.startswith("test")]
    files.extend(ROOT/p for p in ("fluid19/data19.py", "fluid19/refinement.py", "fluid19/join_fluid.py",
                                  "fluid19/fluid_test.py", "weld5c/weldset.py", "fluid18_refine/train.py",
                                  "compare/phys_liquid/fluid_test_common.py", "weld5c/checksums.txt"))
    return dict(protocol=FORMAT, dataset=domain, backbone_sha256=B_SHA[domain],
                parent_epoch=PARENTS[domain][0], parent_sha256=PARENTS[domain][1],
                code=stamp(files), geometry_code=source_id(), splits=splits,
                box_source=BOUNDS_SHA if domain=="weld" else "reference mesh vertices in faces",
                epochs=1 if args.check_only else args.epochs, seed=42, batch=8,
                lr=args.weld_lr if domain=="weld" else args.fluid_lr,
                smoke=args.check_only, surface_weight=.5, extent_weight=.002,
                direction_weight=1.e-5, tolerance_spacing=TOLERANCE,
                loss="CD + weighted tangent-plane MSE + calibrated full-surface span RMSE + face CE",
                aggregation="equal frames" if domain=="weld" else "equal sequences")


def prepare_rows(domain, split, samples, dest, head, pool, workers):
    def one(job):
        row, inputs = job
        prep = head.prepare(*inputs)
        if split == "train":
            prepare_target(row)
            return dict(id=row["id"], prep=prep, factor=row["factor"], loss_target=row["loss_target"],
                        labels=targets(prep, row["bounds"], TOLERANCE))
        row["prep"] = prep
        if split == "val":
            indices = np.sort(np.random.default_rng(row["seed"]).choice(8192, 1024, replace=False))
            row["sites"] = row["sr"][indices]
            row["truth"] = curves(row["sr"], row["sites"], row["radii"])
            row["baseline"] = measure(row, prep[0].numpy())
        return row

    it = iter_cached(domain, split, samples, dest)
    rows = []
    while True:
        chunk = list(islice(it, workers*2))
        if not chunk:
            break
        rows.extend(pool.map(one, chunk))
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate {split} frames")
    print(domain, "prepared", split, len(rows), flush=True)
    return rows


def check_state(state, cfg, head):
    history = state["history"]
    n = len(history)-1
    frames = 2 if cfg["smoke"] else COUNTS[cfg["dataset"]][1]
    if (state["config"] != cfg or not 1 <= n <= cfg["epochs"]
            or [m["epoch"] for m in history] != list(range(n+1))
            or any(m["frames"] != frames or not np.isfinite(m["CD_x1000"]) for m in history)):
        raise ValueError("Incompatible run or incomplete validation")
    winner = min(history[1:], key=lambda m: m["CD_x1000"])
    for key, metrics in (("best", winner), ("final", history[-1])):
        obj = state[key]
        if (obj["config"] != cfg or obj["format"] != FORMAT or obj["metrics"] != metrics
                or obj["epoch"] != metrics["epoch"]
                or obj["head"].keys() != head.state_dict().keys()
                or any(v.shape != head.state_dict()[k].shape or not torch.isfinite(v).all()
                       for k, v in obj["head"].items())
                or (obj["head"]["scale"] <= 0).any()
                or any(not torch.equal(obj["head"]["prior."+k], val)
                       for k,val in head.prior.state_dict().items())):
            raise ValueError(f"Invalid {key} or changed frozen model")


def fit(head, dest, cfg, train, val, pool, state=None):
    domain = cfg["dataset"]
    validate = VALIDATE[domain]
    head.calibrate(train)
    counts, weights = balance(train)
    step_cfg = dict(cfg, class_weights=weights.tolist())
    info = dict(labels=dict(zip(ACTIONS, counts)), ignored=len(train)*6-sum(counts),
                weights=dict(zip(ACTIONS, weights.tolist())), tolerance_spacing=TOLERANCE)
    save_json(dest/"directions_train.json", info)
    print(domain, "training labels", info, flush=True)
    optimizer = torch.optim.Adam(head.classifier.parameters(), lr=cfg["lr"])

    def record(epoch, terms):
        return dict(epoch=epoch, train_cd=terms[0], train_surface=terms[1], train_extent=terms[2],
                    train_direction_ce=terms[3],
                    boundary_norm=torch.cat([p.detach().flatten() for p in head.classifier.parameters()]).norm().item(),
                    **validate(head.eval(), val, pool))

    if state is None:
        zero = record(0, (None,)*4)
        if zero["CD_x1000"] != zero["fixed_CD_x1000"]:
            raise RuntimeError("Epoch zero disagrees with the frozen prediction")
        state = dict(config=cfg, history=[zero], best=None)
        save_rows(dest/"epochs.csv", [zero])
        print(domain, "previous", zero, flush=True)
    else:
        if any(not torch.equal(state["final"]["head"][k], getattr(head, k)) for k in ("center", "scale")):
            raise ValueError("Training feature normalization changed during resume")
        head.load_state_dict(state["final"]["head"])
        optimizer.load_state_dict(state["adam"])
        print(domain, "resume after epoch", len(state["history"])-1, flush=True)
    for epoch in range(len(state["history"]), cfg["epochs"]+1):
        start = time.monotonic()
        item = record(epoch, train_epoch(head, optimizer, train, pool, step_cfg, epoch))
        if epoch == 1 and not item["boundary_norm"] > 0:
            raise ValueError("Boundary branch received no updates")
        current = dict(format=FORMAT, config=cfg, epoch=epoch, metrics=item,
                       head={k: v.clone() for k, v in head.state_dict().items()})
        state["history"].append(item)
        state.update(best=choose(state["best"], current), final=current, adam=optimizer.state_dict())
        save_checkpoint(dest/"last.pth", state)
        publish(dest, state)
        print(f"{domain} epoch {epoch}/{cfg['epochs']} CDx1000={item['CD_x1000']:.8f} "
              f"MCFE={item['MCFE']:.8f} extent={item['extent_RMSE_percent']:.8f}% "
              f"best={state['best']['epoch']}  {time.monotonic()-start:.1f}s", flush=True)
    return state


def run(args, domain, root, output):
    out = output/domain
    dest = out/"refine"
    print(domain, "checking partition and selected parent", root, flush=True)
    head = DirectionHead(previous_head(domain))
    train_data, val_data, splits = load_data(domain, root, args.check_only)
    cfg = config(args, domain, splits)
    if (len(train_data), len(val_data)) != ((8, 2) if args.check_only else COUNTS[domain][:2]):
        raise ValueError("Unexpected partition lengths")
    with exclusive(dest), ThreadPoolExecutor(args.workers) as pool:
        guard_config(dest, cfg)
        last = dest/"last.pth"
        state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
        if state is not None:
            check_state(state, cfg, head)
        elif (dest/"best.pth").exists():
            raise ValueError("Missing last.pth for existing refinement")
        val = prepare_rows(domain, "val", val_data, dest, head, pool, args.workers)
        if state is None or len(state["history"]) <= cfg["epochs"]:
            train = prepare_rows(domain, "train", train_data, dest, head, pool, args.workers)
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            seed(cfg["seed"])
            state = fit(head, dest, cfg, train, val, pool, state)
            del train
        check_state(state, cfg, DirectionHead(previous_head(domain)))
        publish(dest, state)
        save_checkpoint(dest/"final.pth", state["final"])
        rec = read(dest/"selection.json")
        if rec["completed_epochs"] != cfg["epochs"] or digest(dest/"best.pth") != rec["sha256"]:
            raise ValueError("Incomplete selection")
        chosen = load_head(dest/"best.pth", domain)
        print(domain, "selected by validation CD", rec["best_epoch"], flush=True)
        summary = evaluate(domain, val, out/"val", chosen, args.workers)
        scores = {r["model"]: r["CD_x1000"] for r in summary}
        for key, ref in (("previous", rec["initial"]), ("best", rec["validation"])):
            if not np.isclose(scores[key], ref["CD_x1000"], rtol=0., atol=1.e-10):
                raise ValueError("Joint evaluation disagrees with validation CD for "+key)
        print(domain, "validation", summary, flush=True)
        directions = audit(domain, root, "val", val, chosen, out/"val")
        print(domain, "validation face decisions", directions["active_face_decisions"], flush=True)
        del val
        if args.test and not args.check_only:
            test = prepare_rows(domain, "test", load_test(domain, root), dest, chosen, pool, args.workers)
            if domain == "fluid":
                if {r["group"] for r in test} & (set(train_data.calibration) | set(val_data.calibration)):
                    raise ValueError("Fluid test sequence overlaps training or validation")
            elif {r["id"] for r in test} & {r["id"] for r in train_data+val_data}:
                raise ValueError("Weld test overlaps training or validation")
            results = evaluate(domain, test, out/"test", chosen, args.workers, test=True)
            directions = audit(domain, root, "test", test, chosen, out/"test")
            print(domain, "test face decisions", directions["active_face_decisions"], flush=True)
            path = out/"test/protocol.json"
            protocol = read(path)
            protocol.update(model_format=FORMAT, selected_epoch=rec["best_epoch"], selected_sha256=rec["sha256"],
                            validation_CD_x1000=scores["best"], backbone_sha256=B_SHA[domain],
                            parent_sha256=cfg["parent_sha256"], criterion=rec["criterion"])
            for filename in ("directions.csv", "direction_summary.json"):
                protocol["tables"][filename] = digest(path.parent/filename)
            save_json(path, protocol)
            print(domain, "test", results, flush=True)
    print(domain, "CHECK OK" if args.check_only else f"DONE {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=("both", "weld", "fluid"), default="both")
    p.add_argument("--out", type=Path, default=OUTPUT)
    p.add_argument("--weld-root", type=Path)
    p.add_argument("--fluid-root", type=Path, default=ROOT.parent/"fluid_resampling/processed")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--weld-lr", type=float, default=3.e-3)
    p.add_argument("--fluid-lr", type=float, default=5.e-6)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--test", action="store_true", help="Score each selected checkpoint on the test split")
    group.add_argument("--check-only", action="store_true", help="Temporary update on 8 train and 2 validation frames")
    args = p.parse_args()
    if (min(args.epochs, args.workers)<1 or
            not all(0 < lr < float("inf") for lr in (args.fluid_lr, args.weld_lr))):
        p.error("Check epochs, workers and learning rates")
    if args.weld_root is None:
        args.weld_root = next((d/"weld5c_v1" for d in (ROOT.parent, ROOT/"data", ROOT, ROOT.parent/"data")
                               if (d/"weld5c_v1/train/whole_4x.h5").is_file()), ROOT.parent/"weld5c_v1")
    if any(d.resolve() in [args.out.resolve(), *args.out.resolve().parents] for d in (*PREVIOUS.values(), RUNS/"refine22-v1")):
        p.error("Choose a separate output directory")
    # The upstream B implementation reads sys.argv at import time.
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    domains = ("weld", "fluid") if args.only == "both" else (args.only,)
    for domain in domains:
        root = args.weld_root if domain=="weld" else args.fluid_root
        if args.check_only:
            with TemporaryDirectory(prefix="refine23-") as tmp:
                run(args, domain, root, Path(tmp))
        else:
            run(args, domain, root, args.out)
    print("CHECK OK" if args.check_only else "DONE refine23", flush=True)


if __name__ == "__main__":
    main()
