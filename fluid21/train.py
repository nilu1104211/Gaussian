"""Twenty epochs of full-frame Phys-Liquid refinement with a frozen B50."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from fluid18_refine.datasets import load_split
from fluid18_refine.metrics import curves, measure, summarize
from fluid19.common import (ROOT, digest, exclusive, guard_config, save_checkpoint, save_json,
                            save_rows, seed, stamp)
from fluid20_cross.inference import HEAD, HEAD_SHA, load_weights

from .cache import B_SHA, materialize, read_inputs
from .evaluation import evaluate
from .head import FORMAT, GeometryHead, prepare
from .loss import loss_terms, prepare_target

OUTPUT = ROOT/"compare/phys-liquid-runs/fluid21-v1"


def source_id():
    files = [p for p in (ROOT/"fluid21").glob("*.py") if not p.name.startswith("test")]
    for folder, names in [
            ("fluid20_cross", ("inference", "refine", "boundary")),
            ("fluid20", ("refine", "simple", "features")),
            ("fluid18_refine", ("datasets", "metrics", "backbone")),
            ("fluid19", ("common", "evaluate")),
            ("weld5c_tune", ("post", "surface_post")),
            ("our/PUCRN-Fluid", ("frame", "fluid10_direction")),
            ("compare", ("evaluate_pugaussian_protocol", "phys_liquid/geometry_metrics"))]:
        files.extend(ROOT/folder/(name+".py") for name in names)
    files.extend((ROOT/"our/PUCRN-Fluid/network").glob("*.py"))
    return stamp(files)


def setup(row, weights, training):
    row["prep"] = prepare(*read_inputs(row), weights)
    if training:
        prepare_target(row)
    else:
        ids = np.sort(np.random.default_rng(row["seed"]).choice(8192, 1024, replace=False))
        row["sites"] = row["sr"][ids]
        row["truth"] = curves(row["sr"], row["sites"], row["radii"])
        row["baseline"] = measure(row, row["prep"][0].numpy())


def validate(head, val, pool):
    @torch.inference_mode()
    def one(row):
        ref_cd, ref_size, ref = row["baseline"]
        if head is None:
            cd, size, err = row["baseline"]
        else:
            cd, size, err = measure(row, head(row["prep"]).numpy())
        mask = np.isfinite(ref).all(0) & np.isfinite(err).all(0)
        if mask.sum() < 717:
            raise ValueError("Too few paired curvature sites: "+row["id"])
        return dict(group=row["group"], sites=int(mask.sum()), CD_x1000=cd,
                    MCFE=float(err[:, mask].mean()), extent_RMSE_percent=size,
                    fixed_CD_x1000=ref_cd, fixed_MCFE=float(ref[:, mask].mean()),
                    fixed_extent_RMSE_percent=ref_size)

    return summarize("fluid", list(pool.map(one, val)))


def train_epoch(head, optimizer, rows, pool, cfg, epoch):
    def one(i):
        row = rows[i]
        return loss_terms(head(row["prep"]), row)

    head.train()
    order = np.random.default_rng(cfg["seed"]+epoch).permutation(len(rows))
    weights = torch.tensor([1., cfg["surface_weight"], cfg["extent_weight"]])
    total = np.zeros(3)
    for start in range(0, len(rows), cfg["batch"]):
        ids = order[start:start+cfg["batch"]]
        optimizer.zero_grad(set_to_none=True)
        terms = torch.stack(list(pool.map(one, ids))).mean(0)
        loss = terms @ weights
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        total += len(ids)*terms.detach().numpy()
        if (start+len(ids)) % 800 == 0:
            print("epoch", epoch, "train", start+len(ids), "/", len(rows), flush=True)
    return (total / len(rows)).tolist()


def choose(best, current):
    """CD alone, earliest epoch wins ties. Epoch zero is a reference."""
    if current["epoch"] < 1:
        raise ValueError("The reference cannot enter checkpoint selection")
    if best is None or current["metrics"]["CD_x1000"] < best["metrics"]["CD_x1000"]:
        return current
    return best


def movement(head):
    """Parameter changes relative to the inherited head, one norm per control."""
    with torch.no_grad():
        gain = torch.cat((head.gain.weight-head.initial_w,
                          (head.gain.bias-head.initial_b)[:, None]), dim=1)
        return dict(tangent_change=gain[0].norm().item(), normal_change=gain[1].norm().item(),
                    cross_change=torch.cat([p.flatten() for p in head.cross.parameters()]).norm().item(),
                    boundary_change=torch.cat([p.flatten() for p in head.boundary.parameters()]).norm().item())


def publish(dest, state):
    history, best = state["history"], state["best"]
    save_rows(dest/"epochs.csv", history)
    save_checkpoint(dest/"best.pth", best)
    save_json(dest/"selection.json", dict(completed_epochs=history[-1]["epoch"],
              criterion="minimum validation CD_x1000 over epochs 1..completed_epochs, earliest tie",
              best_epoch=best["epoch"], validation=best["metrics"], initial=history[0],
              improved_cd=best["metrics"]["CD_x1000"] < history[0]["CD_x1000"],
              sha256=digest(dest/"best.pth")))


def fit(dest, cfg, train, val, pool, initial, state=None):
    head = GeometryHead(initial)
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg["lr"])
    if state is None:
        zero = dict(epoch=0, train_cd=None, train_surface=None, train_extent=None,
                    **movement(head), **validate(None, val, pool))
        state = dict(config=cfg, history=[zero], best=None)
        save_rows(dest/"epochs.csv", [zero])
        print("Initial support_rank", zero, flush=True)
    else:
        head.load_state_dict(state["final"]["head"])
        optimizer.load_state_dict(state["adam"])
        print("Resuming after epoch", state["final"]["epoch"], flush=True)

    for epoch in range(len(state["history"]), cfg["epochs"]+1):
        start = time.monotonic()
        cd, surface, extent = train_epoch(head, optimizer, train, pool, cfg, epoch)
        changes = movement(head)
        if epoch == 1 and any(v == 0 for v in changes.values()):
            raise RuntimeError(f"Inactive refinement branch: {changes}")
        item = dict(epoch=epoch, train_cd=cd, train_surface=surface, train_extent=extent,
                    **changes, **validate(head.eval(), val, pool))
        current = dict(format=FORMAT, config=cfg, epoch=epoch, metrics=item,
                       head={k:v.clone() for k,v in head.state_dict().items()})
        state["history"].append(item)
        state.update(best=choose(state["best"], current), final=current, adam=optimizer.state_dict())
        save_checkpoint(dest/"last.pth", state)
        publish(dest, state)
        print(f"Epoch {epoch}/{cfg['epochs']}  CDx1000={item['CD_x1000']:.8f}  "
              f"MCFE={item['MCFE']:.8f}  extent={item['extent_RMSE_percent']:.8f}%  "
              f"best={state['best']['epoch']}  {time.monotonic()-start:.1f}s", flush=True)
    return state


def run(args, out):
    check = args.check_only
    weights = load_weights()
    prior = torch.load(HEAD, map_location="cpu", weights_only=True)
    if (prior["epoch"] != 20 or prior["config"]["backbone_sha256"] != B_SHA
            or prior["config"]["smoke"]):
        raise ValueError("Expected the original selected Fluid20 refinement")
    print("Checking Phys-Liquid data and Fluid20 initialization", args.root, flush=True)
    train_data = load_split("fluid", "train", args.root, 8 if check else None)
    val_data = load_split("fluid", "val", args.root, 2 if check else None)
    if set(train_data.calibration) & set(val_data.calibration):
        raise ValueError("Training and validation sequences overlap")
    splits = dict(train=train_data.fingerprint, val=val_data.fingerprint)
    if not check and splits != prior["config"]["splits"]:
        raise ValueError("Training or validation split differs from Fluid20")
    cfg = dict(protocol=FORMAT, dataset="fluid", backbone_sha256=B_SHA, head_sha256=HEAD_SHA,
               epochs=1 if check else args.epochs, seed=42, batch=8, lr=args.lr, smoke=check,
               surface_weight=args.surface_weight, extent_weight=args.extent_weight,
               splits=splits, code=source_id(), loss="CD + weighted tangent-plane MSE + calibrated span RMSE")
    dest = out/"refine"
    with exclusive(dest):
        guard_config(dest, cfg)
        last = dest/"last.pth"
        state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
        if state is not None and (state["config"] != cfg or len(state["history"]) > cfg["epochs"]+1
                or state["final"]["epoch"] != len(state["history"])-1):
            raise ValueError("Incompatible resume checkpoint")
        if state is None and (dest/"best.pth").exists():
            raise ValueError("Missing last.pth for existing run")
        pending = state is None or len(state["history"]) <= cfg["epochs"]
        val = materialize("val", val_data, dest)
        train = materialize("train", train_data, dest) if pending else []
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        seed(cfg["seed"])
        start = time.monotonic()
        with ThreadPoolExecutor(args.workers) as pool:
            for rows, training in [(val, False), (train, True)]:
                for i, _ in enumerate(pool.map(lambda row: setup(row, weights, training), rows), 1):
                    if i == 1 or i % 200 == 0 or i == len(rows):
                        print("Prepared", "train" if training else "val", i, "/", len(rows),
                              round(time.monotonic()-start, 1), "s", flush=True)
            if pending:
                state = fit(dest, cfg, train, val, pool, weights, state)
        del train
        publish(dest, state)
        save_checkpoint(dest/"final.pth", state["final"])
        print("Selected by validation CD: epoch", state["best"]["epoch"], flush=True)
        initial, best, final = (GeometryHead(weights).eval().requires_grad_(False) for _ in range(3))
        best.load_state_dict(state["best"]["head"])
        final.load_state_dict(state["final"]["head"])
        summary = evaluate(val, out/"val", initial, best, final, args.workers)
        checks = {r["model"]:r for r in summary}
        for key in ("CD_x1000", "MCFE", "extent_RMSE_percent"):
            if checks["initial"][key] != checks["support_rank"][key]:
                raise RuntimeError("Epoch zero does not reproduce support_rank")
        if not np.isclose(checks["best"]["CD_x1000"], state["best"]["metrics"]["CD_x1000"],
                          rtol=0., atol=1.e-10):
            raise RuntimeError("Final joint evaluation disagrees with selected validation CD")
        print("Validation", summary, flush=True)
        print("CHECK OK" if check else f"DONE {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/zk/fluid_resampling/processed"))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.e-4)
    parser.add_argument("--surface-weight", type=float, default=.5)
    parser.add_argument("--extent-weight", type=float, default=.002)
    parser.add_argument("--check-only", action="store_true", help="Temporary one-batch training and two validation frames")
    args = parser.parse_args()
    if (min(args.epochs, args.workers) < 1 or not 0 < args.lr < float("inf")
            or not all(0 <= x < float("inf") for x in (args.surface_weight, args.extent_weight))):
        parser.error("Check epochs, workers, learning rate and loss weights")
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    if args.check_only:
        with TemporaryDirectory(prefix="fluid21-check-") as tmp:
            run(args, Path(tmp))
    else:
        run(args, args.out)


if __name__ == "__main__":
    main()
