"""Freeze Phys-Liquid B50. Fine-tune just the scalar T5 gain of the Fluid19 head."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from compare.phys_liquid.fluid_test_common import sample_seed
from fluid18_refine.datasets import load_split
from fluid18_refine.metrics import curves, measure, summarize
from fluid18_refine.train import cache_row
from fluid19.common import (digest, exclusive, fluid_checkpoint, guard_config, read,
                            save_checkpoint, save_json, save_rows, seed, stamp)
from fluid19.refinement import predictor

from .evaluation import evaluate
from .features import FORMAT, cd_loss, predict, prepare, weights_from_snapshot
from .proposals import B_SHA, HEAD_SHA
from .refine import DEFAULT, ROOT, gain_weights

OUTPUT = ROOT / "compare/phys-liquid-runs/fluid20-v1"


def materialize(split, samples, dest):
    """Read existing raw B frames. Rebuild missing entries in the new run only."""
    source = DEFAULT.parent
    if split == "test":
        source = source.parent / "evaluation_cache"
        if (source / "config.json").exists() and read(source / "config.json")["backbone"] != B_SHA:
            raise ValueError("Fluid19 test cache has another backbone")
    dest = dest / "cache" / split
    fn = None
    rows = []
    for i, sample in enumerate(samples):
        name = f"{i:05d}.npz"
        file = source / "cache" / split / name
        if file.is_file():
            row = cache_row(file, sample, None)
        else:
            file = dest / name
            if not file.is_file():
                if fn is None:
                    print("Missing raw frames, using frozen B50 for", split, flush=True)
                    dest.mkdir(parents=True, exist_ok=True)
                    fn = predictor("fluid", fluid_checkpoint()[0])
                seed(sample_seed(sample["group"], int(sample["id"].rsplit("_", 1)[1])))
            row = cache_row(file, sample, fn)
        rows.append(row)
        if (i+1) % 500 == 0 or i+1 == len(samples):
            print(split, "B frames", i+1, "/", len(samples), flush=True)
    return rows


def initialize(initial):
    layer = torch.nn.Linear(10, 1)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(initial[0][:1]))
        layer.bias.copy_(torch.from_numpy(initial[1][:1]))
    return layer


def snapshot(layer, initial, cfg, epoch):
    # Keep the second row for bit-compatible two-output NumPy inference.
    w, b = map(lambda a: torch.from_numpy(a.copy()), initial)
    w[:1].copy_(layer.weight.detach())
    b[:1].copy_(layer.bias.detach())
    return dict(format=FORMAT, config=cfg, epoch=epoch, weight=w, bias=b)


def validate(rows, weights, pool):
    def one(row):
        cloud = predict(row["raw"], row["prep"], weights)
        cd, size, err = measure(row, cloud)
        base_cd, base_size, ref = row["baseline"]
        mask = np.isfinite(ref).all(0) & np.isfinite(err).all(0)
        if mask.sum() < 717:
            raise ValueError(f"Too few paired curvature sites: {row['id']}")
        return dict(group=row["group"], sites=int(mask.sum()), CD_x1000=cd,
                    MCFE=float(err[:, mask].mean()), extent_RMSE_percent=size,
                    fixed_CD_x1000=base_cd, fixed_MCFE=float(ref[:, mask].mean()),
                    fixed_extent_RMSE_percent=base_size)

    return summarize("fluid", list(pool.map(one, rows)))


def train_epoch(layer, adam, train, cfg, epoch, pool):
    def loss(i):
        row = train[i]
        return cd_loss(row["raw"], row["prep"], row["gt"], layer)

    order = np.random.default_rng(cfg["seed"]+epoch).permutation(len(train))
    total = 0.
    for pos in range(0, len(train), cfg["batch"]):
        ids = order[pos:pos+cfg["batch"]]
        adam.zero_grad(set_to_none=True)
        value = torch.stack(list(pool.map(loss, ids))).mean()
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite training CD")
        value.backward()
        torch.nn.utils.clip_grad_norm_(layer.parameters(), 1., error_if_nonfinite=True)
        adam.step()
        total += value.item()*len(ids)
        if (pos+len(ids)) % 800 == 0:
            print("epoch", epoch, "train", pos+len(ids), "/", len(train), flush=True)
    return 1000*total/len(train)


def publish(dest, state):
    history, best = state["history"], state["best"]
    save_rows(dest / "epochs.csv", history)
    save_checkpoint(dest / "best.pth", best)
    save_json(dest / "selection.json", dict(completed_epochs=history[-1]["epoch"],
              criterion="minimum validation CD_x1000 over epochs 1..completed_epochs, earliest tie",
              best_epoch=best["epoch"], validation=best["metrics"], initial=history[0],
              improved_cd=best["metrics"]["CD_x1000"] < history[0]["CD_x1000"],
              sha256=digest(dest / "best.pth")))


def fit(dest, cfg, train, val, initial, pool, state=None):
    def setup(row):
        row["prep"] = prepare(row["raw"])
        if "sr" in row:
            ids = np.sort(np.random.default_rng(row["seed"]).choice(8192, 1024, replace=False))
            row["sites"] = row["sr"][ids]
            row["truth"] = curves(row["sr"], row["sites"], row["radii"])
            row["baseline"] = measure(row, predict(row["raw"], row["prep"], initial))

    print("Preparing fixed descriptors and Half + T5", flush=True)
    for n, _ in enumerate(pool.map(setup, train+val), 1):
        if n % 500 == 0:
            print("prepared", n, "/", len(train)+len(val), flush=True)
    layer = initialize(initial)
    adam = torch.optim.Adam(layer.parameters(), lr=cfg["lr"])
    if state is None:
        zero = dict(epoch=0, train_CD_x1000=None, **validate(val, initial, pool))
        state = dict(config=cfg, history=[zero], best=None)
        save_rows(dest / "epochs.csv", [zero])
        print("Initial", zero, flush=True)
    else:
        layer.load_state_dict(state["layer"])
        adam.load_state_dict(state["adam"])
        print("Resuming after epoch", len(state["history"])-1, flush=True)

    for epoch in range(len(state["history"]), cfg["epochs"]+1):
        start = time.monotonic()
        train_cd = train_epoch(layer, adam, train, cfg, epoch, pool)
        current = snapshot(layer, initial, cfg, epoch)
        w = weights_from_snapshot(current)
        if epoch == 1 and all(np.array_equal(a, b) for a, b in zip(w, initial)):
            raise RuntimeError("The T5 gain did not update")
        item = dict(epoch=epoch, train_CD_x1000=train_cd, **validate(val, w, pool))
        current["metrics"] = item
        state["history"].append(item)
        if state["best"] is None or item["CD_x1000"] < state["best"]["metrics"]["CD_x1000"]:
            state["best"] = current
        state.update(layer=layer.state_dict(), adam=adam.state_dict(), final=current)
        save_checkpoint(dest / "last.pth", state)
        publish(dest, state)
        print(f"Epoch {epoch}/{cfg['epochs']}  CDx1000={item['CD_x1000']:.8f}  "
              f"MCFE={item['MCFE']:.8f}  extent={item['extent_RMSE_percent']:.8f}%  "
              f"best={state['best']['epoch']}  {time.monotonic()-start:.1f}s", flush=True)
    return state


def run(root, out, epochs, workers, lr, check, test):
    dest = out / "refine"
    if not DEFAULT.is_file() or digest(DEFAULT) != HEAD_SHA:
        raise ValueError(f"Missing or different Fluid19 best.pth: {DEFAULT}")
    prior = torch.load(DEFAULT, map_location="cpu", weights_only=True)["config"]
    if prior["backbone_sha256"] != B_SHA or prior["smoke"]:
        raise ValueError("Expected Fluid19 trained with the selected B50")
    initial = gain_weights(DEFAULT)
    seed(42)
    print("Checking Phys-Liquid train/validation splits under", root, flush=True)
    train_data = load_split("fluid", "train", root, 8 if check else None)
    val_data = load_split("fluid", "val", root, 2 if check else None)
    if set(train_data.calibration) & set(val_data.calibration):
        raise ValueError("Training and validation sequences overlap")
    splits = dict(train=train_data.fingerprint, val=val_data.fingerprint)
    if not check and splits != prior["splits"]:
        raise ValueError("Phys-Liquid splits differ from the Fluid19 training data")
    sources = [p for p in Path(__file__).resolve().parent.glob("*.py") if not p.name.startswith("test")]
    sources += [ROOT / "weld5c_tune" / name for name in ("post.py", "surface_post.py")]
    cfg = dict(protocol=FORMAT, dataset="fluid", backbone_sha256=B_SHA, head_sha256=HEAD_SHA,
               epochs=1 if check else epochs, seed=42, batch=8, lr=lr, smoke=check,
               splits=splits, code=stamp(sources), loss="independently normalized bidirectional squared CD")
    with exclusive(dest):
        guard_config(dest, cfg)
        last = dest / "last.pth"
        state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
        if state is not None and (state["config"] != cfg or len(state["history"]) > cfg["epochs"]+1):
            raise ValueError("Incompatible resume checkpoint")
        if state is None and (dest / "best.pth").exists():
            raise ValueError("Missing last.pth for existing run")
        val = materialize("val", val_data, dest)
        if state is None or len(state["history"]) <= cfg["epochs"]:
            train = materialize("train", train_data, dest)
            with ThreadPoolExecutor(workers) as pool:
                state = fit(dest, cfg, train, val, initial, pool, state)
            del train
        publish(dest, state)
        save_checkpoint(dest / "final.pth", state["final"])
        best = weights_from_snapshot(state["best"])
        final = weights_from_snapshot(state["final"])
        print("Selected epoch", state["best"]["epoch"], "by validation CD", flush=True)
        print("val", evaluate(val, out/"val", initial, best, final, DEFAULT, workers), flush=True)
        if test and not check:
            from fluid19.fluid_test import load_test
            rows = materialize("test", list(load_test(root)), dest)
            print("test", evaluate(rows, out/"test", initial, best, final, DEFAULT, workers), flush=True)
        print("CHECK OK" if check else f"DONE {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/zk/fluid_resampling/processed"))
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1.e-4)
    parser.add_argument("--check-only", action="store_true", help="One isolated minibatch and two validation frames")
    parser.add_argument("--test", action="store_true", help="Evaluate the test split only after selection")
    args = parser.parse_args()
    if min(args.epochs, args.workers) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Use positive epochs, workers and finite positive lr")
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    if args.check_only:
        with TemporaryDirectory(prefix="fluid20-check-") as tmp:
            run(args.root, Path(tmp), 1, args.workers, args.lr, True, False)
    else:
        run(args.root, args.out, args.epochs, args.workers, args.lr, False, args.test)


if __name__ == "__main__":
    main()
