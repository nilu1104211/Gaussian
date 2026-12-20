"""Train or resume a single model, with no access to test labels during selection."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from weldset import BATCH, MANIFEST, WeldTrain, Balanced, digest
from engines import Engine
from evaluate_pugaussian_protocol import point_scores
from fluid_test_common import sample_seed


def seed(n):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)


def save(obj, path):
    partial = path.with_suffix(".partial")
    torch.save(obj, partial)
    os.replace(partial, path)


def record(data, path):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(temp, path)


def load(path, cfg):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config"] != cfg:
        raise ValueError(f"Different experiment in {path}. Use a new output directory.")
    return state


def fingerprint():
    import hashlib

    h = hashlib.sha256()
    for name in ("engines.py", "worker.py", "weldset.py", "objectives.py", "checksums.txt"):
        h.update(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def frames(engine, root, split, limit=None):
    engine.net.eval()
    with h5py.File(root / split / "eval_4x.h5") as h:
        keys = h["frame"].asstr()[:limit]
        if h.attrs["manifest_sha256"] != MANIFEST or h.attrs["split"] != (
            "test" if split == "test_v2" else split
        ):
            raise ValueError("Evaluation split mismatch")
        if h.attrs["protocol"] != ("v2-replay" if split == "test_v2" else "weld5c_v1"):
            raise ValueError("Wrong evaluation surface")
        for i, key in enumerate(keys):
            seed(sample_seed("weld_new", int(key)))
            y = engine.predict(h["input"][i])
            yield y, point_scores(y, h["reference"][i])["CD"] * 1000


def train(args, cfg, out):
    smoke = args.action == "smoke"
    batch = cfg["batch_size"]
    last, best, final = [out / (k + ".pth") for k in ("last", "best", "final")]
    state = None
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
        if last.exists():
            state = load(last, cfg)
            if state["epoch"] != len(state["history"]):
                raise IOError("Incomplete epoch history")
            if state["best_epoch"] and state["epoch"] == state["best_epoch"]:
                # Recover a possible interruption between committing last and best.
                save({k: state[k] for k in ("config", "model", "epoch", "val_cd")}, best)
            if state["best_epoch"] and load(best, cfg)["epoch"] != state["best_epoch"]:
                raise IOError("Best checkpoint does not agree with resume state")
        elif any(p.exists() for p in (best, final, out / "epochs.csv")):
            raise IOError(f"Missing resume checkpoint in {out}")
        record(cfg, out / "config.json")

    history = state["history"] if state else []
    best_epoch = state["best_epoch"] if state else 0
    best_cd = state["best_cd"] if state else math.inf
    stop = 1 if smoke else cfg["epochs"]
    if len(history) < stop:
        data = WeldTrain(args.data, cfg["model"], 2 * batch if smoke else None)
        generator = torch.Generator()
        sampler = Balanced(data, cfg["seed"]) if getattr(data, "sizes", None) else None
        loader = DataLoader(
            data,
            batch_size=batch,
            generator=generator,
            sampler=sampler,
            shuffle=sampler is None,
            drop_last=(args.model != "PUFM"),
            num_workers=0,
        )
        engine = Engine(cfg, args.data, out)
        engine.prepare(loader, state)
        if state and state["step"] != len(history) * len(loader):
            raise ValueError("Batch count changed")
        del state
        print(
            f"{args.model} {args.action}: batch={batch}, steps/epoch={len(loader)}, "
            f"resume={len(history)}, device={torch.cuda.get_device_name()}",
            flush=True,
        )
        for epoch in range(len(history) + 1, stop + 1):
            start = time.monotonic()
            # Entire epoch replay is deterministic with respect to RNG after restart.
            seed(cfg["seed"] + epoch * 1009)
            generator.manual_seed(cfg["seed"] + epoch)
            if sampler is not None:
                sampler.epoch = epoch
            engine.net.train()
            engine.fits = 0
            losses = []
            torch.cuda.reset_peak_memory_stats()
            if smoke:
                before = [p.detach().clone() for p in engine.net.parameters() if p.requires_grad]
            for j, batch_data in enumerate(loader):
                step = (epoch - 1) * len(loader) + j
                loss = float(engine.step(batch_data, step, epoch))
                if not math.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {args.model} loss at {step}")
                losses.append(loss)
            engine.finish_epoch()
            if smoke:
                after = [p.detach() for p in engine.net.parameters() if p.requires_grad]
                if not any(not torch.equal(a, b) for a, b in zip(before, after)):
                    raise RuntimeError("No parameters changed in two optimizer steps")
                if any(not torch.isfinite(p).all() for p in after):
                    raise FloatingPointError("Nonfinite model weights")
            cd = None
            if smoke or epoch % cfg["val_every"] == 0 or epoch == stop:
                cd = float(
                    np.mean([score for _, score in frames(engine, args.data, "val", 1 if smoke else None)])
                )
                if not math.isfinite(cd):
                    raise FloatingPointError("Nonfinite validation CD")
                if cd < best_cd:
                    best_epoch, best_cd = epoch, cd
            row = dict(
                epoch=epoch,
                step=step + 1,
                lr=engine.optimizer.param_groups[0]["lr"],
                train_loss=float(np.mean(losses)),
                val_CD_x1000=cd,
                valid_B_fits=engine.fits if args.model == "B" else None,
                seconds=round(time.monotonic() - start, 2),
                peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20),
            )
            print(args.model, json.dumps(row), flush=True)
            if smoke:
                return
            history.append(row)
            small = dict(model=engine.net.state_dict(), config=cfg, epoch=epoch, val_cd=cd)
            save(
                dict(
                    small,
                    history=history,
                    best_epoch=best_epoch,
                    best_cd=best_cd,
                    optimizer=engine.optimizer.state_dict(),
                    extra=engine.extra(),
                    step=step + 1,
                ),
                last,
            )
            if epoch == best_epoch:
                save(small, best)
            write_progress(out, history, best_epoch, best_cd, "running")

    if not smoke:
        state = load(last, cfg)
        if state["epoch"] != cfg["epochs"] or not best_epoch:
            raise ValueError("Unfinished training")
        save({k: state[k] for k in ("config", "model", "epoch", "val_cd")}, final)
        write_progress(out, history, best_epoch, best_cd, "completed")


def write_progress(out, rows, best_epoch, best_cd, status):
    tmp = out / "epochs.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "epochs.csv")
    record(
        dict(
            state=status,
            epoch=rows[-1]["epoch"],
            best_epoch=best_epoch,
            best_val_CD_x1000=best_cd if best_epoch else None,
        ),
        out / "status.json",
    )


def test(args, cfg, out):
    if json.loads((out / "status.json").read_text())["state"] != "completed":
        raise ValueError("Finish training first")
    state = load(out / "best.pth", cfg)
    engine = Engine(cfg, args.data, out)
    engine.net.load_state_dict(state["model"], strict=True)
    for split in ("test", "test_v2"):
        dest = out if split == "test" else args.output / "v2_replay" / args.model
        dest.mkdir(parents=True, exist_ok=True)
        export_test(args, engine, state, split, dest, out / "best.pth")


def export_test(args, engine, state, split, out, checkpoint):
    outputs = [p for p, _ in frames(engine, args.data, split)]
    orders = [p.flags.f_contiguous for p in outputs]
    y = np.stack(outputs)
    if y.shape != (82, 8192, 3):
        raise ValueError("Incomplete test output")
    tmp = out / "predictions.tmp.npy"
    np.save(tmp, y)
    tmp.replace(out / "predictions.npy")
    record(
        dict(
            epoch=state["epoch"],
            fortran=orders,
            split=split,
            checkpoint=digest(checkpoint),
            prediction=digest(out / "predictions.npy"),
        ),
        out / "test.json",
    )
    print(args.model, split, y.shape, "best epoch", state["epoch"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["smoke", "train", "test"])
    p.add_argument("model", choices=BATCH)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--small", action="store_true", help="2-sample diagnostic batches only")
    args = p.parse_args()
    if args.small and args.action != "smoke":
        p.error("--small is only for smoke")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    batch = 2 if args.small else BATCH[args.model]
    cfg = dict(
        model=args.model,
        batch_size=batch,
        epochs=100,
        val_every=5,
        seed=42,
        manifest=MANIFEST,
        source=fingerprint(),
        initialization="scratch",
        selection="min val full CD_x1000",
        decay_iter=round(50000 * (5162 // 64) / 1171),
        protocol="weld5c_v1",
        half=False,
        sampler="balanced" if args.model != "PSCU" else "whole",
    )
    seed(cfg["seed"])
    out = args.output / args.model
    if args.action == "test":
        test(args, cfg, out)
    else:
        train(args, cfg, out)


if __name__ == "__main__":
    main()
