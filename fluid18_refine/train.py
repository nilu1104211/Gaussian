"""Train only a full-frame refinement head. Raw predictions and checkpoints resume separately."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .backbone import ROOT, RUNS, checkpoint, build_predictor
from .datasets import load_split
from .head import FullFrameRefine
from .metrics import compare, prepare_validation, summarize, training_loss

DEFAULT_OUT = RUNS / "fluid18-refine-v1"


def atomic(path, writer):
    temp = path.with_suffix(path.suffix + ".part")
    writer(temp)
    temp.replace(path)


def save_json(path, value):
    body = json.dumps(value, indent=2, allow_nan=False) + "\n"
    atomic(path, lambda p: p.write_text(body, encoding="utf-8"))


def save_rows(path, rows):
    def write(temp):
        with temp.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    atomic(path, write)


@contextmanager
def exclusive(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise RuntimeError(f"Cannot lock {out}, another job may be running") from e
        yield


def code_digest():
    files = list(Path(__file__).parent.glob("*.py"))
    files += [ROOT / "weld5c_tune" / name for name in ("post.py", "surface_post.py")]
    files += [ROOT / "our/PUCRN-Fluid" / name for name in ("frame.py", "fluid10_direction.py")]
    h = hashlib.sha256()
    for p in sorted(files):
        if not p.name.startswith("test_"):
            h.update(p.name.encode())
            h.update(p.read_text(encoding="utf-8").encode())
    return h.hexdigest()


def cache_row(file, sample, predict):
    if file.exists():
        with np.load(file, allow_pickle=False) as z:
            if str(z["id"]) != sample["id"]:
                raise ValueError(f"Wrong frame in cache {file}")
            raw = z["raw"]
            if str(z["sha"]) != hashlib.sha256(raw.tobytes()).hexdigest():
                raise ValueError(f"Damaged prediction cache {file}")
    else:
        raw = predict(sample["x"])

        def save(temp):
            with temp.open("wb") as f:
                np.savez(f, id=sample["id"], raw=raw, sha=hashlib.sha256(raw.tobytes()).hexdigest())
        atomic(file, save)
    if (raw.dtype != np.float32 or raw.shape != (8192, 3) or
            not np.isfinite(raw).all() or not np.array_equal(raw[:2048], sample["x"])):
        raise ValueError(f"Not a raw anchored frame: {file}")
    return dict(sample, raw=raw)


def materialize(dataset, weights, splits, out):
    predictor = None
    result = {}
    for split, data in splits.items():
        directory = out / "cache" / split
        directory.mkdir(exist_ok=True, parents=True)
        t0 = time.monotonic()
        frames = []
        for i in range(len(data)):
            path = directory / f"{i:05d}.npz"
            if not path.exists() and predictor is None:
                predictor = build_predictor(dataset, weights)
            frames.append(cache_row(path, data[i], predictor))
            if (i + 1) % 100 == 0 or i == 0 or i + 1 == len(data):
                print(f"{dataset} cache {split} {i+1}/{len(data)} elapsed={time.monotonic()-t0:.1f}s")
        result[split] = frames
    del predictor
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    if set(r["id"] for r in result["train"]).intersection(r["id"] for r in result["val"]):
        raise RuntimeError("Train and validation frames overlap")
    return result["train"], result["val"]


def train_epoch(head, adam, frames, epoch, cfg, pool):
    head.train()
    order = np.random.default_rng(cfg["seed"] + epoch).permutation(len(frames))
    batch = cfg["batch"]
    total = np.zeros(2)
    for start in range(0, len(order), batch):
        indexes = order[start:start + batch]
        adam.zero_grad(set_to_none=True)
        # One shared read-only forward per worker. Backward and update run once on the main thread.
        pairs = pool.map(lambda j: training_loss(head, frames[j]), indexes)
        terms = torch.stack(list(pairs)).mean(0)
        loss = terms[0] + cfg["span_weight"] * terms[1]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss, epoch {epoch}, offset {start}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        adam.step()
        total += terms.detach().numpy() * len(indexes)
        if (start // batch + 1) % 100 == 0:
            print(f"  epoch {epoch} train {start+len(indexes)}/{len(order)}")
    return (total / len(order)).tolist()


def validate(head, val, epoch, dataset, pool, losses):
    if head is not None:
        head.eval()
    rows = list(pool.map(lambda row: compare(head, row), val))
    summary = dict(epoch=epoch, train_cd=losses[0], train_span=losses[1], **summarize(dataset, rows))
    print(f"{dataset} epoch={epoch} val CD_x1000={summary['CD_x1000']:.7f} "
          f"MCFE={summary['MCFE']:.7f} extent={summary['extent_RMSE_percent']:.7f}%")
    return summary, rows


def publish(out, state):
    # last.pth is authoritative if an interruption occurs while publishing a best checkpoint.
    best = state["best"]
    atomic(out / "best.pth", lambda p: torch.save(best, p))
    save_rows(out / "epochs.csv", state["history"])
    save_rows(out / "best_val_frames.csv", state["best_rows"])
    save_json(out / "selection.json", {
        "rule": "minimum validation CD among trained epochs, earlier epoch wins ties",
        "validation_mask": best["config"]["validation_mask"],
        "completed_epochs": len(state["history"]) - 1, "best_epoch": best["epoch"],
        "validation": best["metrics"], "backbone_sha256": best["config"]["backbone_sha256"],
    })


def fit(dataset, out, cfg, epochs, train, val, pool, state):
    head = FullFrameRefine()
    adam = torch.optim.Adam(head.parameters(), lr=cfg["lr"])
    # Precompute GT and the *fixed* 1/8 + T5 + quadratic reference once per run.
    print(f"{dataset}: preparing {len(val)} paired validation references")
    for _ in pool.map(prepare_validation, val):
        pass
    compare(head, val[0], check_init=True)
    if state is None:
        fixed, _ = validate(None, val, 0, dataset, pool, (None, None))
        state = dict(config=cfg, history=[fixed], best=None)
    else:
        head.load_state_dict(state["head"])
        adam.load_state_dict(state["adam"])
    for epoch in range(len(state["history"]), epochs + 1):
        started = time.monotonic()
        losses = train_epoch(head, adam, train, epoch, cfg, pool)
        if epoch == 1 and not any(torch.count_nonzero(p).item() for p in head.parameters()):
            raise RuntimeError("No head parameters changed")
        metrics, rows = validate(head, val, epoch, dataset, pool, losses)
        state["history"].append(metrics)
        if state["best"] is None or metrics["CD_x1000"] < state["best"]["metrics"]["CD_x1000"]:
            state["best"] = dict(config=cfg, epoch=epoch, metrics=metrics,
                                 head={k: v.detach().clone() for k, v in head.state_dict().items()})
            state["best_rows"] = rows
        state.update(head=head.state_dict(), adam=adam.state_dict())
        atomic(out / "last.pth", lambda p: torch.save(state, p))
        publish(out, state)
        print(f"{dataset} saved {epoch}/{epochs}, best={state['best']['epoch']}, "
              f"epoch time={time.monotonic()-started:.1f}s")
    return state


def run(args, dataset, out):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    base = args.weld_root if dataset == "weld" else args.fluid_root
    print(f"{dataset} data={base}, out={out}, smoke={args.smoke}, workers={args.workers}")
    path, sha = checkpoint(dataset)
    print(f"Frozen weights {path} sha256={sha}")
    splits = {s: load_split(dataset, s, base, limit=n if args.smoke else None)
              for s, n in (("train", 8), ("val", 2))}
    cfg = dict(dataset=dataset, backbone_sha256=sha, seed=args.seed, batch=args.batch,
               validation_mask=getattr(splits["val"], "mask_source", "paired valid sites"),
               lr=args.lr, span_weight=args.span_weight, code_sha256=code_digest(), smoke=args.smoke,
               splits={s: data.fingerprint for s, data in splits.items()})
    print(f"Validation sites: {cfg['validation_mask']}, intersected with paired valid sites")
    settings = out / "config.json"
    last = out / "last.pth"
    if settings.exists():
        if json.loads(settings.read_text(encoding="utf-8")) != cfg:
            raise ValueError(f"Existing experiment differs from current inputs. Use a fresh --out. See {settings}")
    elif last.exists() or (out / "cache").exists():
        raise ValueError(f"Missing configuration for existing experiment {out}")
    else:
        save_json(settings, cfg)
    state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    if state:
        if state["config"] != cfg:
            raise ValueError("Resume checkpoint is incompatible")
        publish(out, state)
        finished = len(state["history"]) - 1
        print(f"{dataset} already completed {finished} epochs")
        if finished >= args.epochs:
            return
    train, val = materialize(dataset, path, splits, out)
    with ThreadPoolExecutor(args.workers) as pool:
        fit(dataset, out, cfg, args.epochs, train, val, pool, state)
    saved = torch.load(out / "best.pth", map_location="cpu", weights_only=True)
    verify = FullFrameRefine()
    verify.load_state_dict(saved["head"])
    if args.smoke:
        if torch.load(last, map_location="cpu", weights_only=True)["config"] != cfg:
            raise RuntimeError("Checkpoint round trip failed")
        compare(verify, val[0])
        print(f"SMOKE OK: {dataset} 8 training / 2 validation, no production outputs")
    else:
        print(f"DONE {dataset}: {out / 'selection.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["weld", "fluid", "both"])
    parser.add_argument("--smoke", action="store_true", help="Train one short epoch in an isolated temporary directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.e-3)
    parser.add_argument("--span-weight", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--weld-root", type=Path, default=ROOT.parent / "weld5c_v1")
    parser.add_argument("--fluid-root", type=Path, default=ROOT.parent / "fluid_resampling/processed")
    args = parser.parse_args()
    if (min(args.workers, args.batch, args.epochs) < 1 or args.seed < 0 or not 0 < args.lr < math.inf
            or not 0 <= args.span_weight < math.inf):
        parser.error("Invalid training configuration")
    for dataset in (("weld", "fluid") if args.dataset == "both" else (args.dataset,)):
        if args.smoke:
            args.epochs = 1
            with tempfile.TemporaryDirectory(prefix="fluid18-smoke-") as directory:
                run(args, dataset, Path(directory))
        else:
            out = args.out / dataset
            with exclusive(out):
                run(args, dataset, out)


if __name__ == "__main__":
    main()
