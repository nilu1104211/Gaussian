"""A fresh process per model and domain. No test selection or external weights."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from fluid18_refine.metrics import point_scores
from fluid24_server import common as io
from fluid24_server.evaluate import table
from .engines import Engine
from .protocol import (DOMAINS, LEVELS, MIX, MODELS, average, frame_seed, inputs,
                       schedule, settings, train_pair)


def source_id():
    # Include loaded upstream network definitions and the on-disk helpers that
    # load via AST rather than sys.modules (LGSur).
    paths = set(Path(__file__).parent.glob("*.py"))
    for mod in tuple(sys.modules.values()):
        path = getattr(mod, "__file__", None)
        if not path or not str(path).endswith(".py"):
            continue
        p = Path(path).absolute()
        if io.ROOT in p.parents and not any(part.startswith(".") for part in p.parts):
            paths.add(p)
    for rel in ("n_compare/LGSur-Net-main/model/PU.py", "n_compare/LGSur-Net-main/util/loss.py",
                "n_compare/spu-imr-main/cfgs/setting.yaml", "fluid24_server/data.py",
                "fluid22_pair/data.py"):
        p = io.ROOT / rel
        if p.exists():
            paths.add(p)
    return {p.relative_to(io.ROOT).as_posix(): io.digest(p) for p in sorted(paths) if p.is_file()}


def epoch_run(engine, data, cfg, epoch, progress=None, commit=None):
    stream = cfg["train_seed"] + 1009 * (epoch - 1)
    io.seed(cfg["seed"] + 1009 * epoch)
    rng = torch.Generator().manual_seed(stream)
    total, counts = 0., np.zeros(3, dtype="i8")
    engine.net.train()
    engine.start_epoch(epoch)
    before = time.monotonic()
    steps = 0
    if progress is not None:
        steps = progress["steps"]
        counts[:] = progress["counts"]
        total = progress["total"]
        if (cfg["model"] != "LiGAPU" or progress["epoch"] != epoch
                or not 0 < steps <= cfg["steps"] or not math.isfinite(total)
                or (counts < 0).any() or counts.sum() != min(cfg["draws"], steps * cfg["batch"])):
            raise ValueError("Inconsistent in-epoch LiGAPU checkpoint")
        rng.set_state(progress["rng"])
        before -= progress["seconds"]
        print("RESUME LiGAPU epoch", epoch, "after batch", steps, flush=True)
    for i, (ids, sigma) in enumerate(schedule(len(data), cfg, stream)):
        if i < steps:
            continue
        if cfg["model"] == "LiGAPU":
            # Independent augmentation, query and dropout streams, as in Fluid25.
            io.seed(cfg["seed"] + 100000 * epoch + i + 1)
        obs, clean = train_pair(data, cfg["model"], ids, sigma, rng)
        step = (epoch - 1) * cfg["steps"] + i
        loss = engine.update(obs, clean, step, epoch)
        if not math.isfinite(loss):
            raise FloatingPointError(f"Invalid loss at epoch {epoch} step {i}")
        steps += 1
        total += loss * len(ids)
        counts += [int(np.sum(sigma == np.float32(l))) for l in LEVELS.values()]
        if steps == 1 or steps % 200 == 0:
            print("epoch", epoch, "batch", steps, "/", cfg["steps"], "loss", loss, flush=True)
        if commit is not None and (steps % 500 == 0 or (
                steps == cfg["steps"] and (epoch % cfg["interval"] == 0 or epoch == cfg["epochs"]))):
            commit(dict(epoch=epoch, steps=steps, counts=counts.tolist(), total=total,
                        seconds=time.monotonic() - before, rng=rng.get_state()))
    if steps != cfg["steps"] or counts.tolist() != [cfg["draws"] // 10 * k for k in MIX]:
        raise RuntimeError("Incomplete 8/1/1 epoch")
    engine.finish(epoch)
    return dict(epoch=epoch, steps=steps, clean=int(counts[0]), n010=int(counts[1]),
                n020=int(counts[2]), loss=total/cfg["draws"],
                lr=engine.optimizer.param_groups[0]["lr"], seconds=time.monotonic()-before)


def validate(engine, data, cfg):
    domain = cfg["domain"]
    n = 1 if cfg["check"] else len(data)
    values = []
    for i in range(n):
        key = data.names[i]
        seed = frame_seed(domain, key, data.groups[i])
        obs = inputs(domain, key, data.x[i].numpy(), "val")
        values.append([point_scores(engine.infer(x, seed), data.y[i].numpy())["CD"] * 1000
                       for x in obs.values()])
        if (i + 1) % 100 == 0:
            print("validation", i+1, "/", n, flush=True)
    cd = average(domain, data.groups[:n], values)
    return dict(val_clean=float(cd[0]), val_n010=float(cd[1]), val_n020=float(cd[2]),
                val_cd=float(np.dot(cd, MIX) / sum(MIX)))


def check(engine, train, val, cfg, folder):
    start = [p.detach().cpu().clone() for p in engine.net.parameters()]
    report = epoch_run(engine, train, cfg, 1)
    moved = any(not torch.equal(x, y.detach().cpu()) for x, y in zip(start, engine.net.parameters()))
    if not moved or not all(torch.isfinite(p).all() for p in engine.net.parameters()):
        raise RuntimeError("No finite parameter update in check")
    flags = [p.requires_grad for p in engine.net.parameters()]
    report.update(validate(engine, val, cfg))
    if flags != [p.requires_grad for p in engine.net.parameters()]:
        raise RuntimeError("Validation changed parameter trainability")
    # Exercise the same optimizer and scheduler serialization as production.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "roundtrip.pth"
        io.save(path, engine.state())
        engine.restore(torch.load(path, map_location="cpu", weights_only=False))
    io.write(folder / "check.json", dict(config=cfg, parameters_changed=moved, report=report,
                                        runtime=engine.provenance()))
    print("CHECK OK", cfg["domain"], cfg["model"], report, flush=True)


def fit(engine, train, val, cfg, folder):
    last = folder / "last.pth"
    hist, best, best_weights = [], None, None
    progress = None
    granular = cfg.get("model") == "LiGAPU"

    def commit(partial=None):
        io.save(last, dict(config=cfg, history=hist, best=best, best_weights=best_weights,
                           state=engine.state(), progress=partial))

    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["config"] != cfg:
            raise ValueError("Incompatible last.pth")
        hist, best, best_weights = saved["history"], saved["best"], saved["best_weights"]
        progress = saved.get("progress")
        if (len(hist) > cfg["epochs"] or (hist and hist[-1]["epoch"] != len(hist))
                or (not hist and progress is None)
                or (progress is not None and (not granular or len(hist) == cfg["epochs"]))):
            raise ValueError("Invalid checkpoint epoch")
        engine.restore(saved["state"])
        del saved
        print("RESUME after epoch", len(hist), flush=True)
    elif any((folder / p).exists() for p in ("best.pth", "selection.json", "epochs.csv")):
        raise ValueError("Missing last.pth in a nonempty training run")
    for epoch in range(len(hist)+1, cfg["epochs"]+1):
        if shutil.disk_usage(folder).free < 1024**3:
            raise OSError("Less than 1 GiB free for checkpoint writes")
        if granular:
            row = epoch_run(engine, train, cfg, epoch, progress=progress, commit=commit)
            progress = None
        else:
            row = epoch_run(engine, train, cfg, epoch)
        row.update(val_clean=None, val_n010=None, val_n020=None, val_cd=None)
        if epoch % cfg["interval"] == 0 or epoch == cfg["epochs"]:
            row.update(validate(engine, val, cfg))
            if best is None or row["val_cd"] < best["val_cd"]:
                best = row.copy()
                best_weights = {k: v.detach().cpu().clone() for k, v in engine.net.state_dict().items()}
        hist.append(row)
        # One atomic file is authoritative even if interrupted while exporting best.pth.
        commit()
        table(folder/"epochs.csv", hist)
        print("EPOCH", row, flush=True)
    table(folder/"epochs.csv", hist)
    output = folder/"best.pth"
    selection = folder/"selection.json"
    if not selection.exists():
        io.save(output, dict(config=cfg, epoch=best["epoch"], net=best_weights))
        io.write(selection, dict(completed_epochs=len(hist), best=best, sha256=io.digest(output)))
    meta = io.json_read(selection)
    if (meta["sha256"] != io.digest(output) or meta["best"] != best
            or meta["completed_epochs"] != cfg["epochs"]):
        raise ValueError("Invalid published checkpoint")
    print("TRAIN OK", best, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "train", "test", "display"))
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--local-cache", action="store_true")
    args = parser.parse_args()
    smoke = args.action == "check"
    cfg = settings(args.domain, args.model, smoke, args.local_cache)
    base = "local_checks" if args.local_cache else "checks" if smoke else "runs"
    folder = args.out / base / args.domain / args.model
    folder.mkdir(parents=True, exist_ok=True)
    engine = Engine(cfg, folder, args.out / "build")
    cfg.update(sources=source_id(), runtime=engine.provenance())
    if args.action in ("test", "display"):
        from .evaluation import evaluate
        recorded = io.json_read(folder/"config.json")
        for k in cfg:
            if recorded[k] != cfg[k]:
                raise ValueError(f"Test configuration differs from training: {k}")
        meta = io.json_read(folder/"selection.json")
        path = folder/"best.pth"
        if meta["completed_epochs"] != cfg["epochs"] or io.digest(path) != meta["sha256"]:
            raise ValueError("Test requires the completed and selected checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["config"] != recorded or state["epoch"] != meta["best"]["epoch"]:
            raise ValueError("Wrong best checkpoint")
        engine.net.load_state_dict(state["net"], strict=True)
        return evaluate(engine, cfg, folder, meta["sha256"], display=args.action == "display")
    train_path, val_path = (args.data / args.domain / (s+".npz") for s in ("train", "val"))
    train, val = io.Frames(train_path, "cpu"), io.Frames(val_path, "cpu")
    counts = (317, 810) if args.local_cache and args.domain == "fluid" else DOMAINS[args.domain][:2]
    if (len(train), len(val)) != counts or set(train.names) & set(val.names) or set(train.groups) & set(val.groups):
        raise ValueError("Unexpected train/validation roster")
    if smoke:
        return check(engine, train, val, cfg, folder)
    cfg.update(train_sha=io.digest(train_path), val_sha=io.digest(val_path))
    io.guard(folder / "config.json", cfg)
    fit(engine, train, val, cfg, folder)


if __name__ == "__main__":
    main()
