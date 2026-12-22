"""One independent CUDA process for each network, with scheme C validation and export."""
import argparse
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from extra_plan import BATCH, DISTANCE_STEP, OUT, config, read
from weldset import Balanced, WeldTrain, digest
from worker import export_test, frames, load, record, save, seed, write_progress


def build(cfg, data, dest):
    name = cfg["model"]
    if name == "RepKPU":
        from rep_model import RepEngine as Engine
    elif name in DISTANCE_STEP:
        from distance_models import DistanceEngine as Engine
    else:
        from added_engine import AddedEngine as Engine
    seed(cfg["model_seed"])
    return Engine(cfg, data, dest)


def history_best(rows, cfg):
    """Select only at scheduled validations, with earliest-epoch tie breaking."""
    choices = []
    for epoch, row in enumerate(rows, 1):
        if row["epoch"] != epoch or row["step"] != epoch * cfg["steps_per_epoch"]:
            raise ValueError("Incomplete training history")
        value = row["val_CD_x1000"]
        scheduled = epoch % cfg["val_every"] == 0 or epoch == cfg["epochs"]
        if scheduled != (value is not None) or (scheduled and not math.isfinite(value)):
            raise ValueError("Invalid validation history")
        if scheduled:
            choices.append((value, epoch))
    return min(choices, default=(math.inf, 0))


def validate(engine, data, dest, epoch, smoke):
    outputs, scores = zip(*frames(engine, data, "val", 1 if smoke else None))
    count = 1 if smoke else 81
    pred = np.stack(outputs)
    if pred.shape != (count, 8192, 3) or not np.isfinite(pred).all() or not np.isfinite(scores).all():
        raise ValueError("Invalid validation predictions")
    if not smoke:
        # Keep the entire validation sweep for later analysis without exposing test labels.
        path = dest / "val" / f"e{epoch:03d}.npy"
        temp = path.with_suffix(".partial.npy")
        np.save(temp, pred)
        temp.replace(path)
    return float(np.mean(scores))


def train(args, cfg, dest):
    smoke = args.action == "smoke"
    name, batch = cfg["model"], cfg["batch_size"]
    last = dest / "last.pth"
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "config.json").exists() and read(dest / "config.json") != cfg:
        raise ValueError(f"Different training configuration in {dest}")
    if not last.exists() and any((dest / p).exists() for p in ("best.pth", "final.pth", "epochs.csv")):
        raise FileNotFoundError(f"Cannot resume without {last}")
    state = load(last, cfg) if last.exists() else None
    history = state["history"] if state else []
    best_cd, best_epoch = history_best(history, cfg)
    if state and (state["epoch"] != len(history) or state["epoch"] > cfg["epochs"]
                  or state["best_epoch"] != best_epoch or state["best_cd"] != best_cd):
        raise ValueError("Resume checkpoint disagrees with validation history")
    record(cfg, dest / "config.json")
    for folder in ("epochs", "val"):
        (dest / folder).mkdir(exist_ok=True)
    stop = 1 if smoke else cfg["epochs"]
    if len(history) < stop:
        dataset = WeldTrain(args.data, name, 2 * batch if smoke else None)
        sampler = Balanced(dataset, cfg["seed"])
        rng = torch.Generator()
        loader = DataLoader(dataset, batch_size=batch, sampler=sampler, drop_last=True,
                            generator=rng, num_workers=0)
        if len(loader) != (2 if smoke else cfg["steps_per_epoch"]):
            raise ValueError("Unexpected number of balanced batches")
        engine = build(cfg, args.data, dest)
        if state:
            engine.restore(state)
        del state
        print(name, args.action, "batch", batch, "steps/epoch", len(loader), "resume", len(history),
              "GPU", torch.cuda.get_device_name(), flush=True)
        for epoch in range(len(history) + 1, stop + 1):
            start = time.monotonic()
            # Independent per-epoch seeds also reproduce the stream on restart.
            seed(cfg["seed"] + 1009 * epoch)
            rng.manual_seed(cfg["seed"] + epoch)
            sampler.epoch = epoch
            engine.epoch_start(epoch)
            torch.cuda.reset_peak_memory_stats()
            if smoke:
                before = [p.detach().clone() for p in engine.net.parameters() if p.requires_grad]
            losses = []
            for j, batch_data in enumerate(loader):
                step = (epoch - 1) * len(loader) + j
                loss = float(engine.update(batch_data, step, epoch))
                if not math.isfinite(loss):
                    raise FloatingPointError(f"{name} nonfinite loss at step {step}")
                losses.append(loss)
            engine.epoch_end()
            if smoke:
                after = [p.detach() for p in engine.net.parameters() if p.requires_grad]
                if not any(not torch.equal(a, b) for a, b in zip(before, after)):
                    raise RuntimeError("No parameter changed in two updates")
                if any(not torch.isfinite(p).all() for p in after):
                    raise FloatingPointError("Nonfinite parameters")
                save(engine.state(), dest / "probe.pth")
                engine.restore(torch.load(dest / "probe.pth", map_location="cpu", weights_only=False))
            cd = None
            if smoke or epoch % cfg["val_every"] == 0 or epoch == stop:
                cd = validate(engine, args.data, dest, epoch, smoke)
                if cd < best_cd:
                    best_cd, best_epoch = cd, epoch
            row = dict(epoch=epoch, step=step + 1, lr=engine.optimizer.param_groups[0]["lr"],
                       train_loss=float(np.mean(losses)), val_CD_x1000=cd,
                       seconds=round(time.monotonic() - start, 2),
                       peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20))
            print(name, row, flush=True)
            if smoke:
                return
            history.append(row)
            snapshot = engine.state()
            if cd is not None:
                save(dict(config=cfg, epoch=epoch, model=snapshot["model"], val_cd=cd),
                     dest / "epochs" / f"e{epoch:03d}.pth")
            save(dict(snapshot, config=cfg, epoch=epoch, history=history,
                      best_cd=best_cd, best_epoch=best_epoch), last)
            write_progress(dest, history, best_epoch, best_cd, "running")

    if not best_epoch or history_best(history, cfg) != (best_cd, best_epoch):
        raise ValueError("Invalid final selection")
    for label, epoch in (("best", best_epoch), ("final", stop)):
        chosen = load(dest / "epochs" / f"e{epoch:03d}.pth", cfg)
        if chosen["epoch"] != epoch or chosen["val_cd"] != history[epoch - 1]["val_CD_x1000"]:
            raise ValueError("Checkpoint disagrees with validation history")
        path = dest / (label + ".pth")
        if not path.exists() or not (dest / "selection.json").exists():
            save(chosen, path)
    selection = dict(epoch=best_epoch, val_CD_x1000=best_cd, checkpoint=digest(dest / "best.pth"),
                     final=digest(dest / "final.pth"))
    if (dest / "selection.json").exists() and read(dest / "selection.json") != selection:
        raise ValueError("Locked checkpoint changed")
    record(selection, dest / "selection.json")
    write_progress(dest, history, best_epoch, best_cd, "completed")
    print(name, "best validation", selection, flush=True)


def export(args, cfg, dest):
    status = read(dest / "status.json")
    pick = read(dest / "selection.json")
    path = dest / "best.pth"
    if (status["state"] != "completed" or status["epoch"] != cfg["epochs"]
            or status["best_epoch"] != pick["epoch"] or digest(path) != pick["checkpoint"]):
        raise ValueError("Finish and lock training before testing")
    state = load(path, cfg)
    if state["epoch"] != pick["epoch"] or state["val_cd"] != pick["val_CD_x1000"]:
        raise ValueError("Best checkpoint disagrees with locked selection")
    engine = None
    for split, folder in (("test", dest), ("test_v2", OUT / "v2_replay" / args.model)):
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "test.json").is_file() and (folder / "predictions.npy").is_file():
            meta = read(folder / "test.json")
            if (meta["checkpoint"] == pick["checkpoint"] and meta["epoch"] == pick["epoch"]
                    and meta["split"] == split and digest(folder / "predictions.npy") == meta["prediction"]):
                print(args.model, split, "already exported", flush=True)
                continue
        if engine is None:
            engine = build(cfg, args.data, dest)
            engine.net.load_state_dict(state["model"], strict=True)
        export_test(args, engine, state, split, folder, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("smoke", "train", "test"))
    parser.add_argument("model", choices=BATCH)
    parser.add_argument("data", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    if args.small and args.action != "smoke":
        parser.error("--small is only for smoke")
    sys.argv = sys.argv[:1]
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    cfg = config(args.model, args.small)
    if args.action == "smoke":
        with tempfile.TemporaryDirectory() as tmp:
            train(args, cfg, Path(tmp))
    elif args.action == "train":
        train(args, cfg, OUT / args.model)
    else:
        export(args, cfg, OUT / args.model)


if __name__ == "__main__":
    main()
