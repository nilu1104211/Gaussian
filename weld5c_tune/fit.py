"""Isolated CUDA worker. Only 'evaluate' may read the two test partitions."""
import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from settings import ARMS, OUT, REFERENCES, config, plan, read, record, reference
from loss import coverage, held_out, tangent_info
import objectives
import worker
from trial import Trial
from weldset import Balanced, WeldTrain, digest
from score import write


def update(engine, batch, step, cfg, held):
    engine.optimizer.zero_grad(set_to_none=True)
    x, y, w = (batch[k].cuda() for k in ("input", "gt", "weight"))
    ids = batch["patch_index"]
    # Estimate local planes before building the training graph to limit peak memory.
    if cfg["coverage"]:
        info = tangent_info(x, y)
    stages = engine.stages(x.transpose(1, 2))
    cd = objectives.three_stage(stages, y, w)
    args = [engine.geom[k][ids].cuda() for k in ("indices", "radius", "inv_metric_radius")]
    curve, fits = objectives.curve_l3(stages[-1], y, w, *args, engine.geom["quantiles"])
    extra = coverage(stages[-1], y, w, held[ids].cuda(), *info) if cfg["coverage"] else cd.new_zeros(())
    loss = cd + cfg["l3_multiplier"] * engine.weight * curve + cfg["coverage"] * extra
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite loss at step {step}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(engine.net.parameters(), float("inf"), error_if_nonfinite=True)
    engine.optimizer.step()
    if step and step % engine.interval == 0:
        engine.scheduler.step()
    return (loss.item(), cd.item(), curve.item(), extra.item(), int(fits))


def predict(engine, data, split, path, ckpt):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = path.with_suffix(".json")
    key = dict(checkpoint=digest(ckpt), split=split, merge="anchored", half=False)
    if path.exists() and meta.exists():
        old = read(meta)
        if all(old.get(k) == v for k, v in key.items()) and old["prediction"] == digest(path):
            return old["CD_x1000"]
    pred, cd = zip(*worker.frames(engine, data, split))
    if len(pred) != (81 if split == "val" else 82) or not np.isfinite(cd).all():
        raise ValueError("Invalid frame count or CD")
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, np.stack(pred))
    os.replace(temp, path)
    key.update(prediction=digest(path), CD_x1000=float(np.mean(cd)))
    record(meta, key)
    print(split, path.stem, "CD", key["CD_x1000"], flush=True)
    return key["CD_x1000"]


def train(data, name, smoke, small):
    cfg = config(name, small)
    dest = OUT / name
    last = dest / "last.pth"
    state = None
    if not smoke:
        (dest / "epochs").mkdir(parents=True, exist_ok=True)
        if last.exists():
            state = worker.load(last, cfg)
            if state["epoch"] != len(state["history"]) or state["step"] != 80 * state["epoch"]:
                raise ValueError("Unexpected resume epoch or step count")
        elif (dest / "epochs.csv").exists():
            raise ValueError(f"Missing resume state in {dest}")
        record(dest / "config.json", cfg)
    log = state["history"] if state else []
    end = 1 if smoke else cfg["epochs"]
    if len(log) == end:
        write(dest / "epochs.csv", log)
        print(name, "training already complete")
        return
    size = cfg["batch_size"]
    dataset = WeldTrain(data, "B", 2 * size if smoke else None)
    held = held_out(dataset, data)
    sampler = Balanced(dataset, cfg["seed"])
    loader = DataLoader(
        dataset,
        batch_size=size,
        sampler=sampler,
        drop_last=True,
        generator=torch.Generator(),
        num_workers=0,
    )
    if len(loader) != (2 if smoke else 80):
        raise ValueError("Incorrect batch count")
    engine = Trial(cfg, data, dest)
    engine.prepare(loader, state)
    del state
    print(
        name,
        "device",
        torch.cuda.get_device_name(),
        "resume",
        len(log),
        "batch",
        size,
        "L3",
        cfg["l3_multiplier"] * engine.weight,
        "coverage",
        cfg["coverage"],
        flush=True,
    )
    for epoch in range(len(log) + 1, end + 1):
        start = time.monotonic()
        worker.seed(cfg["seed"] + 1009 * epoch)
        sampler.epoch = epoch
        loader.generator.manual_seed(cfg["seed"] + epoch)
        engine.net.train()
        torch.cuda.reset_peak_memory_stats()
        if smoke:
            before = [p.detach().clone() for p in engine.net.parameters()]
        losses = np.array(
            [update(engine, b, (epoch - 1) * len(loader) + i, cfg, held) for i, b in enumerate(loader)]
        )
        if (
            not np.isfinite(losses).all()
            or losses[:, 4].sum() == 0
            or (cfg["coverage"] and losses[:, 3].sum() <= 0)
        ):
            raise ValueError("Invalid loss terms")
        cd = None
        if smoke:
            if all(torch.equal(p, q) for p, q in zip(before, engine.net.parameters())):
                raise ValueError("Parameters unchanged")
            if not all(torch.isfinite(p).all() for p in engine.net.parameters()):
                raise FloatingPointError("Invalid parameters")
            import h5py
            from report import frame_rows
            from post import adjust

            y, cd = next(worker.frames(engine, data, "val", 1))
            with h5py.File(data / "val/eval_4x.h5") as h:
                rows, _ = frame_rows(h, 0, {"raw": y, "T5": adjust(y)})
                print("Validation smoke MCFE", [r["MCFE"] for r in rows])
        elif epoch % cfg["val_every"] == 0:
            tag = f"e{epoch:03d}"
            ck = dest / "epochs" / (tag + ".pth")
            worker.save(dict(config=cfg, epoch=epoch, model=engine.net.state_dict()), ck)
            cd = predict(engine, data, "val", dest / "val" / (tag + ".npy"), ck)
        row = dict(
            epoch=epoch,
            step=epoch * len(loader),
            lr=engine.optimizer.param_groups[0]["lr"],
            loss=losses[:, 0].mean(),
            CD=losses[:, 1].mean(),
            L3=losses[:, 2].mean(),
            coverage=losses[:, 3].mean(),
            lambda_curve=engine.weight * cfg["l3_multiplier"],
            lambda_coverage=cfg["coverage"],
            fits=int(losses[:, 4].sum()),
            val_CD_x1000=cd,
            seconds=round(time.monotonic() - start, 2),
            peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20),
        )
        print(name, row, flush=True)
        if smoke:
            return
        log.append(row)
        # Save the unscaled calibration. The configured multiplier is applied exactly once.
        worker.save(
            dict(
                config=cfg,
                model=engine.net.state_dict(),
                optimizer=engine.optimizer.state_dict(),
                extra=dict(scheduler=engine.scheduler.state_dict(), lambda_curve=engine.weight),
                epoch=epoch,
                history=log,
                step=row["step"],
            ),
            last,
        )
        write(dest / "epochs.csv", log)


def replay(data, name, validation):
    if name in REFERENCES:
        model, epoch = REFERENCES[name]
        cfg = plan.config(model, True)
        paths = [(name, reference(name), epoch)]
    else:
        cfg = config(name)
        selected = read(OUT / name / "selection.json")
        paths = [
            (name, OUT / name / "best.pth", selected["epoch"]),
            (name + "_100", OUT / name / "final.pth", 100),
        ]
    engine = Trial(cfg, data, OUT)
    for label, path, epoch in paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["epoch"] != epoch or (name in ARMS and state["config"] != cfg):
            raise ValueError(f"Unexpected checkpoint {path}")
        engine.net.load_state_dict(state["model"], strict=True)
        for split in ["val"] if validation else plan.SPLITS:
            predict(engine, data, split, OUT / "predictions" / split / (label + ".npy"), path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("train", "smoke", "reference", "evaluate"))
    p.add_argument("name", choices=[*ARMS, *REFERENCES])
    p.add_argument("data", type=Path)
    p.add_argument("--small", action="store_true")
    args = p.parse_args()
    if args.small and args.action != "smoke":
        p.error("--small is restricted to smoke")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    worker.seed(42)
    if args.action in ("train", "smoke"):
        train(args.data, args.name, args.action == "smoke", args.small)
    else:
        replay(args.data, args.name, args.action == "reference")


if __name__ == "__main__":
    main()
