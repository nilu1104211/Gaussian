"""One CUDA worker per arm. Training and validation only, no test inference."""
import argparse
from copy import deepcopy
from itertools import islice
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiment import ARMS, OUT, config, read, record
from fit import Trial, predict, update as update_half, worker
from loss import coverage, held_out, tangent_info
from projection import ProjectionLoss, ProjectionTrain
import objectives
from retrain_worker import rng_state, restore_rng
from score import write
from weldset import Balanced, WeldTrain


def calibrate(stages, loader, projector, count, ratio, seed):
    """Measure relative gradients on refinement parameters without an optimizer step."""
    initial = deepcopy(stages.state_dict())
    flags = [(p, p.requires_grad) for p in stages.parameters()]
    rng, generator = rng_state(), loader.generator.get_state()
    ratios, attempted = [], 0
    try:
        worker.seed(seed)
        loader.generator.manual_seed(seed)
        stages.requires_grad_(False)
        stages.refinement_stage.requires_grad_(True)
        params = tuple(stages.refinement_stage.parameters())
        for batch in loader:
            attempted += 1
            x, y, w = (batch[k].to(params[0].device) for k in ("input", "gt", "weight"))
            outputs = stages(x.transpose(1, 2))
            outside, stats = projector(outputs[-1], batch)
            if not torch.isfinite(outside):
                raise FloatingPointError("Nonfinite projection loss in calibration")
            if not stats["proj_active"]:
                continue
            cd = objectives.three_stage(outputs, y, w)
            norms = []
            for term in (cd, outside):
                gradients = torch.autograd.grad(term, params, retain_graph=term is cd)
                norm = torch.stack([g.detach().norm() for g in gradients]).norm().item()
                if not math.isfinite(norm):
                    raise FloatingPointError("Nonfinite calibration gradient")
                norms.append(norm)
            if min(norms) > 0:
                ratios.append(norms[0] / norms[1])
                if len(ratios) == count:
                    break
        if len(ratios) != count:
            raise ValueError(f"Only {len(ratios)}/{count} valid projection gradients in {attempted} batches")
        weight = float(ratio * np.median(ratios))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid calibrated projection weight")
        return dict(lambda_projection=weight, target_ratio=ratio, valid=len(ratios),
                    attempted=attempted, seed=seed,
                    cd_to_projection_grad_p10_p50_p90=np.percentile(ratios, [10, 50, 90]).tolist())
    finally:
        # Restores batch-norm buffers, parameters, augmentation and dropout streams.
        stages.load_state_dict(initial)
        for p, enabled in flags:
            p.requires_grad_(enabled)
        loader.generator.set_state(generator)
        restore_rng(rng)


def update_projected(engine, batch, step, cfg, held, projector, weight):
    engine.optimizer.zero_grad(set_to_none=True)
    x, y, w = (batch[k].cuda() for k in ("input", "gt", "weight"))
    ids = batch["patch_index"]
    info = tangent_info(x, y)
    stages = engine.stages(x.transpose(1, 2))
    cd = objectives.three_stage(stages, y, w)
    args = [engine.geom[k][ids].cuda() for k in ("indices", "radius", "inv_metric_radius")]
    curve, fits = objectives.curve_l3(stages[-1], y, w, *args, engine.geom["quantiles"])
    extra = coverage(stages[-1], y, w, held[ids].cuda(), *info)
    outside, stats = projector(stages[-1], batch)
    loss = cd + cfg["l3_multiplier"] * engine.weight * curve + cfg["coverage"] * extra + weight * outside
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite projected loss at step {step}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(engine.net.parameters(), float("inf"), error_if_nonfinite=True)
    engine.optimizer.step()
    if step and step % engine.interval == 0:
        engine.scheduler.step()
    return (loss.item(), cd.item(), curve.item(), extra.item(), int(fits), outside.item()), stats


def resume(dest, cfg):
    (dest / "epochs").mkdir(parents=True, exist_ok=True)
    last = dest / "last.pth"
    if last.exists():
        state = worker.load(last, cfg)
        log = state["history"]
        if (not 1 <= state["epoch"] <= cfg["epochs"] or len(log) != state["epoch"]
                or state["step"] != 80 * len(log)
                or any((r["epoch"], r["step"]) != (e, 80 * e) for e, r in enumerate(log, 1))):
            raise ValueError(f"Invalid training history in {last}")
        calibration = state["extra"]["projection_calibration"]
        if cfg["projection"]:
            if (calibration["valid"] != cfg["calibration_batches"]
                    or not 0 < calibration["lambda_projection"] < math.inf
                    or calibration["lambda_projection"] != log[-1]["lambda_projection"]):
                raise ValueError(f"Invalid saved projection calibration in {last}")
            record(dest / "projection_calibration.json", calibration)
        # Repair CSV if interrupted after the atomic last.pth write.
        write(dest / "epochs.csv", log)
    else:
        if ((dest / "epochs.csv").exists() or any((dest / "epochs").glob("e*.pth"))
                or ((dest / "config.json").exists() and read(dest / "config.json") != cfg)):
            raise ValueError(f"Existing experiment has no matching resume checkpoint in {dest}")
        state = None
    record(dest / "config.json", cfg)
    return state


def train(data, name, smoke=False, small=False):
    if small and not smoke:
        raise ValueError("Reduced batch is only available for a smoke check")
    cfg = config(name, small)
    dest = OUT / name
    state = None if smoke else resume(dest, cfg)
    history = state["history"] if state else []
    if len(history) == cfg["epochs"]:
        print(name, "training already complete")
        return
    size = cfg["batch_size"]
    cls = ProjectionTrain if cfg["projection"] else WeldTrain
    dataset = cls(data, "B", max(16, 2 * size) if smoke else None)
    held = held_out(dataset, data)
    sampler = Balanced(dataset, cfg["seed"])
    loader = DataLoader(dataset, batch_size=size, sampler=sampler, drop_last=True,
                        generator=torch.Generator(), num_workers=0)
    steps = 2 if smoke else 80
    if len(loader) < steps or (not smoke and len(loader) != steps):
        raise ValueError("Unexpected batch count")
    engine = Trial(cfg, data, dest)
    engine.prepare(loader, state)
    projector = calibration = None
    weight = 0.0
    if cfg["projection"]:
        projector = ProjectionLoss(data)
        if state:
            calibration = state["extra"]["projection_calibration"]
        else:
            calibration = calibrate(engine.stages, loader, projector, 1 if smoke else cfg["calibration_batches"],
                                    cfg["projection_ratio"], cfg["seed"])
            if not smoke:
                record(dest / "projection_calibration.json", calibration)
        print("Projection calibration", calibration, flush=True)
        weight = calibration["lambda_projection"]
    del state
    print(name, "device", torch.cuda.get_device_name(), "resume", len(history),
          "batch", size, "L3", engine.weight * cfg["l3_multiplier"], "coverage", cfg["coverage"],
          "projection", weight, flush=True)
    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        start = time.monotonic()
        worker.seed(cfg["seed"] + 1009 * epoch)
        sampler.epoch = epoch
        loader.generator.manual_seed(cfg["seed"] + epoch)
        engine.net.train()
        torch.cuda.reset_peak_memory_stats()
        if smoke:
            before = [p.detach().clone() for p in engine.net.parameters()]
        values = []
        totals = dict(proj_blocks=0, proj_active=0, proj_active_blocks=0, proj_out_of_view=0)
        for i, batch in enumerate(islice(loader, steps)):
            step = (epoch - 1) * steps + i
            if projector is None:
                values.append((*update_half(engine, batch, step, cfg, held), 0.0))
            else:
                item, stats = update_projected(engine, batch, step, cfg, held, projector, weight)
                values.append(item)
                for key in totals:
                    totals[key] += stats[key]
        losses = np.asarray(values)
        if not np.isfinite(losses).all() or losses[:, 4].sum() <= 0:
            raise ValueError("Invalid losses or no valid curvature fits")
        if projector is not None and (losses[:, 3].sum() <= 0 or losses[:, 5].sum() <= 0
                                      or totals["proj_blocks"] != steps * size // 2):
            raise ValueError(f"Invalid coverage or projection supervision: {totals}")
        peak = round(torch.cuda.max_memory_allocated() / 2**20)
        cd = None
        if smoke:
            if all(torch.equal(p, q) for p, q in zip(before, engine.net.parameters())):
                raise ValueError("Optimizer did not change the network")
            if not all(torch.isfinite(p).all() for p in engine.net.parameters()):
                raise FloatingPointError("Nonfinite parameters")
            import h5py
            from report import frame_rows

            y, cd = next(worker.frames(engine, data, "val", 1))
            with h5py.File(data / "val/eval_4x.h5") as h:
                rows, _ = frame_rows(h, 0, {name: y})
                print("One-frame validation MCFE", rows[0]["MCFE"])
        elif epoch % cfg["val_every"] == 0:
            tag = f"e{epoch:03d}"
            ck = dest / "epochs" / (tag + ".pth")
            worker.save(dict(config=cfg, epoch=epoch, model=engine.net.state_dict()), ck)
            cd = predict(engine, data, "val", dest / "val" / (tag + ".npy"), ck)
        row = dict(epoch=epoch, step=epoch * steps, lr=engine.optimizer.param_groups[0]["lr"],
                   loss=float(losses[:, 0].mean()), CD=float(losses[:, 1].mean()),
                   L3=float(losses[:, 2].mean()), coverage=float(losses[:, 3].mean()),
                   projection=float(losses[:, 5].mean()), lambda_curve=engine.weight * cfg["l3_multiplier"],
                   lambda_coverage=cfg["coverage"], lambda_projection=weight,
                   fits=int(losses[:, 4].sum()), **totals,
                   proj_active_batches=int((losses[:, 5] > 0).sum()),
                   val_CD_x1000=cd, seconds=round(time.monotonic() - start, 2), peak_MiB=peak)
        print(name, row, flush=True)
        if smoke:
            return
        history.append(row)
        worker.save(dict(config=cfg, model=engine.net.state_dict(), optimizer=engine.optimizer.state_dict(),
                         extra=dict(scheduler=engine.scheduler.state_dict(), lambda_curve=engine.weight,
                                    projection_calibration=calibration),
                         epoch=epoch, history=history, step=row["step"]), dest / "last.pth")
        write(dest / "epochs.csv", history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train"))
    parser.add_argument("name", choices=ARMS)
    parser.add_argument("data", type=Path)
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Select the CUDA PyTorch environment for training")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    worker.seed(42)
    train(args.data, args.name, args.action == "smoke", args.small)


if __name__ == "__main__":
    main()
