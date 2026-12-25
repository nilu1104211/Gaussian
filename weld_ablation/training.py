"""The original B architecture and schedule, with only its three CD terms."""
from __future__ import annotations

import math
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from fluid19.b19 import BEngine
from fluid19.common import (EPOCHS, INTERVAL, MODELS, OUTPUT, ROOT, code_id, digest,
                            guard_config, read, save_checkpoint, save_json, save_rows, seed, stamp)
from fluid19.data19 import prepare, read_frames
from fluid19.worker import predict, selected

PATCH_CONTENT = "881ba2ec44746b21902049d1041e794d0cb6c5ff1357e5797923645e130d8d2b"
B_SOURCE = "1af4f26be9520b40f8c9bb0e4cc837a9636735f6300f1fe2150a04618398141c"
BATCH, DROP, INITIAL = MODELS["B"]
STEPS = 81
DECAY = round(50000 * STEPS / 1171)


def patches(root, out):
    # prepare() verifies the header and recomputes the content hash. Never write to the old run.
    cached = OUTPUT/"prepared"
    path = prepare(root, cached if (cached/"train.h5").is_file() else out/"prepared")
    with h5py.File(path, "r") as h:
        if h.attrs["content_sha256"] != PATCH_CONTENT or len(h["poisson_256"]) != 5200:
            raise ValueError(f"Training arrays differ from the original weld B75 run: {path}")
    print("Verified 5200 Fluid19 training patches:", path, flush=True)
    return path


def settings(check):
    if (BATCH, DROP, INITIAL, EPOCHS, INTERVAL, DECAY) != (64, True, 42, 100, 5, 3459):
        raise ValueError("Unexpected B schedule")
    if code_id("B") != B_SOURCE:
        raise ValueError("Fluid19 B training sources differ from the original server checkout")
    return dict(protocol="weld-four-arms-v1", dataset="weld", model="B_CD", architecture="B",
                initialization="scratch", loss="three_stage_cd", curvature=False, coverage=False,
                projection=False, point_weights=False, seed=INITIAL, batch=BATCH, drop_last=DROP,
                epochs=1 if check else EPOCHS, interval=INTERVAL, steps=2 if check else STEPS,
                lr=.001, gamma=.7, lr_interval=DECAY, smoke=check, patch_content=PATCH_CONTENT,
                validation="minimum full-frame CD_x1000, earliest tie", val_frames=2 if check else 81,
                merge="anchored", half=False, b_source=B_SOURCE,
                training_code=stamp([Path(__file__).resolve(), ROOT/"compare/retrain_worker.py"]),
                torch_version=str(torch.__version__))


def update(engine, batch, step):
    # BEngine.prepare / _losses / finish_epoch require contour & geometry terms.
    # None of those terms, labels, calibration or regularizers enter this control.
    from train_fluid import three_stage_cd

    engine.optimizer.zero_grad(set_to_none=True)
    x, y = (batch[k].to(engine.device) for k in ("input", "gt"))
    stages = engine.net(x.transpose(1, 2))
    loss = three_stage_cd(stages, y, y.new_ones(len(y)), engine.cd)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite CD at update {step}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(engine.net.parameters(), float("inf"), error_if_nonfinite=True)
    engine.optimizer.step()
    # Use the zero-based step order in fluid19.b19.BEngine.step.
    if step and step % DECAY == 0:
        engine.scheduler.step()
    return loss.item()


def validate_state(state, cfg):
    history = state["history"]
    if (state["config"] != cfg or not 1 <= len(history) == state["epoch"] <= cfg["epochs"]
            or state["step"] != len(history)*cfg["steps"]):
        raise ValueError("Checkpoint configuration or training length changed")
    for i, row in enumerate(history, 1):
        expected = (i % INTERVAL == 0 or i == cfg["epochs"])
        if (row["epoch"] != i or not math.isfinite(row["train_loss"])
                or (row["val_cd"] is not None) != expected
                or (expected and not math.isfinite(row["val_cd"]))):
            raise ValueError(f"Invalid validation history at epoch {i}")
    cd, epoch = selected(history)
    best = state["best"]
    if epoch == 0:
        if best is not None:
            raise ValueError("Unexpected selection before validation")
    elif best is None or (best["epoch"], best["cd"], best["config"]) != (epoch, cd, cfg):
        raise ValueError("Saved best and validation history differ")


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def train(root, patch, dest, check=False):
    """Save the full optimizer state and a separate immutable best snapshot each epoch."""
    cfg = settings(check)
    guard_config(dest, cfg)
    last, best_file, record = (dest/name for name in ("last.pth", "best.pth", "selection.json"))
    history, best = [], None
    state = None
    if last.is_file():
        state = load_checkpoint(last)
        validate_state(state, cfg)
        history, best = state["history"], state["best"]
    elif any((dest/name).exists() for name in ("epochs.csv", "selection.json", "best.pth", "final.pth")):
        raise ValueError(f"Resume state is missing from {dest}")
    end = cfg["epochs"]
    if len(history) < end:
        seed(INITIAL)
        engine = BEngine(root, patch)
        gen = torch.Generator().manual_seed(INITIAL)
        loader = DataLoader(engine.dataset, batch_size=BATCH, shuffle=True, num_workers=0,
                            drop_last=DROP, generator=gen)
        if len(loader) != STEPS:
            raise ValueError("Expected 81 complete batches")
        val = read_frames(root, "val")
        if check:
            val = tuple(x[:2] for x in val)
        if state:
            engine.net.load_state_dict(state["model"], strict=True)
            engine.optimizer.load_state_dict(state["optimizer"])
            engine.scheduler.load_state_dict(state["scheduler"])
    print("B_CD | from", len(history), "to", end, "| check", check, flush=True)
    for epoch in range(len(history)+1, end+1):
        start = time.monotonic()
        seed(INITIAL+1009*epoch)
        gen.manual_seed(INITIAL+epoch)
        engine.net.train()
        if check:
            before = [p.detach().clone() for p in engine.net.parameters()]
        losses = []
        for j, batch in enumerate(loader):
            losses.append(update(engine, batch, (epoch-1)*STEPS+j))
            if len(losses) == cfg["steps"]:
                break
        if len(losses) != cfg["steps"] or not all(torch.isfinite(p).all() for p in engine.net.parameters()):
            raise FloatingPointError(f"Incomplete epoch or nonfinite parameters at {epoch}")
        if check and all(torch.equal(p, b) for p, b in zip(engine.net.parameters(), before)):
            raise ValueError("Optimizer failed to update the B_CD weights")
        cd = None
        if epoch % INTERVAL == 0 or epoch == end:
            scores = [s for _, s in predict(engine, val)]
            if len(scores) != cfg["val_frames"] or not np.isfinite(scores).all():
                raise ValueError("Incomplete validation")
            cd = float(np.mean(scores))
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_cd=cd,
                            lr=engine.optimizer.param_groups[0]["lr"],
                            seconds=round(time.monotonic()-start, 2)))
        if cd is not None and (best is None or cd < best["cd"]):
            best = dict(config=cfg, epoch=epoch, cd=cd,
                        model={k:v.detach().cpu().clone() for k,v in engine.net.state_dict().items()})
        state = dict(config=cfg, epoch=epoch, step=epoch*cfg["steps"], history=history,
                     best=best, model=engine.net.state_dict(), optimizer=engine.optimizer.state_dict(),
                     scheduler=engine.scheduler.state_dict())
        save_checkpoint(last, state)
        save_rows(dest/"epochs.csv", history)
        print("B_CD", history[-1], "best epoch", best["epoch"] if best else "-", flush=True)

    validate_state(state, cfg)
    save_rows(dest/"epochs.csv", history)
    final = dest/"final.pth"
    if not record.is_file():
        save_checkpoint(best_file, best)
        save_checkpoint(final, dict(config=cfg, epoch=end, cd=history[-1]["val_cd"], model=state["model"]))
        save_json(record, dict(completed_epochs=end, best_epoch=best["epoch"], best_cd=best["cd"],
                               rule=cfg["validation"], sha256=digest(best_file), final_sha256=digest(final)))
    rec = read(record)
    if (rec["completed_epochs"] != end or rec["best_epoch"] != best["epoch"]
            or rec["best_cd"] != best["cd"] or rec["sha256"] != digest(best_file)
            or rec["final_sha256"] != digest(final)):
        raise ValueError(f"Published B_CD files differ from training history at {dest}")
    saved = load_checkpoint(best_file)
    if (saved["config"] != cfg or saved["epoch"] != best["epoch"] or saved["cd"] != best["cd"]
            or saved["model"].keys() != best["model"].keys()
            or any(not torch.equal(t, best["model"][k]) for k,t in saved["model"].items())):
        raise ValueError("B_CD export is inconsistent with the best validation checkpoint")
    print("Selected B_CD", rec, flush=True)
    return saved, rec
