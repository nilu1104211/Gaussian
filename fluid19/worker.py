"""One weld network per Python process. A test worker never chooses weights."""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import (MODELS, EPOCHS, INTERVAL, PROTOCOL, code_id, digest, guard_config,
                     save_checkpoint, save_array, save_json, save_rows, selected_model, seed, read, contour_root)
from .data19 import read_frames
from compare.phys_liquid.fluid_test_common import sample_seed
from evaluate_pugaussian_protocol import point_scores


def engine_for(name, data, patch):
    if name == "B":
        from .b19 import BEngine
        return BEngine(data, patch)
    from .baselines19 import Baseline
    return Baseline(name, data, patch)


def predict(engine, frames, *, smoke=False):
    x, y, ids = frames
    engine.net.eval()
    for i, key in enumerate(ids[:1] if smoke else ids):
        seed(sample_seed("weld_new", int(key)))
        # Grad-PU and ANCF-Net differentiate query coordinates at inference.
        out = np.ascontiguousarray(engine.predict(x[i]), dtype=np.float32)
        if out.shape != (8192, 3) or not np.isfinite(out).all():
            raise ValueError(f"Invalid prediction for {key}")
        yield out, point_scores(out, y[i])["CD"] * 1000


def restore(engine, state, loader, name, smoke):
    if state:
        engine.net.load_state_dict(state["model"], strict=True)
        engine.optimizer.load_state_dict(state["optimizer"])
        if engine.scheduler is not None:
            engine.scheduler.load_state_dict(state["scheduler"])
    args = {"smoke": smoke} if name == "B" else {}
    engine.prepare(loader, state["extra"] if state else None, **args)


def selected(history):
    return min(((row["val_cd"], row["epoch"]) for row in history if row["val_cd"] is not None),
               default=(None, 0))


def train(name, data, patch, out, smoke=False):
    size, drop, initial = MODELS[name]
    n_epochs = 1 if smoke else EPOCHS
    cfg = dict(protocol=PROTOCOL, dataset="weld", model=name, batch=size, drop_last=drop,
               seed=initial, epochs=n_epochs, interval=INTERVAL, patch_sha=digest(patch),
               code=code_id(name), smoke=smoke, validation="minimum full-frame CD_x1000")
    if name == "B":
        cfg["contours"] = digest(contour_root(data) / "train/contours_v1.h5")
    guard_config(out, cfg)
    last, best, final = [out / p for p in ("last.pth", "best.pth", "final.pth")]
    state = torch.load(last, map_location="cpu", weights_only=True) if last.exists() else None
    hist = state["history"] if state else []
    if state and (state["config"] != cfg or len(hist) != state["epoch"] or len(hist) > n_epochs):
        raise ValueError(f"Invalid resume state: {last}")
    if state is None and any(p.exists() for p in (best, final, out/"epochs.csv")):
        raise ValueError(f"Missing resume state in {out}")
    best_cd, best_epoch = selected(hist)
    if best_epoch:
        if state["best"]["epoch"] != best_epoch or state["best"]["cd"] != best_cd:
            raise ValueError(f"Selection and history disagree: {last}")
    if len(hist) == n_epochs and (out/"selection.json").exists() and final.exists() and best.exists():
        selected_model(out, name, smoke)
        print(name, "complete, reusing frozen selection")
        return
    if len(hist) < n_epochs:
        seed(initial)
        engine = engine_for(name, data, patch)
        valid = read_frames(data, "val")
        rng = torch.Generator().manual_seed(initial)
        loader = DataLoader(engine.dataset, batch_size=size, shuffle=True,
                            num_workers=0, drop_last=drop, generator=rng)
        if len(loader) < 2:
            raise ValueError("Fewer than two training batches")
        restore(engine, state, loader, name, smoke)
        print(name, "batch", size, "steps", len(loader), "resume", len(hist), "smoke", smoke)
    best_state = state.get("best") if state else None
    if len(hist) == n_epochs:
        snapshot = dict(model=state["model"], epoch=n_epochs, cd=hist[-1]["val_cd"], config=cfg)
    del state
    for epoch in range(len(hist)+1, n_epochs+1):
        t = time.monotonic()
        seed(initial+1009*epoch)
        rng.manual_seed(initial+epoch)
        engine.net.train()
        if hasattr(engine.dataset, "epoch"):
            engine.dataset.epoch = epoch
        if hasattr(engine, "start_epoch"):
            engine.start_epoch(epoch)
        if smoke:
            before = [p.detach().cpu().clone() for p in engine.net.parameters()]
        losses = []
        for j, batch in enumerate(loader):
            loss = float(engine.step(batch, (epoch-1)*len(loader)+j, epoch))
            if not math.isfinite(loss):
                raise FloatingPointError(f"{name} nonfinite loss at {epoch}/{j}")
            losses.append(loss)
            if smoke and j == 1:
                break
        engine.finish_epoch()
        if smoke and all(torch.equal(a, b.detach().cpu()) for a, b in zip(before, engine.net.parameters())):
            raise ValueError(f"{name} optimizer did not update any parameters")
        if not all(torch.isfinite(p).all().item() for p in engine.net.parameters()):
            raise FloatingPointError(f"{name} invalid parameters at {epoch}")
        cd = None
        if epoch % INTERVAL == 0 or epoch == n_epochs:
            cd = float(np.mean([s for _, s in predict(engine, valid, smoke=smoke)]))
            if not math.isfinite(cd):
                raise ValueError(f"Invalid validation CD for {name}")
        hist.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_cd=cd,
                         lr=float(engine.optimizer.param_groups[0]['lr']), seconds=round(time.monotonic()-t,2)))
        snapshot = dict(config=cfg, epoch=epoch, model=engine.net.state_dict(), cd=cd)
        if cd is not None and (best_cd is None or cd < best_cd):
            best_cd, best_epoch = cd, epoch
            # Never let future optimizer steps mutate the selected state.
            best_state = dict(snapshot, model={k:v.detach().cpu().clone() for k,v in snapshot["model"].items()})
        save_checkpoint(last, dict(snapshot, best=best_state, history=hist,
            optimizer=engine.optimizer.state_dict(), extra=engine.extra(),
            scheduler=None if engine.scheduler is None else engine.scheduler.state_dict()))
        if best_epoch == epoch:
            save_checkpoint(best, best_state)
        save_rows(out/"epochs.csv", hist)
        print(name, epoch, "/", n_epochs, hist[-1], "best", best_epoch, flush=True)
    save_checkpoint(final, snapshot)
    save_checkpoint(best, best_state)
    save_rows(out/"epochs.csv", hist)
    save_json(out/"selection.json", dict(completed_epochs=n_epochs, best_epoch=best_epoch, best_cd=best_cd,
              rule=cfg["validation"], sha256=digest(best), final_sha256=digest(final)))
    chosen,_ = selected_model(out, name, smoke)
    if smoke:
        resumed = torch.load(last, map_location="cpu", weights_only=True)
        restore(engine, resumed, loader, name, True)
        engine.net.load_state_dict(chosen["model"])
        next(predict(engine, valid, smoke=True))
        print("SMOKE OK", name)


def test(name, data, patch, out):
    selected_state, sha = selected_model(out, name)
    if selected_state["config"]["patch_sha"] != digest(patch):
        raise ValueError("Wrong repair patch file")
    path, meta = out/"test.npy", out/"test.json"
    frames = read_frames(data, "test")
    signature = dict(checkpoint=sha, epoch=selected_state["epoch"], frames=frames[2],
                     surface=digest(data/"test/eval_4x.h5"), dataset="weld")
    if path.exists() and meta.exists() and read(meta) == dict(signature, prediction=digest(path)):
        print(name, "test already complete")
        return
    seed(MODELS[name][2])
    engine = engine_for(name, data, patch)
    engine.net.load_state_dict(selected_state["model"], strict=True)
    values = np.stack([p for p,_ in predict(engine, frames)])
    if name == "B" and not np.array_equal(values[:,:2048],frames[0]):
        raise ValueError("B lost input points")
    save_array(path, values)
    save_json(meta, dict(signature, prediction=digest(path)))
    print(name, "test", values.shape, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("smoke","train","test"))
    p.add_argument("model", choices=MODELS)
    for key in ("data","patch","dest"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if a.action == "test":
        test(a.model, a.data, a.patch, a.dest)
    else:
        train(a.model, a.data, a.patch, a.dest, a.action=="smoke")


if __name__ == "__main__":
    main()
