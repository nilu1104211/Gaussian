"""One domain / network in a fresh interpreter. Only validation CD selects weights."""
from __future__ import annotations

import argparse
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from fluid19.common import (ROOT, EPOCHS, INTERVAL, guard_config, stamp, digest, seed,
                            save_array, save_checkpoint, save_json, save_rows, read)
from compare.phys_liquid.fluid_test_common import sample_seed
from evaluate_pugaussian_protocol import point_scores
from .data import Frames
from .sampling import gpu_fps

HERE = Path(__file__).resolve().parent
MODELS = {"OUNet": ("upsample-clean-master", 4, 42), "SPU-IMR": ("spu-imr-main", 8, 2024)}
OUT = ROOT/"compare/phys-liquid-runs/fluid22-pair-v2"
# A v1 launcher can outlive a git pull and import the new worker for its next job.
if os.environ.get("FLUID22_LOCK") == "8" and not (
        (OUT/".queue.lock").is_file() and os.path.samefile(8, OUT/".queue.lock")):
    raise RuntimeError("The queue holds a different run's lock. Restart with fluid22_pair/start.sh.")
ROOTS = {"weld": ROOT.parent/"weld5c_v1", "fluid": ROOT.parent/"fluid_resampling/processed"}
PROTOCOL = "fluid22-original-splits-v1"


def space(folder, write_mib=0):
    free = shutil.disk_usage(folder).free
    if free < (2048 + write_mib) * 2**20:
        raise OSError(f"Low disk: {free/2**30:.2f} GiB free. Reserve 2 GiB plus {write_mib} MiB for next write. Resume after freeing space.")


def mean(domain, values, groups):
    a = np.asarray(values, dtype=np.float64)
    if len(a) != len(groups) or not len(a) or not np.isfinite(a).all():
        raise ValueError("Expected one finite score per frame")
    if domain == "fluid":
        g = np.asarray(groups)
        a = np.stack([a[g == s].mean(axis=0) for s in np.unique(g)])
    return a.mean(axis=0)


def box(x):
    """One isotropic transform, always estimated from input alone."""
    lo, hi = x.min(axis=-2, keepdims=True), x.max(axis=-2, keepdims=True)
    width = (hi - lo).max(axis=-1, keepdims=True)
    if not np.all((width > 1e-10) & np.isfinite(width)):
        raise ValueError("Degenerate input")
    return (lo + hi) * .5, width


def chosen(history):
    return min(((r["val_cd"], r["epoch"]) for r in history if r["val_cd"] is not None),
               default=(None, 0))


def adapter(model):
    if model == "OUNet":
        from . import ounet
        return ounet
    if model == "SPU-IMR":
        from . import spu
        return spu
    raise ValueError(model)


def config(domain, model, train, val):
    src, batch, initial = MODELS[model]
    folder = ROOT/"n_compare"/src
    files = [HERE/p for p in ("worker.py", "data.py", "sampling.py",
                              "spu.py" if model == "SPU-IMR" else "ounet.py")]
    files += [ROOT/p for p in ("fluid19/data19.py", "weld5c/weldset.py",
                                "compare/evaluate_pugaussian_protocol.py")]
    files += [p for p in folder.rglob("*") if p.suffix in (".py", ".yaml", ".cu", ".cpp", ".h", ".cuh")
              and not {"build", "dist", "out"}.intersection(p.relative_to(folder).parts)]
    _, backend = gpu_fps()
    abi = {"fps": digest(backend) if backend else "torch"}
    if model == "SPU-IMR":
        import _emd_ext._emd as emd
        abi["emd"] = digest(Path(emd.__file__))
    return dict(dataset=domain, model=model, protocol=PROTOCOL, batch=batch, seed=initial,
                code=stamp(files), train=train.fingerprint, val=val.fingerprint,
                epochs=EPOCHS, interval=INTERVAL, torch=str(torch.__version__), operators=abi,
                rule="minimum complete validation CD_x1000, earlier epoch on ties",
                aggregation="equal sequences" if domain == "fluid" else "equal frames")


@torch.no_grad()
def predict(api, net, frames, i):
    key, x, gt = frames[i]
    group = frames.groups[i] if frames.domain == "fluid" else "weld_new"
    frame_seed = sample_seed(group, int(key.rsplit("_", 1)[-1]))
    seed(frame_seed)
    center, width = box(x)
    obs = torch.from_numpy((x - center) / width).to(next(net.parameters()).device)
    cloud, stats = api.predict_with_stats(net, obs, frame_seed)
    pred = np.ascontiguousarray(cloud.cpu().numpy()*width + center, dtype=np.float32)
    if pred.shape != (8192, 3) or not np.isfinite(pred).all():
        raise ValueError(f"Bad prediction for {key}")
    cd = float(point_scores(pred, gt)["CD"] * 1000)
    if not math.isfinite(cd):
        raise ValueError(f"Nonfinite CD for {key}")
    return pred, dict(frame=key, group=frames.groups[i], CD_x1000=cd, **stats)


def infer(api, net, frames, limit=None):
    net.eval()
    detail, arrays = [], []
    count = len(frames) if limit is None else limit
    for i in range(count):
        try:
            pred, row = predict(api, net, frames, i)
        except getattr(api, "PredictionLimit", ()) as exc:
            if frames.split != "val":
                raise RuntimeError(f"Cannot evaluate test frame {frames.ids[i]}: {exc}") from exc
            print("Validation incomplete:", frames.ids[i], str(exc), flush=True)
            return None, [], str(frames.ids[i]) + ": " + str(exc)
        if frames.split == "test":
            arrays.append(pred)
        detail.append(row)
        if (i+1) % 50 == 0 or i == 0:
            print(frames.split, i+1, "/", count, "native", row.get("native_points"),
                  "passes", row.get("passes"), flush=True)
    return arrays, detail, ""


def train_epoch(api, net, optimizer, pairs, cfg, epoch, smoke=False):
    seed(cfg["seed"] + 1009*epoch)
    order = np.random.default_rng(cfg["seed"] + epoch).permutation(len(pairs))
    batch = cfg["batch"]
    net.train()
    total = 0.
    start = time.monotonic()
    for j in range(0, len(order), batch):
        if j % (batch*500) == 0:
            space(OUT)
        group = [pairs[i] for i in order[j:j+batch]]
        x = np.stack([r[1] for r in group])
        center, width = box(x)
        device = next(net.parameters()).device
        obs = torch.from_numpy((x-center)/width).to(device)
        target = None
        if cfg["model"] == "OUNet":
            target = torch.from_numpy((np.stack([r[2] for r in group])-center)/width).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = api.loss(net, obs, target)
        if loss.ndim or not torch.isfinite(loss):
            raise FloatingPointError(f"Bad training loss, epoch={epoch} offset={j}")
        loss.backward()
        # Check the norm without clipping or rescaling the original gradients.
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), math.inf, error_if_nonfinite=True)
        if smoke and not norm > 0:
            raise ValueError("No training gradient")
        optimizer.step()
        total += float(loss.detach()) * len(group)
        if not smoke and (j == 0 or (j//batch+1) % 100 == 0):
            print(f"epoch {epoch}  {j+len(group)}/{len(pairs)}  loss={total/(j+len(group)):.6g}  "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
    return total / len(order)


def restore(out, cfg, net, opt, schedule):
    path = out/"last.pth"
    if not path.is_file():
        if any((out/n).exists() for n in ("best.pth", "selection.json", "epochs.csv")):
            raise ValueError("Missing training state")
        return [], []
    state = torch.load(path, map_location="cpu", weights_only=True)
    hist, rows = state["history"], state["val_rows"]
    if (state["config"] != cfg or not 1 <= len(hist) <= cfg["epochs"]
            or [h["epoch"] for h in hist] != list(range(1, len(hist)+1))):
        raise ValueError("Incompatible resume state")
    net.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["scheduler"])
    publish(out, cfg, net, hist, rows, recovery=True)
    return hist, rows


def publish(out, cfg, net, history, rows, recovery=False):
    """Commit last first. If interrupted after that write, it can regenerate a new best."""
    value, epoch = chosen(history)
    save_rows(out/"epochs.csv", history)
    if not epoch:
        return
    dst = out/"best.pth"
    if epoch == len(history) and not (recovery and dst.exists() and (out/"selection.json").exists()):
        space(out, 200)
        save_checkpoint(dst, dict(model=net.state_dict(), config=cfg, epoch=epoch, cd=value))
        save_rows(out/"best_val_frames.csv", rows)
    if recovery or len(history) == cfg["epochs"]:
        best = torch.load(dst, map_location="cpu", weights_only=True)
        if (best["config"], best["epoch"], best["cd"]) != (cfg, epoch, value):
            raise ValueError("Inconsistent best weights")
    if len(history) == cfg["epochs"]:
        save_json(out/"selection.json", dict(completed_epochs=len(history), best_epoch=epoch,
                  best_cd=value, rule=cfg["rule"], sha256=digest(dst)))


def fit(api, cfg, train, val, out, smoke):
    seed(cfg["seed"])
    net = api.build()
    opt, schedule = api.optim(net, cfg["epochs"])
    hist, rows = ([], []) if smoke else restore(out, cfg, net, opt, schedule)
    n = 1 if smoke else cfg["epochs"]
    if len(hist) < n:
        # One CPU copy per active worker. No duplicated dataset on disk.
        count = 2*cfg["batch"] if smoke else len(train)
        print("Reading training pairs", count, "resume epoch", len(hist))
        pairs = [train[i] for i in range(count)]
    for epoch in range(len(hist)+1, n+1):
        space(out, 600)
        t = time.monotonic()
        lr = float(opt.param_groups[0]["lr"])
        loss = train_epoch(api, net, opt, pairs, cfg, epoch, smoke)
        if cfg["model"] == "OUNet":
            schedule.step()
        else:
            schedule.step(epoch)
        value, problem = None, ""
        if smoke or epoch % cfg["interval"] == 0 or epoch == n:
            _, details, problem = infer(api, net, val, limit=1 if smoke else None)
            if not problem:
                value = float(mean(cfg["dataset"], [r["CD_x1000"] for r in details],
                                   [r["group"] for r in details]))
                if chosen(hist)[0] is None or value < chosen(hist)[0]:
                    rows = details
        hist.append(dict(epoch=epoch, train_loss=loss, lr=lr, val_cd=value, issue=problem,
                         seconds=round(time.monotonic()-t, 2)))
        print(cfg["dataset"], cfg["model"], hist[-1], "best", chosen(hist), flush=True)
        if smoke:
            print("TRAIN CHECK OK; validation", "pending (untrained tree)" if problem else "OK",
                  "peak MiB", round(torch.cuda.max_memory_allocated()/2**20))
            return
        space(out, 600)
        save_checkpoint(out/"last.pth", dict(config=cfg, model=net.state_dict(),
                        optimizer=opt.state_dict(), scheduler=schedule.state_dict(),
                        history=hist, val_rows=rows))
        publish(out, cfg, net, hist, rows)
    if not chosen(hist)[1]:
        raise ValueError("No epoch produced a complete validation set. Test prohibited.")
    test(api, cfg, net, out)


def test(api, cfg, net, out):
    meta = read(out/"selection.json")
    best = out/"best.pth"
    if digest(best) != meta["sha256"] or meta["completed_epochs"] != cfg["epochs"]:
        raise ValueError("Unverified selection")
    saved = torch.load(best, map_location="cpu", weights_only=True)
    if saved["config"] != cfg or (saved["epoch"], saved["cd"]) != (meta["best_epoch"], meta["best_cd"]):
        raise ValueError("Weights and selection do not agree")
    frames = Frames(cfg["dataset"], "test", ROOTS[cfg["dataset"]])
    pred, rec = out/"test.npy", out/"test.json"
    info = dict(checkpoint=meta["sha256"], epoch=meta["best_epoch"],
                frames=frames.ids, source=frames.fingerprint)
    table = out/"test_frames.csv"
    if (rec.exists() and pred.exists() and table.exists()
            and read(rec) == dict(info, prediction=digest(pred), scores=digest(table))):
        print("Already tested", out)
        return
    space(out, 150)
    net.load_state_dict(saved["model"], strict=True)
    preds, rows, _ = infer(api, net, frames)
    save_array(pred, np.stack(preds))
    save_rows(table, rows)
    save_json(rec, dict(info, prediction=digest(pred), scores=digest(table)))
    print("TEST OK", cfg["model"], len(rows), "CD_x1000",
          mean(cfg["dataset"], [r["CD_x1000"] for r in rows], frames.groups))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("domain", choices=ROOTS)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    domain, model = args.domain, args.model
    OUT.mkdir(parents=True, exist_ok=True)
    train, val = (Frames(domain, split, ROOTS[domain]) for split in ("train", "val"))
    if set(train.ids) & set(val.ids) or (domain == "fluid" and set(train.groups) & set(val.groups)):
        raise ValueError("Training and validation splits overlap")
    cfg = config(domain, model, train, val)
    print(cfg)
    out = OUT/domain/model
    if not args.check_only:
        guard_config(out, cfg)
    fit(adapter(model), cfg, train, val, OUT if args.check_only else out, args.check_only)


if __name__ == "__main__":
    main()
