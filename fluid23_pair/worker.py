"""Single model worker. Training, selection and test data are consumed in that order."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from compare.phys_liquid.fluid_test_common import sample_seed
from fluid18_refine.metrics import point_scores
from fluid19.common import (ROOT, EPOCHS, INTERVAL, guard_config, seed, stamp, digest, read,
                            save_array, save_checkpoint, save_json, save_rows)
from fluid22_pair.data import Frames
from fluid22_pair.worker import chosen, mean, space
from weld5c.weldset import normalize
from .ops import pointnet2

HERE = Path(__file__).resolve().parent
OUT = ROOT / "compare/phys-liquid-runs/fluid23-pair-v1"
ROOTS = {"weld": Path(os.environ.get("WELD_ROOT", ROOT.parent/"weld5c_v1")),
         "fluid": Path(os.environ.get("FLUID_ROOT", ROOT.parent/"fluid_resampling/processed"))}
if not ROOTS["weld"].is_dir() and "WELD_ROOT" not in os.environ:
    ROOTS["weld"] = ROOT/"data/weld5c_v1"
MODELS = {"LGSur-Net": ("LGSur-Net-main", "lg", 32, 42),
          "APU-SMOG": ("apusmog-main", "apu", 16, 0)}
PROTOCOL = "fluid23-patch4x-v1"


def adapter(model):
    if model == "LGSur-Net":
        from . import lg
        return lg
    if model == "APU-SMOG":
        from . import apu
        return apu
    raise ValueError(model)


def config(domain, model, train, val):
    src, module, batch, initial = MODELS[model]
    folder = ROOT/"n_compare"/src
    files = [HERE/f for f in ("worker.py", "ops.py", "patches.py", module+".py")]
    files.extend(ROOT/f for f in ("fluid19/common.py", "fluid19/data19.py", "fluid22_pair/data.py",
                     "fluid22_pair/worker.py", "weld5c/weldset.py", "compare/evaluate_pugaussian_protocol.py",
                     "compare/phys_liquid/fluid_test_common.py"))
    if module == "lg":
        files.extend([folder/"model/PU.py", folder/"util/loss.py"])
    else:
        files.extend((folder/"models").glob("*.py"))
        files.extend(folder/f for f in ("configs/apusmog_pu1k.yaml", "optimizer.py", "engine.py",
                     "utils/io.py", "utils/misc.py", "third_party/__init__.py",
                     "third_party/lib_pointtransformer/__init__.py",
                     "third_party/lib_pointtransformer/pointops/__init__.py",
                     "third_party/lib_pointtransformer/pointops/functions/__init__.py",
                     "utils/util.py", "utils/pc_util.py", "utils/losses.py", "utils/torch_tensor_functions.py",
                     "third_party/lib_pointtransformer/pointops/functions/pointops.py"))
    pointnet2()
    binary = Path(sys.modules["pointnet2_ops._ext"].__file__)
    return dict(dataset=domain, model=model, protocol=PROTOCOL, batch=batch, seed=initial,
                code=stamp(files), train=train.fingerprint, validation=val.fingerprint,
                epochs=EPOCHS, interval=INTERVAL, torch=str(torch.__version__),
                pointnet2_sha256=digest(binary), patch=[256, 1024], frame=[2048, 8192],
                normalization="input centroid and max radius", precision="FP32",
                rule="minimum CD_x1000 on complete validation, earlier epoch on ties",
                aggregation="equal sequences" if domain == "fluid" else "equal frames")


@torch.no_grad()
def predict(api, net, frames, i):
    key, x, gt = frames[i]
    group = frames.groups[i] if frames.domain == "fluid" else "weld_new"
    frame_seed = sample_seed(group, int(key.rsplit("_", 1)[-1]))
    seed(frame_seed)
    center = x.mean(axis=0, dtype=np.float64)
    radius = np.linalg.norm(x - center, axis=1).max()
    if not np.isfinite(radius) or radius <= 1e-10:
        raise ValueError(f"Degenerate input cloud: {key}")
    obs = torch.as_tensor((x-center)/radius, device=next(net.parameters()).device, dtype=torch.float32)
    cloud, stats = api.predict_with_stats(net, obs, frame_seed)
    pred = np.ascontiguousarray(cloud.cpu().numpy()*radius + center, dtype="f4")
    if pred.shape != (8192, 3) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid prediction for {key}")
    cd = float(point_scores(pred, gt)["CD"] * 1000)
    if not math.isfinite(cd):
        raise FloatingPointError(f"Nonfinite CD for {key}")
    return pred, dict(frame=key, group=frames.groups[i], CD_x1000=cd, **stats)


def infer(api, net, frames, limit=None):
    net.eval()
    rows, arrays = [], []
    count = len(frames) if limit is None else limit
    for i in range(count):
        pred, row = predict(api, net, frames, i)
        if row["frame"] != frames.ids[i]:
            raise ValueError("Frame order changed")
        if frames.split == "test":
            arrays.append(pred)
        rows.append(row)
        if i == 0 or (i+1) % 50 == 0:
            print(frames.split, i+1, "/", count, row, flush=True)
    if not rows or (limit is None and len(rows) != len(frames)):
        raise ValueError("Incomplete inference")
    return rows, arrays


def train_epoch(api, net, opt, data, cfg, epoch, smoke=False):
    # Epoch-local random streams make a resumed epoch independent of intervening evaluations.
    seed(cfg["seed"] + 1009 * epoch)
    batch = cfg["batch"]
    n = 2*batch if smoke else len(data)
    if n > len(data) or n == 0:
        raise ValueError(f"Insufficient patches: requested {n} from {len(data)}")
    order = np.random.default_rng(cfg["seed"]+epoch).permutation(n)
    steps = math.ceil(n / batch)
    net.train()
    device = next(net.parameters()).device
    total = 0.
    started = time.monotonic()
    for step, idx in enumerate(range(0, n, batch)):
        ids = order[idx:idx+batch]
        x, y = data.batch(ids)
        obs, target, _ = normalize(x, y)
        obs = torch.from_numpy(obs).to(device)
        target = torch.from_numpy(target).to(device)
        # LGSur's upstream warm-up starts at zero. Check two updates just inside the warm-up.
        progress = ((epoch-1)*steps + step)/(cfg["epochs"]*steps)
        lr = api.lr_at(.01 + step*.005 if smoke else progress)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = api.loss(net, obs, target)
        if loss.ndim or not torch.isfinite(loss):
            raise FloatingPointError(f"Invalid loss at epoch={epoch}, patch={idx}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), math.inf, error_if_nonfinite=True)
        if smoke:
            if not norm > 0:
                raise ValueError("No gradient")
            if step == 0:
                missing = [name for name,p in net.named_parameters() if p.requires_grad and p.grad is None]
                print("Parameters without training gradient:", missing, flush=True)
            param = max((p for p in net.parameters() if p.grad is not None),
                        key=lambda p: float(p.grad.abs().max()))
            before = param.detach().clone()
        opt.step()
        if smoke and (torch.equal(before, param) or not all(torch.isfinite(p).all() for p in net.parameters())):
            raise ValueError("Train check did not produce a finite parameter update")
        total += float(loss.detach()) * len(ids)
        if step == 0 or (step+1) % 200 == 0:
            print(f"epoch={epoch} step={step+1}/{steps} lr={lr:.6g} loss={total/(idx+len(ids)):.6g} "
                  f"elapsed={time.monotonic()-started:.1f}s", flush=True)
    return total / n, lr


def verify_history(history, cfg):
    if not 1 <= len(history) <= cfg["epochs"]:
        raise ValueError("Invalid history length")
    for i, row in enumerate(history, 1):
        due = (i % cfg["interval"] == 0 or i == cfg["epochs"])
        cd = row["val_cd"]
        if (row["epoch"] != i or due != (cd is not None)
                or (due and (not math.isfinite(cd) or row["val_count"] != cfg["val_count"]))):
            raise ValueError(f"Incomplete or inconsistent validation record for epoch {i}")


def publish(out, cfg, net, hist, best_rows):
    """last.pth is authoritative. A restart can finish publishing an interrupted new best."""
    verify_history(hist, cfg)
    save_rows(out/"epochs.csv", hist)
    value, epoch = chosen(hist)
    if not epoch:
        return
    if len(best_rows) != cfg["val_count"]:
        raise ValueError("Incomplete best validation rows")
    dst = out/"best.pth"
    if epoch == len(hist):
        save_checkpoint(dst, dict(config=cfg, model=net.state_dict(), epoch=epoch, cd=value))
        save_rows(out/"best_val_frames.csv", best_rows)
    if len(hist) == cfg["epochs"]:
        saved = torch.load(dst, map_location="cpu", weights_only=True)
        if (saved["config"], saved["epoch"], saved["cd"]) != (cfg, epoch, value):
            raise ValueError("Best checkpoint does not match validation history")
        save_json(out/"selection.json", dict(completed_epochs=len(hist), best_epoch=epoch,
                  best_cd=value, rule=cfg["rule"], sha256=digest(dst)))


def restore(out, cfg, net, opt):
    path = out/"last.pth"
    if not path.exists():
        if any((out/name).exists() for name in ("best.pth", "epochs.csv", "selection.json")):
            raise ValueError("Missing last.pth in an existing training run")
        return [], []
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["config"] != cfg:
        raise ValueError("Incompatible resume config")
    hist, rows = saved["history"], saved["val_rows"]
    verify_history(hist, cfg)
    net.load_state_dict(saved["model"], strict=True)
    opt.load_state_dict(saved["optimizer"])
    publish(out, cfg, net, hist, rows)
    if chosen(hist)[1] and not (out/"best.pth").is_file():
        raise ValueError("Best checkpoint missing")
    return hist, rows


def fit(api, cfg, train, val, out, smoke=False):
    seed(cfg["seed"])
    net = api.build()
    opt = api.optim(net)
    hist, best_rows = ([], []) if smoke else restore(out, cfg, net, opt)
    for epoch in range(len(hist)+1, (1 if smoke else cfg["epochs"])+1):
        start = time.monotonic()
        space(out, 200)
        loss, lr = train_epoch(api, net, opt, train, cfg, epoch, smoke)
        score, rows = None, []
        if smoke or epoch % cfg["interval"] == 0 or epoch == cfg["epochs"]:
            rows, _ = infer(api, net, val, limit=1 if smoke else None)
            score = float(mean(cfg["dataset"], [r["CD_x1000"] for r in rows], [r["group"] for r in rows]))
            if chosen(hist)[0] is None or score < chosen(hist)[0]:
                best_rows = rows
        hist.append(dict(epoch=epoch, train_loss=loss, last_lr=lr, val_cd=score, val_count=len(rows),
                         seconds=round(time.monotonic()-start, 2)))
        print(cfg["dataset"], cfg["model"], hist[-1], "best", chosen(hist), flush=True)
        if smoke:
            print("CHECK OK: 2 updates + full validation frame. Peak allocated MiB:",
                  round(torch.cuda.max_memory_allocated()/2**20), flush=True)
            return
        space(out, 200)
        save_checkpoint(out/"last.pth", dict(config=cfg, model=net.state_dict(),
                        optimizer=opt.state_dict(), history=hist, val_rows=best_rows))
        publish(out, cfg, net, hist, best_rows)
    train.close()
    test(api, cfg, net, out)


def test(api, cfg, net, out):
    meta = read(out/"selection.json")
    best = out/"best.pth"
    if digest(best) != meta["sha256"] or meta["completed_epochs"] != cfg["epochs"]:
        raise ValueError("Unverified selection")
    frames = Frames(cfg["dataset"], "test", ROOTS[cfg["dataset"]])
    pred, rec, table = out/"test.npy", out/"test.json", out/"test_frames.csv"
    info = dict(checkpoint=meta["sha256"], epoch=meta["best_epoch"],
                frames=frames.ids, source=frames.fingerprint)
    if (rec.exists() and pred.exists() and table.exists()
            and read(rec) == dict(info, prediction=digest(pred), scores=digest(table))):
        print("Already tested", out)
        return
    space(out, 150)
    saved = torch.load(best, map_location="cpu", weights_only=True)
    if saved["config"] != cfg or (saved["epoch"], saved["cd"]) != (meta["best_epoch"], meta["best_cd"]):
        raise ValueError("Mismatched selection")
    net.load_state_dict(saved["model"], strict=True)
    rows, preds = infer(api, net, frames)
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
    print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
    domain, model = args.domain, args.model
    OUT.mkdir(parents=True, exist_ok=True)
    from .patches import Patches
    train = Patches(domain, ROOTS[domain], smoke=args.check_only)
    try:
        val = Frames(domain, "val", ROOTS[domain])
        if set(train.ids) & set(val.ids) or (domain == "fluid" and set(train.groups) & set(val.groups)):
            raise ValueError("Training and validation data overlap")
        cfg = config(domain, model, train, val)
        cfg["val_count"] = len(val)
        print(cfg, flush=True)
        out = OUT/domain/model
        if not args.check_only:
            guard_config(out, cfg)
        fit(adapter(model), cfg, train, val, OUT if args.check_only else out, args.check_only)
    finally:
        train.close()


if __name__ == "__main__":
    main()
