"""One fresh 4x network per split. Resume partial epochs without repeating batches."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from fluid19.common import (ROOT, EPOCHS, INTERVAL, digest, guard_config, seed,
                            save_checkpoint, stamp)
from fluid23_pair import worker as prior
from fluid23_pair.patches import Patches
from weld5c.weldset import normalize
from . import BATCH_SIZES
from .adapter import Adapter
from .prepare import FILES, SOURCE

MODEL = "LiGAPU"
PROTOCOL = "fluid25-ligapu-clean4x-v1"
HERE = Path(__file__).resolve().parent
SAVE_STEPS = 500


def config(domain, api, train, val):
    a = api.args
    files = [HERE/name for name in ("worker.py", "adapter.py", "prepare.py", "runtime.py")]
    files += [SOURCE/name for name in FILES]
    files += [ROOT/name for name in (
        "fluid19/common.py", "fluid19/data19.py", "weld5c/weldset.py",
        "fluid22_pair/data.py", "fluid22_pair/worker.py", "fluid23_pair/patches.py",
        "fluid23_pair/worker.py", "fluid18_refine/metrics.py", "compare/evaluate_pugaussian_protocol.py",
        "compare/phys_liquid/fluid_test_common.py")]
    return dict(dataset=domain, model=MODEL, protocol=PROTOCOL, batch=a.batch_size,
                seed=a.seed, epochs=EPOCHS, interval=INTERVAL, patch=[256, 1024], frame=[2048, 8192],
                code=stamp(files), train=train.fingerprint, validation=val.fingerprint,
                val_count=len(val), pointops_sha256=digest(api.binary), versions=api.version,
                optimizer="Adam", lr=a.lr, weight_decay=a.weight_decay,
                lr_step=a.lr_decay_step, gamma=a.gamma, loss="local_geometric_integrity_loss",
                augmentation="paired XYZ rotation and isotropic scaling [0.8,1.2]",
                local_sigma=a.local_sigma, k=a.k, steps=a.num_iterations, step_size=a.test_step_size,
                normalization="input centroid and max radius", precision="FP32",
                rule="minimum CD_x1000 on complete validation, earlier epoch on ties",
                aggregation="equal sequences" if domain == "fluid" else "equal frames")


def learning_rate(cfg, epoch):
    # Equivalent to StepLR.step() after each epoch, including on resume.
    return cfg["lr"] * cfg["gamma"] ** ((epoch - 1) // cfg["lr_step"])


def update(api, net, opt, data, ids, check=False):
    net.train()
    x, y, _ = normalize(*data.batch(ids))
    opt.zero_grad(set_to_none=True)
    loss = api.loss(net, x, y)
    if loss.ndim or not torch.isfinite(loss):
        raise FloatingPointError("Non-finite or non-scalar LiGAPU training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), math.inf, error_if_nonfinite=True)
    if check:
        if not norm > 0:
            raise RuntimeError("Missing training gradient")
        missing = [k for k, p in net.named_parameters() if p.grad is None]
        unexpected = [k for k in missing if not any(x in k for x in (
            ".conv_bottle.", ".convs.2.attn_vector.", ".convs.2.glu_vector."))]
        if unexpected:
            raise RuntimeError(f"Unexpected missing gradients: {unexpected[:8]}")
        p = net.csa_regressor.mlp_3.weight
        before = p.detach().clone()
    opt.step()
    if check and (torch.equal(p, before) or not all(torch.isfinite(q).all() for q in net.parameters())):
        raise RuntimeError("Invalid optimizer update")
    return loss.item()


def smoke(api, cfg, train, val, out):
    """Exercise validation between updates and read back a disposable checkpoint."""
    torch.cuda.reset_peak_memory_stats()
    initial_free, capacity = torch.cuda.mem_get_info()
    seed(cfg["seed"])
    net = api.build()
    opt = api.optim(net)
    batch = cfg["batch"]
    first = update(api, net, opt, train, np.arange(batch), check=True)
    rows, _ = prior.infer(api, net, val, limit=1)
    if not all(p.requires_grad for p in net.parameters()):
        raise RuntimeError("Validation left training weights frozen")
    path = out / "check.pth"
    save_checkpoint(path, dict(model=net.state_dict(), optimizer=opt.state_dict()))
    state = torch.load(path, map_location="cpu", weights_only=True)
    other = api.build()
    other.load_state_dict(state["model"], strict=True)
    resume = api.optim(other)
    resume.load_state_dict(state["optimizer"])
    del net, opt, state
    second = update(api, other, resume, train, np.arange(batch, 2*batch), check=True)
    torch.cuda.synchronize()
    print("CHECK OK", cfg["dataset"], "batch", batch, "loss", first, second,
          "validation 2048 -> 8192", rows[0]["frame"],
          "peak allocated MiB", round(torch.cuda.max_memory_allocated()/2**20),
          "peak reserved MiB", round(torch.cuda.max_memory_reserved()/2**20),
          "initial free/total MiB", round(initial_free/2**20), "/", round(capacity/2**20), flush=True)


def restore(out, cfg, net, opt):
    path = out / "last.pth"
    if not path.exists():
        hist, rows = prior.restore(out, cfg, net, opt)
        return hist, rows, None
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["config"] != cfg:
        raise ValueError("Refusing incompatible LiGAPU resume")
    hist, rows, progress = obj["history"], obj["val_rows"], obj["progress"]
    if hist:
        prior.verify_history(hist, cfg)
    net.load_state_dict(obj["model"], strict=True)
    opt.load_state_dict(obj["optimizer"])
    if progress is not None:
        if (progress["epoch"] != len(hist)+1 or progress["epoch"] > cfg["epochs"]
                or not 0 < progress["seen"] <= cfg["train"]["patches"]
                or (progress["seen"] != cfg["train"]["patches"] and progress["seen"] % cfg["batch"])
                or not math.isfinite(progress["total"])):
            raise ValueError("Corrupt partial epoch")
    elif hist:
        # Finish publishing if the previous process stopped just after committing last.pth.
        prior.publish(out, cfg, net, hist, rows)
    else:
        raise ValueError("Empty checkpoint")
    if prior.chosen(hist)[1] and not (out/"best.pth").is_file():
        raise ValueError("Missing previously selected best.pth")
    print("RESUME", cfg["dataset"], "completed epochs", len(hist), "partial", progress, flush=True)
    return hist, rows, progress


def fit(api, cfg, train, val, out):
    seed(cfg["seed"])
    net = api.build()
    opt = api.optim(net)
    hist, best_rows, progress = restore(out, cfg, net, opt)
    n, batch = len(train), cfg["batch"]
    if n != cfg["train"]["patches"] or n % batch == 1:
        raise ValueError("Invalid patch count or singleton batch for SE BatchNorm")

    def commit(partial=None):
        prior.space(out, 48)
        save_checkpoint(out/"last.pth", dict(config=cfg, model=net.state_dict(),
                        optimizer=opt.state_dict(), history=hist, val_rows=best_rows, progress=partial))

    for epoch in range(len(hist)+1, cfg["epochs"]+1):
        prior.space(out, 48)
        lr = learning_rate(cfg, epoch)
        for group in opt.param_groups:
            group["lr"] = lr
        order = np.random.default_rng(cfg["seed"] + epoch).permutation(n)
        start = time.monotonic()
        seen, total = 0, 0.
        if progress:
            seen, total = progress["seen"], progress["total"]
            start -= progress["seconds"]
            progress = None
        for i in range(seen, n, batch):
            step = i // batch + 1
            # Independent RNG streams for augmentation, query jitter and dropout,
            # including when validation or an interruption precedes the next step.
            seed(cfg["seed"] + 100000 * epoch + step)
            ids = order[i:i+batch]
            total += len(ids) * update(api, net, opt, train, ids)
            seen = i + len(ids)
            if step == 1 or step % 200 == 0 or seen == n:
                print(f'{cfg["dataset"]} epoch={epoch}/{cfg["epochs"]} step={step}/{math.ceil(n/batch)} '
                      f'lr={lr:.6g} loss={total/seen:.6g} elapsed={time.monotonic()-start:.1f}s', flush=True)
            if step % SAVE_STEPS == 0 and seen != n:
                commit(dict(epoch=epoch, seen=seen, total=total, seconds=time.monotonic()-start))
        score, rows = None, []
        if epoch % cfg["interval"] == 0 or epoch == cfg["epochs"]:
            commit(dict(epoch=epoch, seen=n, total=total, seconds=time.monotonic()-start))
            rows, _ = prior.infer(api, net, val)
            score = float(prior.mean(cfg["dataset"], [r["CD_x1000"] for r in rows],
                                     [r["group"] for r in rows]))
            best = prior.chosen(hist)[0]
            if best is None or score < best:
                best_rows = rows
        hist.append(dict(epoch=epoch, train_loss=total/n, last_lr=lr, val_cd=score,
                         val_count=len(rows), seconds=round(time.monotonic()-start, 2)))
        prior.verify_history(hist, cfg)
        commit()
        prior.publish(out, cfg, net, hist, best_rows)
        print(cfg["dataset"], hist[-1], "best", prior.chosen(hist), flush=True)
    train.close()
    prior.test(api, cfg, net, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=prior.ROOTS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=BATCH_SIZES, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("LiGAPU requires CUDA")
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    print(sys.executable, torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flush=True)
    root = prior.ROOTS[args.domain]
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out, prefix=".runtime-") as tmp:
        api = Adapter(Path(tmp), args.batch, EPOCHS)
        train = Patches(args.domain, root, smoke=args.check_only)
        try:
            val = prior.Frames(args.domain, "val", root)
            if set(train.ids) & set(val.ids) or (args.domain == "fluid" and set(train.groups) & set(val.groups)):
                raise ValueError("Training and validation overlap")
            cfg = config(args.domain, api, train, val)
            print(cfg, flush=True)
            if args.check_only:
                smoke(api, cfg, train, val, Path(tmp))
            else:
                out = args.out / args.domain / MODEL
                guard_config(out, cfg)
                fit(api, cfg, train, val, out)
        finally:
            train.close()


if __name__ == "__main__":
    main()
