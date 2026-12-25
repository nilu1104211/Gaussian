"""Train the missing CD-only B arm, plus an optional equal-budget PU-CRN."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import math
import sys
import time

import torch
from torch.utils.data import DataLoader

from fluid19.common import (ROOT, digest, guard_config, read, save_checkpoint,
                            save_json, save_rows, stamp)

HERE = ROOT / "our/PUCRN-Fluid"
sys.path.insert(0, str(HERE))
from train_fluid import (ChamferLoss, CRNet, FluidDataset, H5Dataset, point_ops, restore_rng,
                         rng_state, seed_all, stable_seed, three_stage_cd, validate)
from fluid7_train import IndexedPatches
from fluid8_train import model_hash
from fluid10_direction import build_net, DESCRIPTION

PATCH_SHA = "d875b31e9f38afab4228c5d666bda761b7dcebfd6a5b0f0b2ecdcc5b17e6b319"
INITIAL_B = "f702c9c55d1e714de25b57266db7886e19bda9841131c716e429620ad787cca6"
SEED, BATCH, END = 42, 64, 50


def check_inputs(patches, reference):
    if digest(patches/"manifest.json") != PATCH_SHA:
        raise ValueError(f"Expected the original B patch manifest at {patches}")
    meta = read(patches/"manifest.json")
    if meta["config"].get("diagnostic"):
        raise ValueError("Diagnostic patches cannot be used here")
    sets = []
    for split, count in (("train", 6247), ("val", 810)):
        rows = meta[split]["frames"]
        if len(rows) != count or digest(patches/f"{split}.h5") != meta[split]["sha256"]:
            raise ValueError(f"Invalid {split} H5 or roster")
        sets.append({r["sequence_id"] for r in rows})
    if sets[0] & sets[1]:
        raise ValueError("Train and validation sequences overlap")
    expected = dict(direction="B", arm="L3", seed=SEED, batch_size=BATCH, lr=.001, lr_decay=.7,
                    lr_interval=50000, val_every=5, patch_manifest_sha256=PATCH_SHA,
                    initial_model_sha256=INITIAL_B, **DESCRIPTION["B"])
    if any(reference.get(k) != v for k, v in expected.items()):
        raise ValueError("B50 training provenance changed")
    # The published B50 carries the exact hashes of the shared training sources.
    for name, old in reference["sources"].items():
        if Path(name).name in ("fluid10_train.py", "fluid10_geometry.py", "fluid10_objective.py",
                               "fluid8_l3_train.py"):
            continue
        actual = sha256((ROOT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if old != actual:
            raise ValueError(f"Source differs from the original B training run: {name}")
    return meta


def new_net(name):
    if name in ("PU50", "PU95"):
        return CRNet("crn")
    if name in ("B_noL3", "B"):
        return build_net("B")
    raise ValueError(name)


def train(name, dest, patches, manifest, check):
    """No curvature cache, pair labels or refinement data enter this function."""
    if name not in ("B_noL3", "PU50"):
        raise ValueError(name)
    point_ops._cuda_ops = None
    seed_all(SEED)
    adapter = SimpleNamespace(dataset_adapter=SimpleNamespace(
        kind="E0", dataset_class=H5Dataset,
        args=SimpleNamespace(jitter=False, jitter_sigma=.005, jitter_max=.01)),
        config={"model_seed": SEED})
    limit = 2*BATCH if check else None
    train_set = IndexedPatches(patches, manifest, "train", adapter, limit)
    val_set = FluidDataset(patches, manifest, "val", adapter, limit)
    try:
        gen = torch.Generator()
        loader = DataLoader(train_set, batch_size=BATCH, shuffle=True, generator=gen, drop_last=True)
        val = DataLoader(val_set, batch_size=BATCH)
        if len(loader) != (2 if check else 1171) or not len(val):
            raise ValueError("Unexpected patch batch count")
        net = new_net(name).cuda()
        initial = model_hash(net)
        if name == "B_noL3" and initial != INITIAL_B:
            raise ValueError("Initial B weights differ from B + L3")
        end = 1 if check else END
        cfg = dict(protocol="fluid-cd-only-v1", model=name, dataset="fluid", check=check,
                   architecture=DESCRIPTION["B"] if name == "B_noL3" else "crn",
                   initialization="random", seed=SEED, batch_size=BATCH, epochs=end,
                   loss="three_stage_cd", lambda_curve=0., lambda_pair=0., lr=.001,
                   lr_interval=50000, lr_decay=.7, val_every=5, selection="fixed endpoint",
                   initial_model_sha256=initial, patch_manifest_sha256=PATCH_SHA,
                   training_code=stamp([Path(__file__).resolve(), HERE/"project.py",
                                        HERE/"fluid8_curvature.py"]),
                   torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
        guard_config(dest, cfg)
        loss_fn = ChamferLoss()
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], betas=(.9, .999))
        schedule = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=cfg["lr_decay"])
        last = dest/"last.pth"
        fixed = dest/f"epoch_{end:02d}.pth"
        history, step = [], 0
        if last.exists():
            state = torch.load(last, map_location="cpu", weights_only=False)
            history, step = state["history"], state["step"]
            if (state["config"] != cfg or state["epoch"] != len(history)
                    or not 1 <= len(history) <= end or step != len(history)*len(loader)
                    or [r["epoch"] for r in history] != list(range(1, len(history)+1))):
                raise ValueError(f"Invalid resume checkpoint at {last}")
            net.load_state_dict(state["model"], strict=True)
            opt.load_state_dict(state["optimizer"])
            schedule.load_state_dict(state["scheduler"])
            restore_rng(state["rng"])
            save_rows(dest/"epochs.csv", history)
            del state
        elif fixed.exists() or (dest/"epochs.csv").exists():
            raise ValueError(f"Missing {last} in an existing run")
        print(name, "resume epoch", len(history), "target", end, "init", initial, flush=True)
        for epoch in range(len(history)+1, end+1):
            start = time.monotonic()
            net.train()
            train_set.epoch = epoch
            gen.manual_seed(stable_seed(SEED, "native-shuffle", epoch))
            total = 0.
            for batch in loader:
                opt.zero_grad(set_to_none=True)
                stages = net(batch["input"].cuda().transpose(1, 2))
                loss = three_stage_cd(stages, batch["gt"].cuda(), batch["radius"].cuda(), loss_fn)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{name} nonfinite CD at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
                opt.step()
                # Match fluid10_train.py, including the pre-increment decay check.
                if step and step % cfg["lr_interval"] == 0:
                    schedule.step()
                step += 1
                total += loss.item()
                del stages, loss
                if step == 1 or step % 500 == 0:
                    print(name, "epoch", epoch, "step", step, "/", end*len(loader), flush=True)
            cd = None
            if epoch == 1 or epoch % cfg["val_every"] == 0 or epoch == end:
                cd = float(validate(net, val, "cuda"))
                if not math.isfinite(cd):
                    raise FloatingPointError("Nonfinite patch validation CD")
            history.append(dict(epoch=epoch, step=step, train_cd=total/len(loader),
                                lr=opt.param_groups[0]["lr"], val_patch_CD_sq=cd,
                                seconds=round(time.monotonic()-start, 2)))
            save_checkpoint(last, dict(config=cfg, model=net.state_dict(), epoch=epoch, step=step,
                                       history=history, optimizer=opt.state_dict(),
                                       scheduler=schedule.state_dict(), rng=rng_state()))
            save_rows(dest/"epochs.csv", history)
            print(name, history[-1], flush=True)
        if not fixed.exists():
            save_checkpoint(fixed, dict(config=cfg, model=net.state_dict(), epoch=end, step=step))
        saved = torch.load(fixed, map_location="cpu", weights_only=True)
        if saved["config"] != cfg or saved["epoch"] != end or saved["step"] != step:
            raise ValueError(f"Inconsistent endpoint at {fixed}")
        before = model_hash(net)
        net.load_state_dict(saved["model"], strict=True)
        if model_hash(net) != before:
            raise ValueError("Endpoint and latest weights disagree")
        save_json(dest/"selection.json", dict(model=name, epoch=end, step=step, sha256=digest(fixed),
                                              rule=cfg["selection"], check=check))
        return fixed
    finally:
        train_set.close()
        val_set.close()
