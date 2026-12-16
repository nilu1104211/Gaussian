"""Train PUFM from scratch on the shared Phys-Liquid H5 patches."""
import copy
import csv
import json
import math
from pathlib import Path
import random
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

import fluid_native as native
from fluid_test_common import dump
from training_data import sha256

COMMIT = "c8b28c6e956de8265f7fed59b99cbf64cbca6f3a"
# Same manifest as fluid10-bcd/B/train/config.json, including the two H5 hashes.
B_MANIFEST = "d875b31e9f38afab4228c5d666bda761b7dcebfd6a5b0f0b2ecdcc5b17e6b319"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify(cache, smoke):
    path = cache / "manifest.json"
    fingerprint = sha256(path)
    manifest = read_json(path)
    if not smoke and (fingerprint != B_MANIFEST or manifest["config"]["diagnostic"]):
        raise ValueError("Expected the frozen Phys-Liquid patch manifest used by B. Check --patches.")
    seen = set()
    for split, count in (("train", 74964), ("val", 3240)):
        info = manifest[split]
        size = info["patch_count"]
        sequences = {f["sequence_id"] for f in info["frames"]}
        if (not sequences or seen & sequences or (not smoke and size != count)
                or size != len(info["frames"]) * info["patches_per_frame"]):
            raise ValueError(f"Invalid {split} split")
        seen.update(sequences)
        path = cache / (split + ".h5")
        if sha256(path) != info["sha256"]:
            raise ValueError(f"H5 hash mismatch in {path}")
        with h5py.File(path, "r") as h:
            if h.attrs["split"] != split or any(
                    h[f"poisson_{n}"].shape != (size, n, 3) for n in (256, 1024)):
                raise ValueError(f"Unexpected patch format in {path}")
        print(f"{path}  {size} patches, {len(sequences)} sequences", flush=True)
    return manifest, fingerprint


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def restore(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def validation_frames(processed, info, smoke):
    root = processed / "val_full_boundary_2048_8192_v1"
    path = root / "sample_manifest.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(r["sequence_id"], int(r["frame_id"])) for r in rows}
    expected = {(r["sequence_id"], int(r["frame_id"])) for r in info["frames"]}
    if (len(keys) != 810 or len(rows) != len(keys) or (not smoke and keys != expected)
            or any(r["split"] != "val" or r["status"] != "success" for r in rows)):
        raise ValueError("Validation frames differ from the frozen Phys-Liquid split")
    if smoke:
        rows = rows[:1]
    # Read XYZ once, mirroring PUDataset_test, with manifest-paired inputs and GT.
    tensors = []
    for field, size in (("input_path", 2048), ("gt_path", 8192)):
        points = np.stack([np.loadtxt(root / row[field], dtype=np.float32) for row in rows])
        if points.shape != (len(rows), size, 3) or not np.isfinite(points).all():
            raise ValueError(f"Bad validation XYZ in {field}")
        tensors.append(torch.from_numpy(points))
    return TensorDataset(*tensors)


def random_state():
    algorithm, keys, position, gaussian, cache = np.random.get_state()
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                python=random.getstate(), numpy=(algorithm, keys.tolist(), position, gaussian, cache))


def restore_random(state):
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def validate(model, loader, metric):
    model.eval()
    score = sum(native.validation_cd(model, metric, x, y) for x, y in loader) / len(loader)
    if not math.isfinite(score):
        raise FloatingPointError("Non-finite validation CD")
    return score


def train(args):
    smoke = args.action == "smoke"
    folder = args.run / "train"
    cache = args.patches
    manifest, fingerprint = verify(cache, smoke)
    epochs = 1 if smoke else args.epochs
    config = dict(model=args.model, source=COMMIT, initialization="scratch", seed=args.seed, epochs=epochs,
                  patch_manifest_sha256=fingerprint, train_h5_sha256=manifest["train"]["sha256"],
                  val_h5_sha256=manifest["val"]["sha256"], diagnostic=smoke, batch_size=args.batch_size,
                  workers=args.workers, lr=1e-4, optimizer="Adam", val_every=args.val_every,
                  selection="minimum_validation_full_frame_CD", input_policy="PUFM random 256 from GT 1024",
                  val_manifest_sha256=sha256(args.processed / "val_full_boundary_2048_8192_v1/sample_manifest.csv"),
                  print_rate=50, ema_decay=0.995, grad_scaler=True, autocast=False,
                  recompute=not args.no_recompute, validation_batch_size=1, update_steps=5,
                  sources={name: sha256(native.HERE / name) for name in
                           ("fluid_train.py", "fluid_native.py", "models/diffusion.py",
                            "models/pointnet2_util.py", "models/utils.py", "dataset/dataset.py",
                            "dataset/utils.py", "emd_assignment/emd_module.py",
                            "emd_assignment/emd_assignment/emd_cuda.cu")})
    folder.mkdir(exist_ok=True, parents=True)
    config_file = folder / "config.json"
    if config_file.exists() and read_json(config_file) != config:
        raise ValueError("Different training settings. Use a fresh --run directory.")
    dump(config_file, config)
    last, best = folder / "last.pth", folder / "best.pth"
    state = restore(last) if last.exists() else None
    start = state["epoch"] + 1 if state else 1
    if state and (not best.exists() or state["config"] != config):
        raise ValueError("Inconsistent training checkpoint")
    if start > epochs:
        dump(folder / "status.json", state["status"])
        print(f"Training already finished at epoch {epochs}", flush=True)
        return
    runtime = native.cuda_modules(True)
    runtime.update(patches=str(cache.resolve()), emd_sha256=sha256(runtime["emd"]),
                   pointops_sha256=sha256(runtime["pointops"]))
    dump(folder / "runtime.json", runtime)
    from Chamfer3D.dist_chamfer_3D import chamfer_3DDist
    from emd_assignment.emd_module import emdModule
    from models.diffusion import EMA
    from models.utils import set_seed
    set_seed(args.seed)
    dataset = native.training_set(cache / "train.h5")
    if smoke:
        dataset = Subset(dataset, range(min(len(dataset), args.batch_size * 2)))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val = validation_frames(args.processed, manifest["val"], smoke)
    val_loader = DataLoader(val, batch_size=1, shuffle=False, num_workers=args.workers)
    metric = chamfer_3DDist()
    model = native.model_for(args.model)
    aligner = emdModule()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scaler = torch.amp.GradScaler("cuda")
    ema = EMA(config["ema_decay"])
    shadow = copy.deepcopy(model).eval().requires_grad_(False)
    if config["recompute"]:
        native.reduce_activation_memory(model)
    best_cd, best_epoch = math.inf, 0
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        shadow.load_state_dict(state["ema"])
        ema.step = state["ema_step"]
        restore_random(state["rng"])
        best_cd, best_epoch = state["best_cd"], state["best_epoch"]
        del state
    for epoch in range(start, epochs + 1):
        model.train()
        start_time = time.monotonic()
        total = 0.0
        for i, batch in enumerate(loader, 1):
            total += native.train_step(model, aligner, optimizer, batch, scaler)
            ema.step_ema(shadow, model)
            if i == 1 or i % config["print_rate"] == 0 or i == len(loader):
                print(f"epoch {epoch}/{epochs} batch {i}/{len(loader)} loss {total/i:.5f}", flush=True)
        cd = None
        if epoch in (1, epochs) or epoch % args.val_every == 0:
            cd = validate(model, val_loader, metric)
            if cd < best_cd:
                best_cd, best_epoch = cd, epoch
                save(best, dict(epoch=epoch, model=model.state_dict(), config=config, cd=cd))
        status = dict(epoch=epoch, budget=epochs, best_epoch=best_epoch, best_cd=best_cd,
                      val_cd=cd, val_frames=len(val) if cd is not None else 0,
                      batches=len(loader), loss=total/len(loader), seconds=round(time.monotonic()-start_time, 2),
                      peak_cuda_mib=round(torch.cuda.max_memory_allocated()/2**20), diagnostic=smoke,
                      state="completed" if epoch == epochs else "running")
        save(last, dict(epoch=epoch, config=config, model=model.state_dict(), status=status,
                        scaler=scaler.state_dict(), ema=shadow.state_dict(), ema_step=ema.step, rng=random_state(),
                        optimizer=optimizer.state_dict(), best_cd=best_cd, best_epoch=best_epoch))
        dump(folder / "history" / f"{epoch:04d}.json", status)
        dump(folder / "status.json", status)
        print(json.dumps(status), flush=True)
