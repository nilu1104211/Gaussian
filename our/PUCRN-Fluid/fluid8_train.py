"""Train L4 and L5 separately from the same random v1 initialization, epochs 1..100."""
import argparse
import hashlib
import time
from copy import deepcopy
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from project import HERE, ROOT, METRICS, COMPARE
from train_fluid import (CRNet, ChamferLoss, FluidDataset, H5Dataset, output_lock, point_ops,
                         read_json, restore_rng, rng_state, save_torch, seed_all, sha256,
                         stable_seed, three_stage_cd, validate, write_csv)
from fluid7_curvature import prepare_geometry
from fluid7_train import IndexedPatches, fixed_record
from fluid8_curvature import BETA, curvature_loss


ARMS = tuple(BETA)
EPOCHS = 100
OUTPUT = COMPARE / "phys-liquid-runs/fluid8"
PROCESSED = Path("/home/zk/fluid_resampling/processed")
ANCHORS = 32


def model_hash(net):
    digest = hashlib.sha256()
    for name, tensor in net.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def geometry(args, patches, manifest, config):
    # New cache shared only by the two arms. All anchors and quantiles come from train.
    cache = args.output / "geometry"
    cache.mkdir(exist_ok=True)
    records = dict(manifest=config["patch_manifest_sha256"], seed=args.seed, anchors=ANCHORS,
                   sources={k: v for k, v in config["sources"].items() if k.endswith(
                       ("fluid7_curvature.py", "evaluate_main_metrics.py", "geometry_metrics.py"))},
                   frame_manifest=sha256(args.processed/"train_full_boundary_2048_8192_v1/sample_manifest.csv"))
    file = cache / "train_3h.npz"
    with output_lock(cache/"prepare.lock"):
        fixed_record(cache/"config.json", records)
        if not file.exists():
            prepare_geometry(args.processed, patches, manifest, file, ANCHORS, args.seed)
        with np.load(file, allow_pickle=False) as data:
            geom = {key: torch.from_numpy(data[key]) for key in ("indices", "radius", "inv_metric_radius")}
            geom["quantiles"] = data["quantiles"].tolist()
        if (geom["indices"].shape != (manifest["train"]["patch_count"], ANCHORS)
                or not np.isfinite(geom["quantiles"]).all()):
            raise ValueError("Invalid training geometry")
        config["geometry_sha256"] = sha256(file)
    return geom


def terms(args, net, batch, geom, criterion):
    target = batch["gt"].to(args.device)
    stages = net(batch["input"].to(args.device).transpose(1, 2))
    cd = three_stage_cd(stages, target, batch["radius"].to(args.device), criterion)
    idx = batch["patch_index"]
    loss, counts = curvature_loss(args.arm, stages[-1], target,
                                  geom["indices"][idx].to(args.device),
                                  geom["radius"][idx].to(args.device),
                                  geom["inv_metric_radius"][idx].to(args.device),
                                  geom["quantiles"])
    return cd, loss, counts


def calibrate(args, net, loader, geom, criterion):
    # Only refinement gradients enter the ratio. Avoid retaining the other
    # stages' graphs while differentiating CD and curvature separately.
    trainable = [(p, p.requires_grad) for p in net.parameters()]
    try:
        net.requires_grad_(False)
        net.refinement_stage.requires_grad_(True)
        return _gradient_ratio(args, net, loader, geom, criterion)
    finally:
        for param, enabled in trainable:
            param.requires_grad_(enabled)


def _gradient_ratio(args, net, loader, geom, criterion):
    params = tuple(net.refinement_stage.parameters())
    ratios = []
    for batch in islice(loader, 16):
        cd, curve, counts = terms(args, net, batch, geom, criterion)
        if not counts[1].item():
            continue
        norms = []
        for term in (cd, curve):
            grads = torch.autograd.grad(term, params, retain_graph=(term is cd))
            norms.append(torch.stack([g.detach().norm() for g in grads]).norm().item())
        if min(norms) <= 0 or not np.isfinite(norms).all():
            raise FloatingPointError(f"Invalid calibration gradient norms: {norms}")
        ratios.append(norms[0] / norms[1])
    if not ratios:
        raise ValueError("No valid curvature fits during gradient calibration")
    return float(.10 * np.median(ratios))


def run(args):
    dest = args.output / args.arm
    patches = args.processed / "training_patches_256_1024_v1"
    manifest = read_json(patches/"manifest.json")
    if not args.smoke and (manifest["config"].get("diagnostic")
                           or len(manifest["train"]["frames"]) != 6247 or len(manifest["val"]["frames"]) != 810):
        raise ValueError("Expected the full v1 train/validation patches. Use --smoke for a small sample.")
    splits = [{r["sequence_id"] for r in manifest[s]["frames"]} for s in ("train", "val")]
    if splits[0] & splits[1]:
        raise ValueError("Training and validation sequences must be disjoint")
    for split in ("train", "val"):
        if sha256(patches / f"{split}.h5") != manifest[split]["sha256"]:
            raise ValueError(f"{split} H5 differs from its manifest")
    sources = [Path(__file__), HERE/"fluid8_curvature.py", HERE/"fluid7_curvature.py", HERE/"fluid7_train.py",
               HERE/"train_fluid.py", HERE/"native_data.py", HERE/"utils/pc_utils.py", METRICS/"training_data.py",
               METRICS/"geometry_metrics.py", METRICS/"evaluate_main_metrics.py", COMPARE/"native_io_cache.py",
               COMPARE/"native_training_adapter.py", *sorted((HERE/"network").glob("*.py"))]
    config = dict(variant="consensus", initialization="random", epochs=1 if args.smoke else EPOCHS,
                  arm=args.arm, smooth_l1_beta=BETA[args.arm], seed=args.seed, lr=.001,
                  lr_decay=.7, lr_interval=50000, batch_size=args.batch_size, anchors=ANCHORS, val_every=5,
                  diagnostic=args.smoke, patch_manifest_sha256=sha256(patches/"manifest.json"),
                  device=args.device, backend="reference",
                  sources={f.relative_to(ROOT).as_posix(): sha256(f) for f in sources})

    # Guard against accidentally reusing a different run or losing a resume checkpoint.
    last_path = dest / "last.pth"
    if not (dest/"config.json").exists() and any(p.name != "train.lock" for p in dest.iterdir()):
        raise ValueError(f"Expected a fresh arm directory or an existing fluid8 run: {dest}")
    if not last_path.exists() and ((dest/"epochs.csv").exists() or (dest/"best_patch_cd.pth").exists()):
        raise ValueError(f"Missing last.pth in existing run: {dest}")
    geom = geometry(args, patches, manifest, config)
    point_ops._cuda_ops = None
    seed_all(args.seed)
    adapter = SimpleNamespace(dataset_adapter=SimpleNamespace(kind="E0", dataset_class=H5Dataset,
                              args=SimpleNamespace(jitter=False, jitter_sigma=.005, jitter_max=.01)),
                              config={"model_seed": args.seed})
    limit = 2 * args.batch_size if args.smoke else None
    training = IndexedPatches(patches, manifest, "train", adapter, limit)
    validation = FluidDataset(patches, manifest, "val", adapter, limit)
    try:
        generator = torch.Generator()
        loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, generator=generator, drop_last=True)
        if not len(loader) or not len(validation):
            raise ValueError("Insufficient training or validation patches for this batch size")
        val_loader = DataLoader(validation, batch_size=args.batch_size)
        net = CRNet("consensus").to(args.device)
        config["initial_model_sha256"] = model_hash(net)
        fixed_record(dest/"config.json", config)
        criterion = ChamferLoss()
        optimizer = torch.optim.Adam(net.parameters(), lr=config["lr"], betas=(.9, .999))
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=config["lr_decay"])
        if last_path.exists():
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            if last["config"] != config or last["epoch"] != len(last["history"]):
                raise ValueError("Resume checkpoint does not match this run")
            net.load_state_dict(last["model"])
            optimizer.load_state_dict(last["optimizer"])
            scheduler.load_state_dict(last["scheduler"])
            restore_rng(last["rng"])
            history, weight, step = last["history"], last["lambda_curve"], last["step"]
            best_epoch, best_cd = last["best_epoch"], last["best_cd"]
            if step != len(history) * len(loader):
                raise ValueError("Resume step count differs from completed epochs")
            if last["epoch"] == best_epoch:
                save_torch(dest/"best_patch_cd.pth", {k: last[k] for k in ("model", "epoch", "config", "best_cd")})
            write_csv(dest/"epochs.csv", history)
            del last
            print(f"{args.arm}: restored epoch {len(history)}/{config['epochs']} from {last_path}", flush=True)
        else:
            # Calibration must not alter the random start, BN buffers or training RNG.
            print(f"{args.arm}: calibrating from random v1 initialization, batch={args.batch_size}", flush=True)
            initial = deepcopy(net.state_dict())
            rng = rng_state()
            generator.manual_seed(stable_seed(args.seed, "fluid8-calibration"))
            weight = calibrate(args, net, loader, geom, criterion)
            net.load_state_dict(initial)
            restore_rng(rng)
            del initial, rng
            if model_hash(net) != config["initial_model_sha256"]:
                raise RuntimeError("Calibration changed the initial network")
            history, step, best_epoch, best_cd = [], 0, 0, float("inf")
        print(f"{args.arm}: v1 scratch, start_hash={config['initial_model_sha256']}, "
              f"beta={BETA[args.arm]}, lambda={weight:.7g}, batches={len(loader)}", flush=True)
        for epoch in range(len(history) + 1, config["epochs"] + 1):
            t0 = time.monotonic()
            net.train()
            training.epoch = epoch
            generator.manual_seed(stable_seed(args.seed, "native-shuffle", epoch))
            sums = torch.zeros(2, device=args.device, dtype=torch.float64)
            counts = torch.zeros(3, device=args.device, dtype=torch.long)
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                cd, curve, batch_counts = terms(args, net, batch, geom, criterion)
                loss = cd + weight * curve
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {args.arm} loss at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
                optimizer.step()
                # Keep exact step ordering of the original v1 train_fluid.py.
                if step and step % config["lr_interval"] == 0:
                    scheduler.step()
                step += 1
                sums += torch.stack((cd.detach(), curve.detach()))
                counts += batch_counts
            gt_ok, pred_ok, candidates = counts.tolist()
            if not pred_ok:
                raise ValueError("No usable prediction curvature fits in this epoch")
            score = None
            if epoch == 1 or epoch % config["val_every"] == 0 or epoch == config["epochs"]:
                score = validate(net, val_loader, args.device)
                if not np.isfinite(score):
                    raise FloatingPointError("Nonfinite patch validation CD")
                if score < best_cd:
                    best_epoch, best_cd = epoch, score
            cd_mean, curve_mean = (sums / len(loader)).tolist()
            history.append(dict(epoch=epoch, step=step, lr=optimizer.param_groups[0]["lr"],
                                train_cd=cd_mean, train_curve=curve_mean, lambda_curve=weight,
                                val_patch_CD_sq=score, candidate_anchors=candidates,
                                valid_gt=gt_ok, valid_prediction=pred_ok))
            state = dict(model=net.state_dict(), epoch=epoch, config=config, best_cd=best_cd)
            save_torch(dest/f"epoch_{epoch:02d}.pth", state)
            save_torch(last_path, dict(state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                       rng=rng_state(), step=step, history=history, lambda_curve=weight,
                                       best_epoch=best_epoch))
            if epoch == best_epoch:
                save_torch(dest/"best_patch_cd.pth", state)
            write_csv(dest/"epochs.csv", history)
            print(f"{args.arm} {epoch}/{config['epochs']} ({time.monotonic()-t0:.1f}s)", history[-1], flush=True)
    finally:
        training.close()
        validation.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--processed", type=Path, default=PROCESSED)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--smoke", action="store_true", help="Isolated one epoch, at most two batches")
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("Batch size must be positive")
    if args.smoke:
        args.output = args.output/"smoke"
    folder = args.output/args.arm
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with output_lock(folder/"train.lock"):
        run(args)
