"""Scratch B/C/D under the G2 schedule. --epochs limits this invocation, preserving resume compatibility."""
import argparse
import os
import time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from project import HERE, ROOT, METRICS, COMPARE
from train_fluid import (ChamferLoss, FluidDataset, H5Dataset, output_lock, point_ops,
                         read_json, restore_rng, rng_state, save_torch, seed_all, sha256,
                         stable_seed, validate, write_csv, write_json)
from fluid7_train import IndexedPatches, fixed_record
from fluid8_train import ANCHORS, EPOCHS, PROCESSED, geometry, model_hash

from fluid8_l3_train import SMOKE_EPOCHS, calibration_weight
from fluid10_direction import DESCRIPTION, build_net
from fluid10_geometry import pair_geometry, PairPatches
from fluid10_objective import (PAIR_FRACTION, CALIBRATION_BATCHES, SCAN_LIMIT, calibrate_pair,
                               grad_ratio, pair_weight, terms)

OUTPUT = COMPARE / "phys-liquid-runs/fluid10-bcd"


def run(args):
    if args.arm != "L3":
        raise ValueError("The scratch control requires original L3")
    args.pair = DESCRIPTION[args.direction]["pair_supervision"]
    # Default to G2's kernel settings. The optional stricter mode can be slower.
    mode = os.environ.get("FLUID10_DETERMINISTIC", "0")
    if mode not in ("0", "1"):
        raise ValueError("Expected FLUID10_DETERMINISTIC=0 or 1")
    if mode == "1":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    stop = SMOKE_EPOCHS if args.smoke else args.epochs
    dest = args.output / "train"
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
    sources = [Path(__file__).resolve(), HERE/"fluid10_direction.py", HERE/"fluid10_geometry.py",
               HERE/"fluid10_objective.py", HERE/"fluid9_direction.py", HERE/"fluid8_l3_train.py", HERE/"fluid8_train.py", HERE/"fluid7_curvature.py", HERE/"fluid7_train.py",
               COMPARE/"retrain_worker.py", COMPARE/"retrain_common.py", METRICS/"sample_train_val.py",
               HERE/"train_fluid.py", HERE/"native_data.py", HERE/"utils/pc_utils.py", METRICS/"training_data.py",
               METRICS/"geometry_metrics.py", METRICS/"evaluate_main_metrics.py", COMPARE/"native_io_cache.py",
               COMPARE/"native_training_adapter.py", *sorted((HERE/"network").glob("*.py"))]
    config = dict(variant="consensus", initialization="random", epochs=SMOKE_EPOCHS if args.smoke else EPOCHS,
                  pair_fraction=PAIR_FRACTION if args.pair else 0., pair_calibration_batches=CALIBRATION_BATCHES,
                  pair_scan_limit=SCAN_LIMIT, arm="L3", direction=args.direction, **DESCRIPTION[args.direction],
                  fit_center="GT_anchor", smooth_l1_beta=1.0, seed=args.seed, lr=.001,
                  lr_decay=.7, lr_interval=50000, batch_size=args.batch_size, anchors=ANCHORS, val_every=5,
                  diagnostic=args.smoke, patch_manifest_sha256=sha256(patches/"manifest.json"),
                  device=args.device, backend="reference", deterministic=torch.are_deterministic_algorithms_enabled(),
                  sources={f.relative_to(ROOT).as_posix(): sha256(f) for f in sources})

    # Guard against accidentally reusing a different run or losing a resume checkpoint.
    last_path = dest / "last.pth"
    if not (dest/"config.json").exists() and any(p.name != "train.lock" for p in dest.iterdir()):
        raise ValueError(f"Expected a fresh arm directory or an existing direction scratch run: {dest}")
    if not last_path.exists() and ((dest/"epochs.csv").exists() or (dest/"best_patch_cd.pth").exists()):
        raise ValueError(f"Missing last.pth in existing run: {dest}")
    if not last_path.exists() and any(dest.glob("epoch_*.pth")):
        raise ValueError(f"Cannot resume orphaned weights without {last_path}")
    geom = geometry(args, patches, manifest, config)
    labels = pair_geometry(args, patches, manifest, config) if args.pair else None
    point_ops._cuda_ops = None
    seed_all(args.seed)
    adapter = SimpleNamespace(dataset_adapter=SimpleNamespace(kind="E0", dataset_class=H5Dataset,
                              args=SimpleNamespace(jitter=False, jitter_sigma=.005, jitter_max=.01)),
                              config={"model_seed": args.seed})
    limit = 2 * args.batch_size if args.smoke else None
    training = (PairPatches(patches, manifest, "train", adapter, limit, labels=labels) if args.pair
                else IndexedPatches(patches, manifest, "train", adapter, limit))
    validation = FluidDataset(patches, manifest, "val", adapter, limit)
    try:
        generator = torch.Generator()
        loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, generator=generator, drop_last=True)
        if not len(loader) or not len(validation):
            raise ValueError("Insufficient training or validation patches for this batch size")
        val_loader = DataLoader(validation, batch_size=args.batch_size)
        net = build_net(args.direction).to(args.device)
        config["initial_model_sha256"] = model_hash(net)
        fixed_record(dest/"config.json", config)
        print(f"{args.direction} | random initialization | scheduled epochs={config['epochs']} | "
              f"requested checkpoint horizon={stop}", flush=True)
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
            ratios = last["pair_ratios"]
            if last["lambda_pair"] != pair_weight(ratios):
                raise ValueError("Inconsistent pair calibration in checkpoint")
            if step != len(history) * len(loader):
                raise ValueError("Resume step count differs from completed epochs")
            if last["epoch"] == best_epoch:
                save_torch(dest/"best_patch_cd.pth", {k: last[k] for k in ("model", "epoch", "config", "best_cd")})
            write_csv(dest/"epochs.csv", history)
            del last
            print(f"{args.direction}: restored epoch {len(history)}/{config['epochs']} from {last_path}", flush=True)
        else:
            # Calibration must not alter the random start, BN buffers or training RNG.
            print(f"{args.direction}: calibrating from random initialization, batch={args.batch_size}", flush=True)
            weight = calibration_weight(args, net, loader, geom, criterion)
            ratios = []
            if args.pair:
                calibration = calibrate_pair(args, net, loader, geom, criterion, weight)
                ratios = calibration["gradient_ratios"]
                write_json(dest/"pair_calibration.json", calibration)
                print("Initial pair calibration:", calibration, flush=True)
                if len(ratios) < CALIBRATION_BATCHES:
                    print("Will complete gradient calibration on the first nonzero training batches.", flush=True)
            if model_hash(net) != config["initial_model_sha256"]:
                raise RuntimeError("Calibration changed the initial network")
            history, step, best_epoch, best_cd = [], 0, 0, float("inf")
        print(f"{args.direction}: L3 loss, from scratch, start_hash={config['initial_model_sha256']}, "
              f"deterministic={config['deterministic']}, "
              f"center=GT, beta=1.0, lambda={weight:.7g}, batches={len(loader)}", flush=True)
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("Invalid L3 curvature coefficient")
        pair_lambda = pair_weight(ratios)
        if len(history) < stop:
            write_json(dest/"status.json", dict(state="running", epoch=len(history), requested=stop,
                                                 diagnostic=args.smoke))
        for epoch in range(len(history) + 1, stop + 1):
            t0 = time.monotonic()
            net.train()
            training.epoch = epoch
            generator.manual_seed(stable_seed(args.seed, "native-shuffle", epoch))
            totals = torch.zeros(5, device=args.device, dtype=torch.long)
            sums = torch.zeros(5, device=args.device, dtype=torch.float64)
            counts = torch.zeros(3, device=args.device, dtype=torch.long)
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                cd, curve, pair, batch_counts, stats, spacing_sum = terms(args, net, batch, geom, criterion)
                base = cd + weight * curve
                if args.pair and len(ratios) < CALIBRATION_BATCHES and stats[-1].item():
                    ratio = grad_ratio(net, base, pair)
                    if ratio:
                        ratios.append(ratio)
                        pair_lambda = pair_weight(ratios)
                        print(f"pair calibration step={step} n={len(ratios)} lambda={pair_lambda:.8g}", flush=True)
                loss = base + pair_lambda * pair if args.pair else base
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {args.direction} loss at step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
                optimizer.step()
                # Keep exact step ordering of the original v1 train_fluid.py.
                if step and step % config["lr_interval"] == 0:
                    scheduler.step()
                step += 1
                totals += stats
                sums += torch.stack((cd.detach(), curve.detach(), pair.detach(),
                                     pair.detach() * pair_lambda, spacing_sum))
                del cd, curve, pair, base, loss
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
            risk, patches_hit, eligible, outside, nonzero = totals.tolist()
            cd_mean, curve_mean, pair_mean, weighted_mean, _ = (sums / len(loader)).tolist()
            if args.pair and not nonzero:
                print(f"WARNING {args.direction} epoch {epoch}: no positive pair penalties", flush=True)
            history.append(dict(epoch=epoch, step=step, lr=optimizer.param_groups[0]["lr"],
                                risk_parents=risk, risk_patches=patches_hit, eligible_parents=eligible,
                                outside_parents=outside, pair_batches=nonzero, train_pair=pair_mean,
                                train_weighted_pair=weighted_mean, lambda_pair=pair_lambda, calibration_n=len(ratios),
                                mean_risk_spacing=sums[-1].item()/risk if risk else None,
                                train_cd=cd_mean, train_curve=curve_mean, lambda_curve=weight,
                                val_patch_CD_sq=score, candidate_anchors=candidates,
                                valid_gt=gt_ok, valid_prediction=pred_ok))
            state = dict(model=net.state_dict(), epoch=epoch, config=config, best_cd=best_cd)
            save_torch(dest/f"epoch_{epoch:02d}.pth", state)
            save_torch(last_path, dict(state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                       rng=rng_state(), step=step, history=history, lambda_curve=weight,
                                       best_epoch=best_epoch, pair_ratios=ratios, lambda_pair=pair_lambda))
            if epoch == best_epoch:
                save_torch(dest/"best_patch_cd.pth", state)
            write_csv(dest/"epochs.csv", history)
            write_json(dest/"status.json", dict(state="running", epoch=epoch, step=step, requested=stop,
                                                 diagnostic=args.smoke))
            print(f"{args.direction} {epoch}/{stop} ({time.monotonic()-t0:.1f}s)", history[-1], flush=True)
        used_batches = sum(row["pair_batches"] for row in history)
        if args.pair and (not used_batches or not pair_lambda):
            print("WARNING: no effective pair supervision in this run. Do not claim a pair-loss effect.", flush=True)
        write_json(dest/"status.json", dict(state="completed", epoch=len(history), step=step,
                   pair_batches=used_batches, lambda_pair=pair_lambda, pair_calibration_n=len(ratios),
                   pair_effective=bool(used_batches and pair_lambda) if args.pair else None,
                   best_patch_epoch=best_epoch, lambda_curve=weight, initial_model_sha256=config["initial_model_sha256"],
                   diagnostic=args.smoke))
    finally:
        training.close()
        validation.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--direction", "--group", required=True, choices=tuple(DESCRIPTION))
    p.add_argument("--epochs", type=int, default=EPOCHS, choices=range(10, EPOCHS+1, 10))
    p.add_argument("--processed", type=Path, default=PROCESSED)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--smoke", action="store_true", help="Two short epochs under a separate smoke directory")
    args = p.parse_args()
    args.arm, args.seed, args.batch_size = "L3", 42, 2 if args.smoke else 64
    if args.smoke:
        args.output = args.output / "smoke"
    args.output = args.output.resolve() / args.direction
    folder = args.output / "train"
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with output_lock(folder / "train.lock"):
        run(args)
