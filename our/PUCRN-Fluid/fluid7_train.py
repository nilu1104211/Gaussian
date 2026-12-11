"""Fine-tune the frozen v1 start with L0/CD, L1/plain, L2/group or L3/BDCC."""
import argparse
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from project import HERE, ROOT, METRICS, COMPARE
from train_fluid import (CRNet, ChamferLoss, FluidDataset, H5Dataset, output_lock, point_ops,
                         read_json, restore_rng, rng_state, save_torch, seed_all, sha256,
                         stable_seed, three_stage_cd, validate, write_csv, write_json)
from fluid7_curvature import curvature_loss, prepare_geometry


START = COMPARE / "phys-liquid-training-runs/pucrn-fluid-v1/consensus/best.pth"
START_HASH = "e266ab0714be2805f0fe1e7455cb3932bd9a5e440ccbf1bedbb4d8640bda6d4c"
OUTPUT = COMPARE / "phys-liquid-runs/fluid7"
ARMS = ("L0", "L1", "L2", "L3")


class IndexedPatches(FluidDataset):
    def __getitem__(self, index):
        result = super().__getitem__(index)
        result["patch_index"] = index
        return result


def fixed_record(path, values):
    if path.exists() and read_json(path) != values:
        raise ValueError(f"Configuration changed. Choose a new output directory: {path}")
    write_json(path, values)


def terms(args, net, batch, geom, criterion):
    target = batch["gt"].to(args.device)
    stages = net(batch["input"].to(args.device).transpose(1, 2))
    cd = three_stage_cd(stages, target, batch["radius"].to(args.device), criterion)
    if args.arm == "L0":
        return cd, cd.new_zeros(()), torch.zeros(3, device=args.device, dtype=torch.long)
    idx = batch["patch_index"]
    loss, counts = curvature_loss(args.arm, stages[-1], target,
                                  geom["indices"][idx].to(args.device),
                                  geom["radius"][idx].to(args.device),
                                  geom["inv_metric_radius"][idx].to(args.device),
                                  geom["quantiles"])
    return cd, loss, counts


def calibrate(args, net, loader, geom, criterion):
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
    patches = args.processed / "training_patches_256_1024_v1"
    manifest = read_json(patches / "manifest.json")
    manifest_hash = sha256(patches / "manifest.json")
    if sha256(START) != START_HASH:
        raise ValueError(f"Expected the archived v1 epoch-100 weights at {START}")
    start = torch.load(START, map_location="cpu", weights_only=False)
    if start["epoch"] != 100 or start["config"]["variant"] != "consensus":
        raise ValueError("Invalid initial checkpoint")
    if not args.smoke and (manifest["config"].get("diagnostic")
                           or manifest_hash != start["config"]["patch_manifest_sha256"]):
        raise ValueError("Formal training requires the original v1 patch manifest")
    for split in ("train", "val"):
        if sha256(patches / f"{split}.h5") != manifest[split]["sha256"]:
            raise ValueError(f"{split} H5 differs from its manifest")
    sources = [Path(__file__), HERE/"fluid7_curvature.py", HERE/"train_fluid.py",
               HERE/"native_data.py", HERE/"utils/pc_utils.py", METRICS/"training_data.py",
               METRICS/"geometry_metrics.py", METRICS/"evaluate_main_metrics.py",
               COMPARE/"native_training_adapter.py", *sorted((HERE/"network").glob("*.py"))]
    config = dict(variant="consensus", epochs=1 if args.smoke else 20, arm=args.arm, seed=args.seed,
                  initial_sha256=START_HASH, lr=args.lr, batch_size=args.batch_size, anchors=32,
                  diagnostic=args.smoke, patch_manifest_sha256=manifest_hash, device=args.device,
                  backend="reference", sources={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources})
    dest = args.output / args.arm
    fixed_record(dest/"config.json", config)
    geom = None
    if args.arm != "L0":
        cache = args.output / "geometry"
        cache.mkdir(exist_ok=True)
        with output_lock(cache/"prepare.lock"):
            fixed_record(cache/"config.json", dict(manifest=manifest_hash, seed=args.seed, anchors=32,
                         sources={k:v for k,v in config["sources"].items() if
                                  k.endswith(("fluid7_curvature.py","evaluate_main_metrics.py","geometry_metrics.py"))},
                         frame_manifest=sha256(args.processed/"train_full_boundary_2048_8192_v1/sample_manifest.csv")))
            file = cache/"train_3h.npz"
            if not file.exists():
                prepare_geometry(args.processed, patches, manifest, file, 32, args.seed)
            with np.load(file, allow_pickle=False) as z:
                geom = {k:torch.from_numpy(z[k]) for k in ("indices","radius","inv_metric_radius")}
                geom["quantiles"] = z["quantiles"].tolist()

    seed_all(args.seed)
    point_ops._cuda_ops = None
    adapter = SimpleNamespace(dataset_adapter=SimpleNamespace(kind="E0", dataset_class=H5Dataset,
                              args=SimpleNamespace(jitter=False,jitter_sigma=.005,jitter_max=.01)),
                              config={"model_seed":args.seed})
    limit = 2 * args.batch_size if args.smoke else None
    training = IndexedPatches(patches, manifest, "train", adapter, limit)
    validation = FluidDataset(patches, manifest, "val", adapter, limit)
    try:
        generator = torch.Generator()
        loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                            generator=generator, drop_last=True)
        if not len(loader):
            raise ValueError("Batch size exceeds the available training set")
        val_loader = DataLoader(validation, batch_size=args.batch_size)
        net = CRNet("consensus").to(args.device)
        criterion = ChamferLoss()
        optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
        last_path = dest/"last.pth"
        if last_path.exists():
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            if last["config"] != config:
                raise ValueError("Resume checkpoint does not match config")
            net.load_state_dict(last["model"])
            optimizer.load_state_dict(last["optimizer"])
            restore_rng(last["rng"])
            history, weight = last["history"], last["lambda_curve"]
            del last
        else:
            net.load_state_dict(start["model"])
            weight = 0.
            if geom is not None:
                generator.manual_seed(stable_seed(args.seed, "fluid7-calibration"))
                weight = calibrate(args, net, loader, geom, criterion)
                net.load_state_dict(start["model"])  # also restore calibration-time BN buffers
            history = []
            seed_all(args.seed)
        print(f"{args.arm}: start epoch 100, budget {config['epochs']}, lambda={weight:.6g}", flush=True)
        for epoch in range(len(history) + 1, config["epochs"] + 1):
            net.train()
            training.epoch = 100 + epoch
            generator.manual_seed(stable_seed(args.seed, "native-shuffle", training.epoch))
            sums = torch.zeros(2, device=args.device, dtype=torch.float64)
            counts = torch.zeros(3, device=args.device, dtype=torch.long)
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                cd, curve, batch_counts = terms(args, net, batch, geom, criterion)
                loss = cd + weight * curve
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite fluid7 loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
                optimizer.step()
                sums += torch.stack((cd.detach(),curve.detach()))
                counts += batch_counts
            gt_ok, pred_ok, candidates = counts.tolist()
            if geom is not None and not pred_ok:
                raise ValueError("No usable prediction curvature fits in this epoch")
            score = validate(net, val_loader, args.device)
            if not np.isfinite(score):
                raise FloatingPointError("Nonfinite patch validation CD")
            cd_mean, curve_mean = (sums / len(loader)).tolist()
            history.append(dict(epoch=epoch, source_epoch=100+epoch, train_cd=cd_mean,
                                train_curve=curve_mean, lambda_curve=weight, val_patch_CD_sq=score,
                                candidate_anchors=candidates, valid_gt=gt_ok, valid_prediction=pred_ok))
            state = dict(model=net.state_dict(), epoch=epoch, config=config)
            save_torch(dest/f"epoch_{epoch:02d}.pth", state)
            save_torch(last_path, dict(state, optimizer=optimizer.state_dict(), rng=rng_state(),
                                       history=history, lambda_curve=weight))
            write_csv(dest/"epochs.csv", history)
            print(history[-1], flush=True)
        write_csv(dest/"epochs.csv", history)
    finally:
        training.close()
        validation.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True, choices=ARMS)
    p.add_argument("--processed", type=Path, default=Path("/home/zk/fluid_resampling/processed"))
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=.0001)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--smoke", action="store_true", help="Separate diagnostic output, one epoch, at most two batches")
    args = p.parse_args()
    if args.batch_size < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        p.error("Positive batch size and learning rate required")
    if args.smoke:
        args.output = args.output/"smoke"
    folder = args.output/args.arm
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with output_lock(folder/"train.lock"):
        run(args)
