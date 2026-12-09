"""Train PUCRN-Fluid with the historical E0 patch protocol and three CD losses."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from project import HERE, METRICS, COMPARE
from native_data import H5Dataset
from PUCRN_v2 import CRNet
from network import point_ops
from network.model_loss import ChamferLoss, nndistance
from network.point_ops import furthest_point_sample, gather_operation
from retrain_common import read_json, sha256, stable_seed, write_json
from retrain_worker import restore_rng, rng_state, save_torch, seed_all
from sample_train_val import output_lock, write_csv
from training_data import FluidDataset, aggregate_validation


def three_stage_cd(stages, target, radius, criterion):
    # E0 uses FPS targets at 2x and the complete 4x target at stages 2 and 3.
    indices = furthest_point_sample(target.contiguous(), stages[0].shape[1])
    coarse = gather_operation(target.transpose(1, 2).contiguous(), indices).transpose(1, 2)
    return sum(criterion(points, gt, radius) for points, gt in zip(stages, (coarse, target, target)))


@torch.inference_mode()
def validate(net, loader, device):
    net.eval()
    by_frame = defaultdict(list)
    for batch in loader:
        prediction = net(batch["input"].to(device).transpose(1, 2))
        forward, _, backward, _ = nndistance(prediction, batch["gt"].to(device))
        for frame, cd in zip(batch["frame_index"].tolist(), (forward.mean(1) + backward.mean(1)).tolist()):
            by_frame[frame].append(cd)
    return aggregate_validation(by_frame, loader.dataset.info)


def train(args):
    if args.backend == "reference":
        point_ops._cuda_ops = None
    manifest = read_json(args.patches / "manifest.json")
    for split in ("train", "val"):
        if sha256(args.patches / f"{split}.h5") != manifest[split]["sha256"]:
            raise ValueError(f"{split}.h5 differs from the frozen patch manifest")
    source_files = [Path(__file__), HERE / "PUCRN_v2.py", HERE / "native_data.py", HERE / "utils/pc_utils.py",
                    METRICS / "training_data.py", COMPARE / "native_training_adapter.py",
                    COMPARE / "native_io_cache.py", *sorted((HERE / "network").glob("*.py"))]
    config = dict(architecture="PUCRN-Fluid-v2", variant=args.variant, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
                  validation_interval=args.val_every, smoke=args.smoke, device=args.device,
                  pointnet_backend="reference" if point_ops._cuda_ops is None or args.device == "cpu" else "cuda",
                  dataset_diagnostic=manifest.get("config", {}).get("diagnostic", False),
                  patch_manifest_sha256=sha256(args.patches / "manifest.json"),
                  sources={p.relative_to(HERE.parents[1]).as_posix(): sha256(p) for p in source_files})
    dest = args.output
    config_file = dest / "config.json"
    if config_file.exists():
        if not args.resume or read_json(config_file) != config:
            raise ValueError("Existing run: resume with identical settings, or choose a fresh output")
    elif any(p.name != "train.lock" for p in dest.iterdir()):
        raise ValueError("Expected an empty output directory")
    write_json(config_file, config)

    seed_all(args.seed)
    historical = SimpleNamespace(kind="E0", dataset_class=H5Dataset,
                                 args=SimpleNamespace(jitter=False, jitter_sigma=.005, jitter_max=.01))
    data_adapter = SimpleNamespace(dataset_adapter=historical, config={"model_seed": args.seed})
    limit = args.batch_size * 2 if args.smoke else None
    training = FluidDataset(args.patches, manifest, "train", data_adapter, limit)
    validation = FluidDataset(args.patches, manifest, "val", data_adapter, limit)
    try:
        generator = torch.Generator()
        loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, generator=generator, drop_last=True)
        if not len(loader) or not len(validation):
            raise ValueError("Insufficient training or validation patches")
        valid_loader = DataLoader(validation, batch_size=args.batch_size)
        net = CRNet(args.variant).to(args.device)
        criterion = ChamferLoss()
        optimizer = torch.optim.Adam(net.parameters(), lr=.001, betas=(.9, .999))
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.7)
        step, history, best_epoch, best = 0, [], 0, float("inf")
        last_path = dest / "last.pth"
        if last_path.exists():
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            if last["config"] != config:
                raise ValueError("Checkpoint configuration differs")
            net.load_state_dict(last["model"])
            optimizer.load_state_dict(last["optimizer"])
            scheduler.load_state_dict(last["scheduler"])
            step, history = last["step"], last["history"]
            best_epoch, best = last["best_epoch"], last["best_cd"]
            restore_rng(last["rng"])
            best_path = dest / "best.pth"
            best_record = torch.load(best_path, map_location="cpu", weights_only=False) if best_path.exists() else {}
            if (best_record.get("epoch"), best_record.get("best_cd")) != (best_epoch, best):
                if last["epoch"] != best_epoch:
                    raise ValueError("The previously selected best checkpoint is unavailable")
                save_torch(dest / "best.pth", {k: last[k] for k in ("model", "config", "epoch", "best_cd")})
            write_csv(dest / "epochs.csv", history)
            del best_record, last
        for epoch in range(len(history) + 1, args.epochs + 1):
            net.train()
            training.epoch = epoch
            generator.manual_seed(stable_seed(args.seed, "native-shuffle", epoch))
            train_sum = 0.0
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                stages = net(batch["input"].to(args.device).transpose(1, 2))
                loss = three_stage_cd(stages, batch["gt"].to(args.device), batch["radius"].to(args.device), criterion)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
                optimizer.step()
                if step and step % 50000 == 0:
                    scheduler.step()
                step += 1
                train_sum += loss.item()
            score = None
            if epoch == 1 or epoch % args.val_every == 0 or epoch == args.epochs:
                score = validate(net, valid_loader, args.device)
                if not math.isfinite(score):
                    raise FloatingPointError("Nonfinite validation CD")
                if score < best:
                    best_epoch, best = epoch, score
            history.append(dict(epoch=epoch, step=step, train_cd_sum=train_sum / len(loader), val_patch_CD_sq=score))
            state = dict(model=net.state_dict(), config=config, epoch=epoch, best_cd=best)
            save_torch(last_path, dict(state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                       history=history, best_epoch=best_epoch, step=step, rng=rng_state()))
            if epoch == best_epoch:
                save_torch(dest / "best.pth", state)
            write_csv(dest / "epochs.csv", history)
            print(history[-1], flush=True)
    finally:
        training.close()
        validation.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=Path, default=Path("/home/zk/fluid_resampling/processed/training_patches_256_1024_v1"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", choices=("consensus",), default="consensus")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--backend", choices=("auto", "reference"), default="reference")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="One epoch of two training batches and a small validation set")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 1
    if min(args.epochs, args.batch_size, args.val_every) < 1:
        parser.error("epochs, batch size, and validation interval must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with output_lock(args.output / "train.lock"):
        train(args)
