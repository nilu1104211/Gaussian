"""Train the 50-epoch structural ablations with v1's data, optimizer and three CD losses."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from project import ROOT, HERE, COMPARE, METRICS
from PUCRN_same_sheet import CRNet as SameSheet
from PUCRN_surface_refine import CRNet as SurfaceRefine
from PUCRN_sheet_refine import CRNet as Combined
from native_data import H5Dataset
from network import point_ops
from network.model_loss import ChamferLoss
from train_fluid import three_stage_cd, validate
from retrain_common import read_json, sha256, stable_seed, write_json
from retrain_worker import restore_rng, rng_state, save_torch, seed_all
from sample_train_val import output_lock, write_csv
from training_data import FluidDataset

MODELS = {"same_sheet": SameSheet, "surface_refine": SurfaceRefine, "sheet_refine": Combined}


def train(args):
    point_ops._cuda_ops = None
    manifest = read_json(args.patches / "manifest.json")
    for split in ("train", "val"):
        if sha256(args.patches / f"{split}.h5") != manifest[split]["sha256"]:
            raise ValueError(f"Patch data changed: {split}")
    files = [Path(__file__), HERE/"fluid6_model.py", HERE/"train_fluid.py", HERE/"native_data.py",
             HERE/"utils/pc_utils.py", METRICS/"training_data.py", COMPARE/"native_training_adapter.py",
             COMPARE/"native_io_cache.py", COMPARE/"retrain_worker.py", COMPARE/"retrain_common.py",
             *sorted((HERE/"network").glob("*.py")), HERE/f"PUCRN_{args.variant}.py"]
    if args.variant == "sheet_refine":
        files.extend((HERE/"PUCRN_same_sheet.py", HERE/"PUCRN_surface_refine.py"))
    cfg = dict(architecture="PUCRN-Fluid6", variant=args.variant, epochs=args.epochs, seed=args.seed,
               device=args.device, batch_size=args.batch_size, validation_interval=5, smoke=args.smoke,
               dataset_diagnostic=manifest["config"].get("diagnostic", False), pointnet_backend="reference",
               patch_manifest_sha256=sha256(args.patches/"manifest.json"),
               sources={p.relative_to(ROOT).as_posix(): sha256(p) for p in files})
    folder = args.output
    config_path = folder/"config.json"
    if config_path.exists():
        if not args.resume or read_json(config_path) != cfg:
            raise ValueError(f"Existing experiment differs or --resume is missing: {folder}")
    elif any(p.name != "train.lock" for p in folder.iterdir()):
        raise ValueError(f"Unrecognized output directory: {folder}")
    write_json(config_path, cfg)
    seed_all(args.seed)
    adapter = SimpleNamespace(config={"model_seed": args.seed}, dataset_adapter=SimpleNamespace(
        kind="E0", dataset_class=H5Dataset, args=SimpleNamespace(jitter=False, jitter_sigma=.005, jitter_max=.01)))
    limit = args.batch_size*2 if args.smoke else None
    training = FluidDataset(args.patches, manifest, "train", adapter, limit)
    validation = FluidDataset(args.patches, manifest, "val", adapter, limit)
    try:
        generator = torch.Generator()
        loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, generator=generator, drop_last=True)
        valid_loader = DataLoader(validation, batch_size=args.batch_size)
        if not len(loader) or not len(valid_loader):
            raise ValueError("Insufficient training or validation patches")
        net = MODELS[args.variant]().to(args.device)
        criterion = ChamferLoss()
        optimizer = torch.optim.Adam(net.parameters(), lr=.001, betas=(.9, .999))
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.7)
        history, step, best, best_epoch = [], 0, math.inf, 0
        last = folder/"last.pth"
        if last.exists():
            state = torch.load(last, map_location="cpu", weights_only=False)
            if state["config"] != cfg:
                raise ValueError("Resume checkpoint/config mismatch")
            net.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            restore_rng(state["rng"])
            history, step, best, best_epoch = (state[k] for k in ("history", "step", "best_cd", "best_epoch"))
            best_path = folder/"best.pth"
            saved_best = torch.load(best_path, map_location="cpu", weights_only=False) if best_path.exists() else {}
            if (saved_best.get("epoch"), saved_best.get("best_cd"), saved_best.get("config")) != (best_epoch, best, cfg):
                if state["epoch"] != best_epoch:
                    raise ValueError("Earlier selected best checkpoint is unavailable")
                save_torch(best_path, {k: state[k] for k in ("model", "config", "epoch", "best_cd")})
            del saved_best
            write_csv(folder/"epochs.csv", history)
            del state
        for epoch in range(len(history)+1, args.epochs+1):
            training.epoch = epoch
            generator.manual_seed(stable_seed(args.seed, "native-shuffle", epoch))
            net.train()
            loss_sum = 0.
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                stages = net(batch["input"].to(args.device).transpose(1, 2))
                loss = three_stage_cd(stages, batch["gt"].to(args.device), batch["radius"].to(args.device), criterion)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite three-stage CD")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), math.inf, error_if_nonfinite=True)
                optimizer.step()
                if step and step % 50000 == 0:
                    scheduler.step()
                step += 1
                loss_sum += loss.item()
            score = None
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                score = validate(net, valid_loader, args.device)
                if not math.isfinite(score):
                    raise FloatingPointError("Nonfinite validation CD")
                if score < best:
                    best, best_epoch = score, epoch
            history.append(dict(epoch=epoch, step=step, train_cd_sum=loss_sum/len(loader), val_patch_CD_sq=score))
            state = dict(model=net.state_dict(), config=cfg, epoch=epoch, best_cd=best)
            save_torch(last, dict(state, history=history, step=step, best_epoch=best_epoch,
                                 optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rng_state()))
            if epoch == best_epoch:
                save_torch(folder/"best.pth", state)
            write_csv(folder/"epochs.csv", history)
            print(history[-1], flush=True)
    finally:
        training.close()
        validation.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=MODELS, required=True)
    parser.add_argument("--patches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = 1
    if min(args.batch_size, args.epochs) < 1:
        parser.error("Batch size and epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with output_lock(args.output/"train.lock"):
        train(args)
