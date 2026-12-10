"""Repeat the step-50 Grad-PU run and retain an inference checkpoint at every epoch."""
import argparse
import importlib
import math
from pathlib import Path
import shutil
import time

import train_gradpu_v2 as native
from retrain_common import read_json, sha256, stable_seed, write_json
from sample_train_val import output_lock, require, write_csv


def epoch_path(folder, epoch):
    return folder / "checkpoints" / f"epoch_{epoch:03d}.pth"


def verify_archive(folder, history):
    for epoch, row in enumerate(history, 1):
        path = epoch_path(folder, epoch)
        require(int(row["epoch"]) == epoch and path.is_file() and sha256(path) == row["checkpoint_sha256"],
                f"Missing or changed Grad-PU epoch {epoch}: {path}")


def train(args):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from native_training_worker import gradient_probe
    from retrain_worker import seed_all, isolated_rng, rng_state, restore_rng, save_torch
    from training_model import FluidAdapter, cuda_operator_probe

    cache = args.patch_root.resolve()
    manifest = native.prepare(args.data_root.resolve(), cache, 12, 4, args.seed, args.diagnostic)
    folder = args.run_dir.resolve() / ("smoke/Grad-PU" if args.smoke else "Grad-PU")
    folder.mkdir(parents=True, exist_ok=True)
    cfg = native.model_config("Grad-PU", args, folder, cache, manifest, args.smoke)
    cfg.update(keep_epoch_weights=True)
    sources = native.sources()
    sources[Path(__file__).resolve().relative_to(native.ROOT).as_posix()] = sha256(__file__)
    config_file, status_file, last = folder/"config.json", folder/"status.json", folder/"last.pth"
    if config_file.exists():
        require(args.resume and read_json(config_file) == cfg, "Existing Grad-PU output or settings differ")
    else:
        require(not any(folder.iterdir()), f"Unrecognized Grad-PU output: {folder}")
    if (folder/"manifest.json").exists():
        require(read_json(folder/"manifest.json")["sources"] == sources, "Grad-PU source changed")
    if status_file.exists() and read_json(status_file)["status"] == "completed":
        status = read_json(status_file)
        history = read_json(folder/"checkpoint_index.json")
        require(len(history) == cfg["epochs"], "Incomplete checkpoint index")
        verify_archive(folder, history)
        require(set((folder/"checkpoints").glob("*.pth")) == {epoch_path(folder, i) for i in range(1, len(history)+1)},
                "Unexpected files in completed checkpoint archive")
        native.check_completed(folder, cfg, status)
        require(sha256(epoch_path(folder, status["best_epoch"])) == status["best_sha256"], "Archived best differs")
        last.unlink(missing_ok=True)
        print(f"Verified {len(history)} archived epochs in {folder}", flush=True)
        return
    require(torch.cuda.is_available(), "Grad-PU requires CUDA")
    for split in ("train", "val"):
        require(sha256(cache/f"{split}.h5") == cfg[f"{split}_h5_sha256"], f"Changed {split} patches")
    write_json(config_file, cfg)
    (folder/"checkpoints").mkdir(exist_ok=True)
    native_model_seed = cfg["model_seed"]
    seed_all(native_model_seed)
    adapter = FluidAdapter(cfg)
    native.configure_inference(adapter)
    checks = cuda_operator_probe(adapter)
    environment = dict(torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__,
                       pointnet_backend=adapter.backend, operators={k: sha256(importlib.import_module(k).__file__)
                       for k in ("pointops_cuda", "chamfer_3D")})
    limit = cfg["batch_size"]*2 if args.smoke else None
    dataset = native.FluidDataset(cache, manifest, "train", adapter, limit)
    try:
        frames = native.load_validation_frames(manifest, args.smoke)
        generator = torch.Generator()
        loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, generator=generator, num_workers=0)
        require(len(dataset) >= cfg["batch_size"], "Training set is smaller than one batch")
        provenance = dict(config=cfg, sources=sources, environment=environment, gpu=torch.cuda.get_device_name(0),
                          native_arguments=vars(adapter.args), operator_checks=checks, validation_frames=len(frames),
                          train_patches=len(dataset), steps_per_epoch=len(loader))
        write_json(folder/"manifest.json", provenance)
        history, step = [], 0
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False)
            require(saved["config"] == cfg and saved["sources"] == sources and saved["environment"] == environment,
                    "Resume environment, sources or configuration changed")
            adapter.net.load_state_dict(saved["model"])
            adapter.optimizer.load_state_dict(saved["optimizer"])
            adapter.scheduler.load_state_dict(saved["scheduler"])
            adapter.health.update(saved["health"])
            step, history = saved["global_step"], saved["history"]
            require(saved["epoch"] == len(history), "Inconsistent resume history")
            verify_archive(folder, history)
            restore_rng(saved["rng"])
            del saved
        with isolated_rng():
            probe = {k: v[:2].clone() for k, v in next(iter(loader)).items()}
        write_json(status_file, dict(status="training", epoch=len(history)))
        for epoch in range(len(history)+1, cfg["epochs"]+1):
            dataset.epoch = epoch
            generator.manual_seed(stable_seed(native_model_seed, "native-shuffle", epoch))
            started, total, amount, grad_max = time.monotonic(), 0., 0, 0.
            for i, batch in enumerate(loader, 1):
                metrics = adapter.train_batch(batch, step, epoch)
                require(all(math.isfinite(float(x)) for x in metrics.values()), "Nonfinite Grad-PU training metric")
                n = len(batch["input"])
                total += n * metrics.get("total_loss", metrics.get("total"))
                amount += n
                grad_max = max(grad_max, metrics["gradient_norm"])
                step += 1
                if i == 1 or i % args.log_every == 0:
                    print(f"Grad-PU epoch {epoch}/{cfg['epochs']} batch {i}/{len(loader)} loss={total/amount:.7g}", flush=True)
            adapter.epoch_end()
            health = gradient_probe(adapter, probe, native_model_seed)
            score = native.validate_frames(adapter, frames)
            require(math.isfinite(score) and grad_max > 0 and adapter.health["parameter_step_max"] > 0,
                    "Invalid validation CD or no effective parameter update")
            weights = dict(model=adapter.net.state_dict(), model_name="Grad-PU", config=cfg, epoch=epoch, global_step=step)
            path = epoch_path(folder, epoch)
            save_torch(path, dict(weights, validation_CD=score))
            history.append(dict(epoch=epoch, global_step=step, train_loss=total/amount, val_frame_CD_sq=score,
                                checkpoint=str(path.relative_to(folder).as_posix()), checkpoint_sha256=sha256(path),
                                seconds=time.monotonic()-started, **health))
            # Commit the epoch only after its lightweight inference archive is durable.
            save_torch(last, dict(weights, history=history, optimizer=adapter.optimizer.state_dict(),
                                 scheduler=adapter.scheduler.state_dict(), rng=rng_state(), sources=sources,
                                 environment=environment, health=adapter.health))
            write_csv(folder/"epochs.csv", history)
            write_json(status_file, dict(status="training", epoch=epoch, val_frame_CD_sq=score))
            print(f"Saved {path.name}, full-frame validation CD={score:.8g}", flush=True)
        verify_archive(folder, history)
        write_csv(folder/"epochs.csv", history)
        write_json(folder/"checkpoint_index.json", history)
        best_epoch, best = native.selected_epoch(folder, cfg["epochs"])
        tmp = folder/"best.pth.tmp"
        shutil.copyfile(epoch_path(folder, best_epoch), tmp)
        tmp.replace(folder/"best.pth")
        write_json(status_file, dict(status="completed", epoch=cfg["epochs"], model="Grad-PU", best_epoch=best_epoch,
                                    best_validation_CD=best, best_sha256=sha256(folder/"best.pth"),
                                    archived_epochs=len(history), formal_checkpoint="best.pth", smoke=args.smoke,
                                    diagnostic=args.diagnostic, test_evaluated=False))
        last.unlink(missing_ok=True)
    finally:
        dataset.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--patch-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.set_defaults(seed=20261130, native_profile="pu1k", val_every=1)
    args = parser.parse_args()
    require(args.epochs > 0 and args.batch_size >= 2 and args.log_every > 0, "Invalid training settings")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with output_lock(args.run_dir/"archive.lock"):
        train(args)
