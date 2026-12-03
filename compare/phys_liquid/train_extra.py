"""Phys-Liquid ANCF-Net/PointPAD: native training, fixed validation and resumable queue."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import errno
from collections import defaultdict
from datetime import datetime
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "compare")]
from retrain_common import read_json, sha256, stable_seed, write_json
from sample_train_val import output_lock, require, write_csv
from training_data import FluidDataset, aggregate_validation, frame_rows, prepare
from extra_models import MODELS, native_defaults


def sources():
    files = [HERE / name for name in
             ("train_extra.py", "extra_models.py", "training_data.py", "training_model.py", "sample_train_val.py")]
    files += [ROOT / "compare" / name for name in
              ("retrain_adapters.py", "retrain_common.py", "retrain_worker.py", "native_training_adapter.py",
               "native_io_cache.py", "run_native_training.py", "native_training_protocol.py",
               "evaluate_pugaussian_protocol.py")]
    for model in MODELS:
        folder = ROOT / "n_compare" / f"{model}-main"
        files += [path for path in folder.rglob("*")
                  if path.is_file() and path.suffix in (".py", ".cpp", ".cu", ".h", ".hpp", ".ply")
                  and not set(path.relative_to(folder).parts).intersection(
                      {"__pycache__", "build", "dist", "output", "data", "pretrain", "pretrained_model", "result", "results"})]
    return {path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted(set(files))}


def model_config(model, args, output, cache, manifest, smoke):
    defaults = native_defaults(model, args.native_profile)
    return dict(protocol="phys_liquid_extra_native_training_v1", model=model, dataset="phys_liquid",
                native_argument_profile=args.native_profile, output=str(output), patch_root=str(cache),
                epochs=1 if smoke else args.epochs or defaults["epochs"],
                batch_size=args.batch_size or defaults["batch_size"], model_seed=defaults["model_seed"],
                data_seed=args.seed, input_policy="native", smoke=smoke, smoke_batches=2,
                patch_manifest_sha256=sha256(cache / "manifest.json"),
                train_h5_sha256=manifest["train"]["sha256"], val_h5_sha256=manifest["val"]["sha256"],
                selection="fixed_final_epoch; best validation patch CD retained as diagnostic",
                diagnostic=args.diagnostic, log_every=args.log_every, val_every=args.val_every,
                native_loss="distance_regression" if model == "ANCF-Net" else "10 * DCD + regularizer")


def validate(adapter, dataset, loader, seed):
    import torch
    from retrain_worker import isolated_rng, seed_all
    scores = defaultdict(list)
    with isolated_rng():
        seed_all(stable_seed(seed, "fixed-validation"))
        for batch in loader:
            prediction = adapter.predict_patch(batch["input"])
            with torch.no_grad():
                forward, backward, _, _ = adapter.distances(
                    prediction, batch["gt"].cuda().contiguous())
                values = (forward.mean(1) + backward.mean(1)).cpu().tolist()
            for frame, value in zip(batch["frame_index"].tolist(), values):
                require(math.isfinite(value), "Nonfinite validation CD")
                scores[frame].append(value)
    return aggregate_validation(scores, dataset.info)


def run_worker(config, resume):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from extra_models import ExtraAdapter, gradient_probe
    from retrain_worker import seed_all, rng_state, restore_rng, save_torch, isolated_rng
    from training_model import cuda_operator_probe

    out, cache = Path(config["output"]), Path(config["patch_root"])
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    train = valid = None
    try:
        require(torch.cuda.is_available(), "Training requires CUDA and the server's native CUDA extensions")
        require(sha256(cache / "manifest.json") == config["patch_manifest_sha256"], "Patch manifest changed")
        for split in ("train", "val"):
            require(sha256(cache / f"{split}.h5") == config[f"{split}_h5_sha256"], f"{split} H5 changed")
        manifest = read_json(cache / "manifest.json")
        provenance = sources()
        environment = dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda)
        seed_all(config["model_seed"])
        adapter = ExtraAdapter(config)
        operator_checks = cuda_operator_probe(adapter)
        binaries = ["pointops_cuda", "chamfer_3D"]
        environment["operators"] = {name: sha256(importlib.import_module(name).__file__) for name in binaries}
        environment["pointnet_backend"] = adapter.backend
        limit = config["batch_size"] * config["smoke_batches"] if config["smoke"] else None
        train = FluidDataset(cache, manifest, "train", adapter, limit)
        valid = FluidDataset(cache, manifest, "val", adapter, limit)
        require(len(train) >= config["batch_size"], "Training set is smaller than one batch")
        generator = torch.Generator()
        loader = DataLoader(train, batch_size=config["batch_size"], shuffle=True,
                            num_workers=0, generator=generator, drop_last=False)
        valid_loader = DataLoader(valid, batch_size=config["batch_size"], shuffle=False, num_workers=0)
        write_json(out / "config.json", config)
        write_json(out / "manifest.json", dict(config=config, sources=provenance, environment=environment,
                    gpu=torch.cuda.get_device_name(0), parameters=sum(p.numel() for p in adapter.net.parameters()),
                    native_arguments=vars(adapter.args), operator_checks=operator_checks,
                    train_patches=len(train), validation_patches=len(valid), steps_per_epoch=len(loader)))
        step, start, history, best = 0, 1, [], float("inf")
        checkpoint = out / "last.pth"
        if checkpoint.exists():
            require(resume, "Existing training checkpoint; use --resume")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            require(saved["config"] == config and saved["sources"] == provenance
                    and saved["environment"] == environment, "Resume code/config/environment changed")
            adapter.net.load_state_dict(saved["model"], strict=True)
            adapter.optimizer.load_state_dict(saved["optimizer"])
            adapter.scheduler.load_state_dict(saved["scheduler"])
            adapter.health.update(saved["health"])
            step, start, history, best = saved["global_step"], saved["epoch"] + 1, saved["history"], saved["best"]
            restore_rng(saved["rng"])
            del saved
        with isolated_rng():
            probe = {key: value[:2].clone() for key, value in next(iter(loader)).items()}
        write_json(status_path, dict(status="training", epoch=start - 1, global_step=step))
        with (out / "training.jsonl").open("a", encoding="utf-8") as log:
            for epoch in range(start, config["epochs"] + 1):
                train.epoch = epoch
                generator.manual_seed(stable_seed(config["model_seed"], "native-shuffle", epoch))
                started, total, amount, gradient_max = time.monotonic(), 0.0, 0, 0.0
                for index, batch in enumerate(loader, 1):
                    metrics = adapter.train_batch(batch, step, epoch)
                    require(all(math.isfinite(float(value)) for value in metrics.values()), "Nonfinite training metric")
                    total += metrics.get("total_loss", metrics.get("total")) * len(batch["input"])
                    gradient_max = max(gradient_max, metrics["gradient_norm"])
                    amount += len(batch["input"])
                    step += 1
                    if index == 1 or index % config["log_every"] == 0 or index == len(loader):
                        row = dict(model=config["model"], epoch=epoch, batch=index, batches=len(loader),
                                   global_step=step, **metrics)
                        log.write(json.dumps(row) + "\n")
                        log.flush()
                        print(json.dumps(row), flush=True)
                adapter.epoch_end()
                health = gradient_probe(adapter, probe, config["model_seed"])
                validation_cd = None
                if epoch == 1 or epoch % config["val_every"] == 0 or epoch == config["epochs"]:
                    validation_cd = validate(adapter, valid, valid_loader, config["model_seed"])
                require(gradient_max > 0 and adapter.health["parameter_step_max"] > 0,
                        "No effective parameter update")
                epoch_row = dict(epoch=epoch, global_step=step, train_loss=total / amount,
                                 val_patch_CD_sq=validation_cd, seconds=time.monotonic() - started, **health)
                history.append(epoch_row)
                state = dict(model=adapter.net.state_dict(), model_name=config["model"], config=config,
                             epoch=epoch, global_step=step)
                if validation_cd is not None and validation_cd < best:
                    best = validation_cd
                    save_torch(out / "best.pth", dict(state, validation_CD=validation_cd))
                save_torch(checkpoint, dict(state, optimizer=adapter.optimizer.state_dict(),
                           scheduler=adapter.scheduler.state_dict(), rng=rng_state(), health=adapter.health,
                           sources=provenance, environment=environment, history=history, best=best))
                write_csv(out / "epochs.csv", history)
                write_json(status_path, dict(status="training", epoch=epoch, global_step=step,
                                            val_patch_CD_sq=validation_cd))
                print(json.dumps(dict(phase="epoch_complete", model=config["model"], **epoch_row)), flush=True)
        save_torch(out / "final.pth", dict(model=adapter.net.state_dict(), model_name=config["model"],
                   config=config, epoch=config["epochs"], global_step=step))
        write_json(status_path, dict(status="completed", model=config["model"], smoke=config["smoke"],
                    diagnostic=config["diagnostic"], epoch=config["epochs"], global_step=step,
                    final_sha256=sha256(out / "final.pth"), best_validation_CD=best,
                    formal_checkpoint="final.pth", test_evaluated=False, operator_checks=operator_checks))
    except BaseException as exc:
        write_json(status_path, dict(status="failed", error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        if train is not None:
            train.close()
        if valid is not None:
            valid.close()


def worker_environment():
    env = dict(os.environ)
    libraries = [ROOT / "compare/.pugaussian-runtime/python", ROOT / "compare/.physliquid-runtime/python"]
    paths = [str(path) for path in libraries if path.is_dir()]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env.update(PYTHONPATH=os.pathsep.join(paths), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/home/zk/fluid_resampling"))
    parser.add_argument("--patch-root", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--batch-size", type=int, help="Override the native batch size (32)")
    parser.add_argument("--native-profile", choices=("pu1k", "pugan"), default="pu1k")
    parser.add_argument("--epochs", type=int, help="Explicit budget override for each selected model")
    parser.add_argument("--patches-per-frame", type=int, default=12)
    parser.add_argument("--val-patches-per-frame", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wait-for-training", action="store_true",
                        help="Wait for the existing training lock before preparing data or using CUDA")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--diagnostic", action="store_true", help="Allow diagnostic frame subsets for local checks")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(read_json(args.worker), args.resume)
        return
    require((args.batch_size is None or args.batch_size >= 2)
            and args.patches_per_frame > 0 and args.val_patches_per_frame > 0
            and args.log_every > 0 and args.val_every > 0
            and (args.epochs is None or args.epochs > 0), "Invalid positive training option")
    require(len(args.models) == len(set(args.models)), "Duplicate model")
    base = args.data_root.resolve()
    cache = (args.patch_root or base / "processed/training_patches_256_1024_v1").resolve()
    if args.plan:
        frames = {split: len(frame_rows(base, split, args.diagnostic)[1]) for split in ("train", "val")}
        print(json.dumps(dict(data_root=str(base), patch_root=str(cache), frames=frames,
                    train_patches=frames["train"] * args.patches_per_frame,
                    validation_patches=frames["val"] * args.val_patches_per_frame,
                    native_profile=args.native_profile,
                    jobs=[dict(model=model, epochs=args.epochs or native_defaults(
                                   model, args.native_profile)["epochs"],
                               batch_size=args.batch_size or native_defaults(
                                   model, args.native_profile)["batch_size"],
                               training="256 -> 1024", validation="fixed patches")
                          for model in args.models]), indent=2), flush=True)
        return
    from run_native_training import invoke
    out = (args.run_dir or ROOT / "compare/phys-liquid-training-runs" /
           f"fluid-extra-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    require(not args.resume or args.run_dir is not None, "Resume requires the original --run-dir")
    env = worker_environment()
    lock = ROOT / "compare/.pugaussian-runtime/training.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        waiting = False
        while True:
            try:
                stack.enter_context(output_lock(lock))
                break
            except OSError as exc:
                if not args.wait_for_training or exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if not waiting:
                    print("Waiting for the current training queue to release its lock; no CUDA work started.", flush=True)
                    waiting = True
                time.sleep(15)
        manifest = prepare(base, cache, args.patches_per_frame, args.val_patches_per_frame,
                           args.seed, args.diagnostic)
        if args.prepare_only:
            return
        options = dict(data_root=str(base), patch_root=str(cache), models=args.models, batch_size=args.batch_size,
                       epochs=args.epochs, seed=args.seed, diagnostic=args.diagnostic, smoke_only=args.smoke_only,
                       log_every=args.log_every, val_every=args.val_every, native_profile=args.native_profile,
                       patch_manifest_sha256=sha256(cache / "manifest.json"), sources=sources())
        out.mkdir(parents=True, exist_ok=True)
        metadata = out / "run.json"
        if metadata.exists():
            require(args.resume and read_json(metadata) == options, "Existing run/options differ; use a new --run-dir")
        else:
            require(not any(out.iterdir()), "Existing unrecognized run directory")
            write_json(metadata, options)
        for smoke in (True, False):
            if not smoke and args.smoke_only:
                break
            for model in args.models:
                destination = out / "smoke" / model if smoke else out / model
                destination.mkdir(parents=True, exist_ok=True)
                config = model_config(model, args, destination, cache, manifest, smoke)
                config_file = destination / "config.json"
                if config_file.exists():
                    require(read_json(config_file) == config, "Worker configuration changed")
                else:
                    write_json(config_file, config)
                command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--worker", str(config_file)]
                if args.resume:
                    command.append("--resume")
                print(f"{'Smoke' if smoke else 'Training'} {model}, epochs={config['epochs']}, "
                      f"batch={config['batch_size']}, profile={args.native_profile}, output={destination}", flush=True)
                invoke(command, env, destination / "train.log")
        statuses = {model: read_json((out / "smoke" / model if args.smoke_only else out / model) / "status.json")
                    for model in args.models}
        require(all(value["status"] == "completed" for value in statuses.values()), "Incomplete model queue")
        write_json(out / "completed.json", dict(status="completed", smoke_only=args.smoke_only,
                    diagnostic=args.diagnostic, models=statuses))
        print(f"Completed model queue: {out}", flush=True)


if __name__ == "__main__":
    main()
