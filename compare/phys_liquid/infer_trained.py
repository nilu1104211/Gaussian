"""Frozen Phys-Liquid final/best weights -> native full-frame 2048-to-8192 inference."""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARIES = [ROOT / "compare/.physliquid-runtime/added_networks/python",
             ROOT / "compare/.pugaussian-runtime/python", ROOT / "compare/.physliquid-runtime/python"]
sys.path[:0] = [str(path) for path in LIBRARIES if path.is_dir()] + [str(HERE), str(ROOT / "compare")]
from fluid_test_common import dump, sample_seed, sha
DATA = ROOT.parent / 'fluid_resampling/processed/test_full_boundary_2048_8192_v1'

MODELS = ("RepKPU", "PU-CRN", "Grad-PU", "ANCF-Net", "PointPAD")
TRAINING = ROOT / "compare/phys-liquid-training-runs/fluid-three-v2"
RUN = ROOT / "compare/phys-liquid-runs/20261203_fluid_trained_v2"


def load_trained(kind, training, checkpoint_kind="final"):
    import torch
    if kind in ("ANCF-Net", "PointPAD"):
        from extra_models import ExtraAdapter as Adapter
        training_domain = "Phys-Liquid extra native training v1"
    else:
        from training_model import FluidAdapter as Adapter
        training_domain = "Phys-Liquid historical native training v2"
    folder = training / kind
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if status["status"] != "completed" or config["smoke"] or config["diagnostic"]:
        raise ValueError("Expected completed formal training")
    checkpoint = folder / f"{checkpoint_kind}.pth"
    digest = sha(checkpoint)
    if checkpoint_kind == "final" and digest != status["final_sha256"]:
        raise ValueError("Final checkpoint hash mismatch")
    changed = []
    for name, expected in manifest["sources"].items():
        content = (ROOT / name).read_bytes()
        if expected not in (hashlib.sha256(content).hexdigest(),
                            hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()):
            changed.append(name)
    if changed:
        raise ValueError(f"Training/inference source mismatch: {changed}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["model_name"] != kind or state["config"] != config:
        raise ValueError("Checkpoint model/config/epoch mismatch")
    validation_cd = None
    if checkpoint_kind == "best":
        with (folder / "epochs.csv").open(encoding="utf-8-sig", newline="") as stream:
            validation = [(int(row["epoch"]), float(row["val_patch_CD_sq"]))
                          for row in csv.DictReader(stream) if row["val_patch_CD_sq"]]
        expected_epoch, validation_cd = min(validation, key=lambda row: row[1])
        if (state["epoch"] != expected_epoch or state.get("validation_CD") != validation_cd
                or status["best_validation_CD"] != validation_cd):
            raise ValueError("Best checkpoint does not match minimum logged validation patch CD")
        selection = "minimum_validation_patch_CD"
    elif checkpoint_kind == "final":
        if state["epoch"] != config["epochs"]:
            raise ValueError("Expected predetermined final training epoch")
        selection = "fixed_final_epoch"
    else:
        raise ValueError("Unknown checkpoint selection")
    adapter = Adapter(config)
    if kind == "ANCF-Net":
        adapter.args.truncate_distance = True  # Native test CLI, also used by validation.
    elif kind == "PointPAD":
        adapter.test_module = importlib.import_module("test")
    backend = manifest["environment"]["pointnet_backend"]
    if kind == "PU-CRN" and backend == "historical_torch_reference":
        # Match the recorded backend even on a machine with optional PointNet++ binaries.
        adapter.pointnet_ops._cuda_ops = None
        adapter.backend = "historical_torch_reference"
    if adapter.backend != backend:
        raise ValueError(f"Expected recorded backend {backend}, found {adapter.backend}")
    loaded = adapter.net.load_state_dict(state["model"], strict=True)
    adapter.net.eval()
    for parameter in adapter.net.parameters():
        parameter.requires_grad_(False)
    initial = {name: value.detach().clone() for name, value in adapter.net.state_dict().items()}
    metadata = dict(model=kind, checkpoint=str(checkpoint), checkpoint_sha256=digest,
                    checkpoint_training_domain=training_domain,
                    epoch=state["epoch"], selection=selection, checkpoint_kind=checkpoint_kind,
                    selection_validation_patch_CD=validation_cd, strict_load=str(loaded),
                    effective_backend=backend, native_arguments=vars(adapter.args),
                    training_config=config, training_sources_sha256=manifest["sources"],
                    checkpoint_training_manifest_sha256=sha(folder / "manifest.json"),
                    parameters=sum(parameter.numel() for parameter in adapter.net.parameters()))
    if kind in ("Grad-PU", "ANCF-Net"):
        metadata['inference_notes'] = [
            'Historical best selection is retained; patch validation has a known update-scale mismatch.',
            'Native full-frame update settings are frozen; no test-set step-size tuning.',
            'truncate_distance=True for native inference; only query coordinates require gradients.']
        metadata['native_test_step_size'] = adapter.args.test_step_size

    def predict(points):
        if kind == "ANCF-Net":
            tensor = torch.as_tensor(points, device="cuda", dtype=torch.float32).T.contiguous()[None]
            with torch.no_grad():
                tensor, center, radius = adapter.utils.normalize_point_cloud(tensor)
            with torch.enable_grad():
                result = adapter.test_module.pcd_upsample(adapter.args, adapter.net, tensor)
            return (center + result * radius).detach()[0].T.contiguous().cpu().numpy()
        with torch.no_grad():
            return adapter.infer(points)

    def unchanged():
        return all(torch.equal(value, initial[name]) for name, value in adapter.net.state_dict().items())

    return predict, metadata, unchanged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--training-run", type=Path, default=TRAINING)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--checkpoint", choices=("final", "best"), default="final")
    parser.add_argument("--limit", type=int, help="Diagnostic subset only; use a separate run directory")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    args.run = args.run or (RUN if args.checkpoint == "final" else RUN.with_name(RUN.name + "_best"))
    import numpy as np
    import torch
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = args.run / args.model
    folder.mkdir(parents=True, exist_ok=True)
    status_path = folder / "status.json"
    if status_path.exists() and not args.resume:
        raise FileExistsError(f"Use --resume or a new run directory: {folder}")
    with (args.data / "sample_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 732 or len({row["sequence_id"] for row in rows}) != 10:
        raise ValueError("Expected complete 732-frame test manifest")
    if not all(row["split"] == "test" and row["status"] == "success" for row in rows):
        raise ValueError("Invalid test samples")
    if args.limit:
        rows = [rows[int(index)] for index in np.linspace(0, len(rows) - 1, args.limit)]
    started = time.perf_counter()
    seed = 20261201
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    status = dict(model=args.model, state="loading", expected=len(rows), completed=0,
                  diagnostic=bool(args.limit), checkpoint_selection=f"{args.checkpoint}.pth")
    dump(status_path, status)
    try:
        predict, provenance, unchanged = load_trained(args.model, args.training_run, args.checkpoint)
        provenance.update(python=sys.version, executable=sys.executable, numpy=np.__version__,
                          torch=str(torch.__version__), cuda=torch.version.cuda,
                          gpu=torch.cuda.get_device_name(0), inference_script_sha256=sha(__file__),
                          common_helper_sha256=sha(HERE / 'fluid_test_common.py'),
                          manifest_sha256=sha(args.data / "sample_manifest.csv"),
                          seed_policy="SHA256(20261201|sequence|frame), same as the previous fluid evaluation",
                          coordinate_system="dataset-normalized; restore native input/patch transforms; invert saved Input transform only in metrics",
                          diagnostic=bool(args.limit))
        provenance_path = folder / "provenance.json"
        if args.resume and provenance_path.exists():
            previous = json.loads(provenance_path.read_text(encoding="utf-8"))
            if previous != provenance:
                raise ValueError("Resume inference provenance changed")
        dump(provenance_path, provenance)
        status["state"] = "running"
        for index, row in enumerate(rows, 1):
            seq, frame = row["sequence_id"], int(row["frame_id"])
            destination = folder / "predictions" / seq / f"fluid_mesh_{frame:04d}.npz"
            source = args.data / row["input_path"]
            source_hash = sha(source)
            if args.resume and destination.exists():
                with np.load(destination) as saved:
                    if (saved["prediction"].shape != (8192, 3) or not np.isfinite(saved["prediction"]).all()
                            or str(saved["input_sha256"]) != source_hash
                            or str(saved["checkpoint_sha256"]) != provenance["checkpoint_sha256"]):
                        raise ValueError(f"Invalid saved prediction: {destination}")
                    if not np.array_equal(np.loadtxt(destination.with_suffix(".xyz"), dtype=np.float32), saved["prediction"]):
                        raise ValueError("XYZ/NPZ differ")
                status["completed"] += 1
                continue
            seed = sample_seed(seq, frame)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            points = np.loadtxt(source, dtype=np.float32)
            if points.shape != (2048, 3) or not np.isfinite(points).all():
                raise ValueError(f"Invalid input: {source}")
            torch.cuda.synchronize()
            tick = time.perf_counter()
            result = predict(points)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - tick
            if result.shape != (8192, 3) or not np.isfinite(result).all() or sha(source) != source_hash:
                raise ValueError(f"Invalid prediction/input mutation: {seq}/{frame}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(destination, prediction=result.astype(np.float32), seed=np.int64(seed),
                                input_sha256=source_hash, checkpoint_sha256=provenance["checkpoint_sha256"],
                                inference_seconds=elapsed)
            np.savetxt(destination.with_suffix(".xyz"), result, fmt="%.9g")
            status["completed"] += 1
            if index % 10 == 0 or index == 1 or index == len(rows):
                status.update(seconds=round(time.perf_counter() - started, 3), last_sample=f"{seq}/{frame:04d}",
                              max_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
                dump(status_path, status)
                print(f"{args.model}: {index}/{len(rows)}; {seq}/{frame:04d}; {elapsed:.3f}s", flush=True)
        if not unchanged():
            raise RuntimeError("Frozen model weights/buffers changed")
        status.update(state="completed", seconds=round(time.perf_counter() - started, 3),
                      frozen_state_unchanged=True,
                      checkpoint_unchanged=sha(provenance["checkpoint"]) == provenance["checkpoint_sha256"])
        dump(status_path, status)
        print(json.dumps(status), flush=True)
    except BaseException as exc:
        status.update(state="failed", error=repr(exc), seconds=round(time.perf_counter() - started, 3))
        dump(status_path, status)
        raise


if __name__ == "__main__":
    main()
