"""Validate all 60 frozen Fluid6 checkpoints at step 153, then test only the winner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from gradpu_step_sweep_e60 import (
    ARCHIVE, HERE, ROOT, VAL, aggregate, evaluate, load_checkpoint, save, validation_data,
)
from fluid_test_common import sample_seed
from gradpu_frame_v2 import SELECTION, configure_inference
from sample_train_val import output_lock, read_csv, require, sha256
import numpy as np

STEP = 153
MODEL = f"Grad-PU-step{STEP}"
RUNS = ROOT / "compare/phys-liquid-runs"
TEST = "test_full_boundary_2048_8192_v1"
# Identifiers from the completed, full epoch-60 step sweep.
E60_SHA = "d7a08889805f4b5b15134884cee8a491f8f441ed103c9961c22755e2c69826bd"
VAL_SHA = "6cc5f046e7dd0c72272dfb6aa973eb9059aed95b0e1c1e62ff6f40599126c5c1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def record(path, value):
    """Refuse to mix results across runs, even when resuming a partial run."""
    if path.exists():
        require(read(path) == value, f"Changed run: {path}. Use a new output directory.")
    else:
        save(path, value)


def check_archive(folder, smoke):
    status = read(folder / "status.json")
    index = read(folder / "checkpoint_index.json")
    manifest = read(folder / "manifest.json")
    require(status["status"] == "completed" and status["epoch"] == status["archived_epochs"] == 60
            and [r["epoch"] for r in index] == list(range(1, 61)), "Incomplete Fluid6 archive")
    cfg = load_checkpoint(folder / "checkpoints/epoch_060.pth", smoke)["config"]
    require(cfg == manifest["config"] == read(folder / "config.json"), "Training config mismatch")
    if not smoke:
        require(not status["diagnostic"] and not status["smoke"] and index[-1]["checkpoint_sha256"] == E60_SHA,
                "Expected the formal Fluid6 archive from the step sweep")
    for name, expected in manifest["sources"].items():
        content = (ROOT / name).read_bytes()
        require(expected in {hashlib.sha256(content).hexdigest(),
                             hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()},
                f"Training source changed: {name}")
    for row in index:
        epoch = row["epoch"]
        require(row["checkpoint"] == f"checkpoints/epoch_{epoch:03d}.pth"
                and row["global_step"] == epoch * manifest["steps_per_epoch"]
                and sha256(folder / row["checkpoint"]) == row["checkpoint_sha256"],
                f"Missing or changed checkpoint at epoch {epoch}")
    return manifest, index


def restore(adapter, path, row):
    import torch

    require(sha256(path) == row["checkpoint_sha256"], f"Weight changed: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require(saved["model_name"] == "Grad-PU" and saved["config"] == adapter.config
            and saved["epoch"] == row["epoch"] and saved["global_step"] == row["global_step"]
            and saved["validation_CD"] == row["val_frame_CD_sq"], f"Wrong checkpoint: {path}")
    adapter.net.load_state_dict(saved["model"], strict=True)
    adapter.net.eval().requires_grad_(False)
    adapter.args.test_step_size = STEP
    return saved["model"]


def verify_frozen(adapter, initial):
    import torch

    require(adapter.args.test_step_size == STEP and adapter.args.num_iterations == 10
            and all(torch.equal(value.cpu(), initial[name]) for name, value in adapter.net.state_dict().items()),
            "Inference parameters or frozen weights changed")


def validate(args, out, state, adapter, index, frames, stamp):
    val = out / "val"
    val.mkdir(exist_ok=True)
    summaries, sequences, details = [], [], []

    def progress(count):
        state["finished_frames"] = count
        save(out / "status.json", state)

    for row in index:
        epoch = row["epoch"]
        folder = val / f"epoch_{epoch:03d}"
        folder.mkdir(exist_ok=True)
        state.update(stage="validation", epoch=epoch, frames=len(frames))
        print(f"[val] epoch={epoch}/60 step={STEP}", flush=True)
        initial = restore(adapter, args.archive / row["checkpoint"], row)
        # Each checkpoint has its own cache. The protocol covers the full archive and inputs.
        scores = evaluate(STEP, adapter, frames, folder, f"{stamp}:{epoch}", progress)
        verify_frozen(adapter, initial)
        result, grouped = aggregate(STEP, scores)
        result.update(epoch=epoch, median_CD_x1000=float(np.median([s["CD"] for s in scores]) * 1000),
                      checkpoint_sha256=row["checkpoint_sha256"])
        if not args.smoke:
            result["step50_CD_x1000"] = row["val_frame_CD_sq"] * 1000
            result["gain_vs_50_percent"] = 100 * (1 - result["CD_x1000"] / result["step50_CD_x1000"])
        summaries.append(result)
        sequences.extend(dict(epoch=epoch, **s) for s in grouped)
        details.extend(dict(epoch=epoch, **s) for s in scores)
        summaries.sort(key=lambda r: (r["CD_x1000"], r["epoch"]))
        save(val / "summary.csv", summaries)
        save(val / "per_sequence.csv", sequences)
        print(f"[val] {epoch}/60 CD={result['CD_x1000']:.8f} HD={result['HD_x1000']:.8f} "
              f"best_epoch={summaries[0]['epoch']} best_CD={summaries[0]['CD_x1000']:.8f}", flush=True)

    require(len(summaries) == 60 and len(details) == 60 * len(frames), "Incomplete validation")
    save(val / "per_frame.csv", details)
    best = summaries[0]
    selected = index[best["epoch"] - 1]
    selection = dict(step=STEP, iterations=10, diagnostic=args.smoke, split="val", epochs=60,
                     selection=SELECTION, tie_break="earliest epoch", protocol_sha256=stamp,
                     best=best, source=selected["checkpoint"], checkpoint="best.pth",
                     note="The unchanged archive file stores its original step-50 validation_CD. "
                          "Use best.CD_x1000 here for the step-153 selection.")
    # Publish a separate, byte-identical checkpoint. Never touch Fluid6's step-50 best.pth.
    destination = out / "best.pth"
    if not destination.exists():
        temp = out / "best.pth.tmp"
        shutil.copyfile(args.archive / selected["checkpoint"], temp)
        require(sha256(temp) == best["checkpoint_sha256"], "Selected weights changed")
        temp.replace(destination)
    require(sha256(destination) == best["checkpoint_sha256"], "Different best.pth already exists")
    record(out / "selection.json", selection)
    print(f"[selected] epoch={best['epoch']} step={STEP} val_CD_x1000={best['CD_x1000']:.9f}", flush=True)
    return selected, best


def predict_one(adapter, row, data, folder, digest):
    import torch
    from retrain_worker import seed_all

    seq, frame = row["sequence_id"], int(row["frame_id"])
    src = data / row["input_path"]
    target = folder / "predictions" / seq / f"fluid_mesh_{frame:04d}.npz"
    xyz = target.with_suffix(".xyz")
    source_hash = sha256(src)
    seed = sample_seed(seq, frame)
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            points = saved["prediction"]
            require(str(saved["input_sha256"]) == source_hash and str(saved["checkpoint_sha256"]) == digest
                    and int(saved["step"]) == STEP and int(saved["seed"]) == seed
                    and points.shape == (8192, 3) and np.isfinite(points).all()
                    and np.array_equal(points, np.loadtxt(xyz, dtype=np.float32)), f"Bad cache: {target}")
        return
    observed = np.loadtxt(src, dtype=np.float32)
    require(observed.shape == (2048, 3) and np.isfinite(observed).all(), f"Bad input: {src}")
    seed_all(seed)
    started = time.monotonic()
    with torch.no_grad():
        points = adapter.infer(observed).astype(np.float32)
    elapsed = time.monotonic() - started
    require(sha256(src) == source_hash and points.shape == (8192, 3) and np.isfinite(points).all(),
            f"Invalid prediction or changed input: {src}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial.npz")
    np.savez_compressed(partial, prediction=points, seed=seed, step=STEP, checkpoint_sha256=digest,
                        input_sha256=source_hash, inference_seconds=elapsed)
    np.savetxt(xyz, points, fmt="%.9g")
    partial.replace(target)


def predict_selected(adapter, out, run, selected, best, split, data, rows, smoke):
    checkpoint = out / "best.pth"
    initial = restore(adapter, checkpoint, selected)
    folder = run / MODEL
    folder.mkdir(parents=True, exist_ok=True)
    digest = best["checkpoint_sha256"]
    provenance = dict(model=MODEL, split=split, diagnostic=smoke, epoch=best["epoch"],
                      checkpoint=str(checkpoint), checkpoint_sha256=digest, checkpoint_kind="best",
                      selection=SELECTION, selection_validation_frame_CD=best["CD_x1000"] / 1000,
                      selection_sha256=sha256(out / "selection.json"),
                      manifest_sha256=sha256(data / "sample_manifest.csv"),
                      native_test_step_size=STEP, native_arguments=vars(adapter.args),
                      effective_backend=adapter.backend, training_config=adapter.config,
                      inference_script_sha256=sha256(__file__), seed_policy="sample_seed(sequence, frame)")
    record(folder / "provenance.json", provenance)
    status = dict(state="running", model=MODEL, diagnostic=smoke, expected=len(rows), completed=0,
                  checkpoint_selection="best.pth", step=STEP, epoch=best["epoch"])
    status_path = folder / "status.json"
    save(status_path, status)
    for i, row in enumerate(rows, 1):
        predict_one(adapter, row, data, folder, digest)
        if i == 1 or i % 25 == 0 or i == len(rows):
            status["completed"] = i
            save(status_path, status)
            print(f"[{split} inference] epoch={best['epoch']} step={STEP} {i}/{len(rows)}", flush=True)
    verify_frozen(adapter, initial)
    require(sha256(checkpoint) == digest, "Selected checkpoint changed during inference")
    status.update(state="completed", frozen_state_unchanged=True, checkpoint_unchanged=True)
    save(status_path, status)
    return folder


def comparison_sources(folder, data, index, rows):
    """Include the old predictions only if they belong to the original step-50 winner."""
    sources = {MODEL: str(folder)}
    baseline = RUNS / "fluid6/test/Grad-PU-step50"
    old = min(index, key=lambda r: (r["val_frame_CD_sq"], r["epoch"]))
    if (baseline / "status.json").is_file() and (baseline / "provenance.json").is_file():
        status, meta = read(baseline / "status.json"), read(baseline / "provenance.json")
        complete = (status["state"] == "completed" and not status["diagnostic"]
                    and status["completed"] == status["expected"] == len(rows)
                    and meta["epoch"] == old["epoch"] and meta["native_test_step_size"] == 50
                    and meta["checkpoint_sha256"] == old["checkpoint_sha256"]
                    and meta["manifest_sha256"] == sha256(data / "sample_manifest.csv"))
        if complete and all((baseline / "predictions" / row["sequence_id"] /
                             f"fluid_mesh_{int(row['frame_id']):04d}.{ext}").is_file()
                            for row in rows for ext in ("npz", "xyz")):
            sources["Grad-PU-step50"] = str(baseline)
            print(f"[metrics] including saved step-50 predictions from epoch {old['epoch']}", flush=True)
    if len(sources) == 1:
        print("[metrics] no complete matching step-50 predictions, scoring step 153 alone", flush=True)
    return sources


def assess(args, out, state, adapter, index, selected, best, frames):
    # Smoke exercises prediction and unified metrics on validation data only.
    split = "val" if args.smoke else "test"
    data = args.processed / (VAL if args.smoke else TEST)
    run = out / ("val_preview" if args.smoke else "test")
    rows = read_csv(data / "sample_manifest.csv")
    keys = {(r["sequence_id"], int(r["frame_id"])) for r in rows}
    sequences = {k[0] for k in keys}
    expected = 810 if args.smoke else 732
    require(len(keys) == len(rows) == expected and len(sequences) == 10
            and all(r["split"] == split and r["status"] == "success" for r in rows),
            f"Expected complete {split} manifest")
    if args.smoke:
        rows = [rows[0], rows[-1]]
    else:
        require(sequences.isdisjoint(f[0] for f in frames), "Validation/test sequences overlap")
    state.update(stage=f"{split}_inference", best_epoch=best["epoch"])
    save(out / "status.json", state)
    folder = predict_selected(adapter, out, run, selected, best, split, data, rows, args.smoke)
    source_file = run / "prediction_sources.json"
    if not source_file.exists():
        sources = {MODEL: str(folder)} if args.smoke else comparison_sources(folder, data, index, rows)
        save(source_file, sources)
    sources = read(source_file)
    require(sources.get(MODEL) == str(folder), "Incompatible test prediction sources")
    state.update(stage="metrics")
    save(out / "status.json", state)
    metrics = run / "metrics"
    cmd = [sys.executable, "-B", "-u", str(HERE / "unified_metrics.py"), "--split", split,
           "--data", str(data), "--sources", str(source_file), "--output", str(metrics),
           "--workers", str(args.workers)]
    if args.smoke:
        cmd.extend(["--limit", str(len(rows))])
    subprocess.run(cmd, check=True)
    result = read(metrics / "status.json")
    by_model = {row["model"]: row for row in read(metrics / "summary.json")}
    require(result["state"] == "completed" and result["completed"] == len(rows)
            and set(by_model) == set(sources) and by_model[MODEL]["checkpoint_epoch"] == best["epoch"]
            and by_model[MODEL]["n_frames"] == len(rows), "Incomplete metrics or wrong selected epoch")
    print(f"[{split}] {metrics / 'summary.csv'}", flush=True)
    return by_model


def run(args, out, state):
    import torch
    from training_model import FluidAdapter

    require(torch.cuda.is_available(), "Grad-PU requires CUDA")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    manifest, index = check_archive(args.archive, args.smoke)
    cfg = manifest["config"]
    frames, data_hash = validation_data(args.processed / VAL, cfg, args.smoke)
    require(args.smoke or data_hash == VAL_SHA, "Validation data differs from the epoch-60 sweep")
    adapter = FluidAdapter(cfg)
    configure_inference(adapter)
    require(adapter.args.num_iterations == 10 and adapter.backend == manifest["environment"]["pointnet_backend"],
            "Unexpected Grad-PU settings or backend")
    protocol = dict(step=STEP, iterations=10, diagnostic=args.smoke, epochs=60, split="val", frames=len(frames),
                    validation_arrays_sha256=data_hash, selection=SELECTION, tie_break="earliest epoch",
                    archive=str(args.archive), checkpoint_sha256=[r["checkpoint_sha256"] for r in index],
                    training_manifest_sha256=sha256(args.archive / "manifest.json"),
                    sources={p.name: sha256(p) for p in (Path(__file__), HERE / "gradpu_step_sweep_e60.py")},
                    torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                    numpy=np.__version__, seed_policy="sample_seed(sequence, frame)")
    record(out / "protocol.json", protocol)
    print(f"Grad-PU | GPU={protocol['gpu']} | step={STEP} | 60 x {len(frames)} val frames | "
          f"diagnostic={args.smoke} | {out}", flush=True)
    state.update(state="running")
    selected, best = validate(args, out, state, adapter, index, frames, sha256(out / "protocol.json"))
    metrics = assess(args, out, state, adapter, index, selected, best, frames)
    save(out / "status.json", dict(state="completed", diagnostic=args.smoke, step=STEP, validated_epochs=60,
                                   best_epoch=best["epoch"], validation=best, metrics=metrics))
    print(f"Completed: best_epoch={best['epoch']} step={STEP} results={out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--processed", type=Path, default=ROOT.parent / "fluid_resampling/processed")
    parser.add_argument("--output", type=Path, default=RUNS / "gradpu-fluid6-step153")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Small validation-only check in output/smoke")
    args = parser.parse_args()
    args.archive, args.processed = args.archive.resolve(), args.processed.resolve()
    out = args.output.resolve() / "smoke" if args.smoke else args.output.resolve()
    require(args.workers > 0 and out != args.archive and args.archive not in out.parents,
            "Use positive workers and an output outside the training archive")
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out / "pipeline.lock"):
        state = dict(state="loading", pid=os.getpid(), diagnostic=args.smoke, step=STEP)
        try:
            run(args, out, state)
        except BaseException as exc:
            if state["state"] == "running" or not (out / "status.json").exists():
                state.update(state="failed", error=repr(exc))
                save(out / "status.json", state)
            raise


if __name__ == "__main__":
    try:
        main()
    except BlockingIOError:
        raise SystemExit("The step-153 pipeline is already running in this output directory.")
