"""Search inference step size on Phys-Liquid val, fixing Fluid6 Grad-PU at epoch 60."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "compare")]
from sample_train_val import output_lock, read_csv, require, sha256, write_csv, write_json
from fluid_test_common import sample_seed
from gradpu_frame_v2 import configure_inference, point_scores

import numpy as np


COARSE = (50, 25, 10, 75, 100, 125, 250, 500)
VAL = "val_full_boundary_2048_8192_v1"
ARCHIVE = ROOT / "compare/phys-liquid-training-runs/fluid6/gradpu-step50/Grad-PU"
OUT = ROOT / "compare/phys-liquid-runs/gradpu-fluid6-e60-step-val"


def save(path, data):
    """Windows readers can briefly block atomic replacement of a visible report."""
    write = write_csv if path.suffix == ".csv" else write_json
    for attempt in range(7):
        try:
            write(path, data)
            return
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.1 * 2 ** attempt)


def load_checkpoint(path, smoke):
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    require(saved["model_name"] == cfg["model"] == cfg["native_model"] == "Grad-PU"
            and saved["epoch"] == cfg["epochs"] == 60 and cfg.get("keep_epoch_weights")
            and cfg["protocol"] == "phys_liquid_gradpu_frame_step50_v2"
            and cfg["native_argument_profile"] == "pu1k" and cfg["test_step_size"] == 50,
            "Expected an archived Grad-PU epoch 60 checkpoint")
    if not smoke:
        # The archive's epoch-60 validation result is printed to 8 significant digits in queue.log.
        require(not cfg["diagnostic"] and not cfg["smoke"] and cfg["batch_size"] == 32
                and cfg["model_seed"] == 21 and saved["global_step"] == 140580
                and Path(cfg["output"]).as_posix().endswith("/fluid6/gradpu-step50/Grad-PU")
                and format(saved["validation_CD"], ".8g") == "0.014643952",
                "Not the formal Fluid6 epoch_060.pth recorded in queue.log")
    index = path.parent.parent / "checkpoint_index.json"
    if path.parent.name == "checkpoints" and index.is_file():
        entries = json.loads(index.read_text(encoding="utf-8"))
        require(len(entries) == 60, f"Incomplete archive index: {index}")
        entry = entries[-1]
        require(entry["epoch"] == 60 and entry["checkpoint_sha256"] == sha256(path)
                and entry["global_step"] == saved["global_step"]
                and entry["val_frame_CD_sq"] == saved["validation_CD"], "Archive mismatch")
    return saved


def validation_data(data, cfg, smoke):
    rows = sorted(read_csv(data / "sample_manifest.csv"),
                  key=lambda r: (r["sequence_id"], int(r["frame_id"])))
    keys = [(r["sequence_id"], int(r["frame_id"])) for r in rows]
    require(rows and all(r["split"] == "val" and r["status"] == "success" for r in rows)
            and len(set(keys)) == len(rows), "Invalid validation split")
    if not smoke:
        require(len(rows) == 810 and len({k[0] for k in keys}) == 10, "Expected 810 validation frames")
    expected = {}
    manifest = data.parent / "training_patches_256_1024_v1/manifest.json"
    if not manifest.is_file():
        manifest = Path(cfg["patch_root"]) / "manifest.json"
    if manifest.is_file() and not smoke:
        require(sha256(manifest) == cfg["patch_manifest_sha256"], "Changed patch manifest")
        source = json.loads(manifest.read_text(encoding="utf-8"))["val"]["frames"]
        expected = {(r["sequence_id"], int(r["frame_id"])): r["sha256"] for r in source}
        require(set(keys) == set(expected), "Validation keys differ from training")
    digest = hashlib.sha256()
    frames = []
    for (seq, frame), row in zip(keys, rows[:3] if smoke else rows):
        path = data / row["bundle_path"]
        if expected:
            require(sha256(path) == expected[seq, frame], f"Changed validation bundle {path}")
        with np.load(path, allow_pickle=False) as bundle:
            obs, gt = bundle["input"], bundle["gt"]
        require(obs.shape == (2048, 3) and gt.shape == (8192, 3)
                and np.isfinite(obs).all() and np.isfinite(gt).all(), f"Bad frame {path}")
        digest.update(f"{seq}/{frame}".encode())
        digest.update(obs.tobytes())
        digest.update(gt.tobytes())
        frames.append((seq, frame, obs, gt))
    return frames, digest.hexdigest()


def winner(results):
    return min(results, key=lambda step: (results[step]["CD_x1000"], step))


def refine(steps, best):
    """Insert integer samples between the winner and its adjacent tested values."""
    lo = max((s for s in steps if s < best), default=1)
    hi = min((s for s in steps if s > best), default=500)
    candidates = set()
    for end in (lo, hi):
        candidates.update(round(best + (end - best) * i / 3) for i in (1, 2, 3))
    return sorted(candidates.difference(steps))


def evaluate(step, adapter, frames, out, stamp, progress):
    import torch
    from retrain_worker import seed_all

    cache = out / f"step_{step:03d}.json"
    rows = []
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        require(saved["protocol"] == stamp and saved["step"] == step, "Incompatible cache")
        rows = saved["rows"]
        require(len(rows) <= len(frames) and all(
            (r["sequence_id"], r["frame_id"]) == f[:2] and r["step"] == step
            and all(math.isfinite(r[k]) and r[k] >= 0 for k in ("CD", "HD"))
            for r, f in zip(rows, frames)), f"Invalid rows in {cache}")
    adapter.args.test_step_size = step
    first = len(rows)
    progress(first)
    print(f"step={step} cached={first}/{len(frames)}", flush=True)
    started = time.monotonic()
    with torch.no_grad():
        for i in range(first, len(frames)):
            seq, frame, observed, gt = frames[i]
            seed_all(sample_seed(seq, frame))
            scores = point_scores(adapter.infer(observed), gt)
            require(all(math.isfinite(v) for v in scores.values()), f"Nonfinite score {seq}/{frame}")
            rows.append(dict(step=step, sequence_id=seq, frame_id=frame, CD=scores["CD"], HD=scores["HD"]))
            if len(rows) == len(frames) or len(rows) % 100 == 0:
                save(cache, dict(protocol=stamp, step=step, rows=rows))
                progress(len(rows))
                print(f"step={step} {len(rows)}/{len(frames)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    return rows


def aggregate(step, rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["sequence_id"]].append((row["CD"], row["HD"]))
    sequences = []
    for seq, values in sorted(grouped.items()):
        cd, hd = np.mean(values, axis=0) * 1000
        sequences.append(dict(step=step, sequence_id=seq, frames=len(values), CD_x1000=float(cd), HD_x1000=float(hd)))
    summary = dict(step=step, frames=len(rows), sequences=len(sequences))
    for key in ("CD_x1000", "HD_x1000"):
        summary[key] = float(np.mean([s[key] for s in sequences]))
    return summary, sequences


def run(args, out, status):
    import torch
    from training_model import FluidAdapter

    require(torch.cuda.is_available(), "Grad-PU requires CUDA")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    digest = sha256(args.checkpoint)
    saved = load_checkpoint(args.checkpoint, args.smoke)
    print(f"GPU={torch.cuda.get_device_name(0)}, checkpoint={args.checkpoint}, sha256={digest}", flush=True)
    frames, data_hash = validation_data(args.data, saved["config"], args.smoke)
    print(f"Grad-PU epoch=60, iterations=10, split=val, frames={len(frames)}, "
          f"diagnostic={args.smoke}, output={out}", flush=True)
    adapter = FluidAdapter(saved["config"])
    configure_inference(adapter)
    require(adapter.args.num_iterations == 10, "Expected 10 native coordinate updates")
    adapter.net.load_state_dict(saved["model"], strict=True)
    adapter.net.eval().requires_grad_(False)
    sources = [Path(__file__).resolve(), HERE / "gradpu_frame_v2.py", HERE / "training_model.py",
               HERE / "sample_train_val.py", HERE.parent / "retrain_worker.py",
               HERE / "fluid_test_common.py", HERE.parent / "evaluate_pugaussian_protocol.py",
               HERE.parent / "retrain_adapters.py", HERE.parent / "native_training_adapter.py",
               *sorted((HERE.parent / "Grad-PU-main").rglob("*.py"))]
    protocol = dict(epoch=60, split="val", diagnostic=args.smoke, frames=len(frames),
                    checkpoint_sha256=digest, validation_arrays_sha256=data_hash,
                    original_step50_CD_x1000=1000 * saved["validation_CD"], iterations=10,
                    coarse=list(COARSE), refinement="two passes of integer thirds around best, range 1..500",
                    selection="minimum sequence-mean full-frame CD, smaller step for ties",
                    seeds="sample_seed(sequence, frame)", torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, numpy=np.__version__,
                    sources={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources})
    record = out / "protocol.json"
    if record.exists():
        require(protocol == json.loads(record.read_text(encoding="utf-8")), "Changed run, use a fresh output directory")
    else:
        save(record, protocol)
    stamp = sha256(record)
    results, sequences, details = {}, [], []

    def progress(count):
        status["finished_frames"] = count
        save(out / "status.json", status)

    plan = list(COARSE)
    for phase in ("coarse", "refine1", "refine2"):
        print(f"{phase}: {plan}", flush=True)
        for step in plan:
            status.update(state="running", phase=phase, step=step, completed=list(results),
                          finished_frames=0, frames=len(frames))
            rows = evaluate(step, adapter, frames, out, stamp, progress)
            require(all(torch.equal(value.cpu(), saved["model"][name])
                        for name, value in adapter.net.state_dict().items()), "Model state changed")
            row, grouped = aggregate(step, rows)
            row["phase"] = phase
            results[step] = row
            sequences.extend(grouped)
            details.extend(rows)
            row["gain_vs_50_percent"] = 100 * (1 - row["CD_x1000"] / results[50]["CD_x1000"])
            save(out / "summary.csv", sorted(results.values(), key=lambda r: (r["CD_x1000"], r["step"])))
            save(out / "per_sequence.csv", sequences)
            print(json.dumps(row), flush=True)
            if step == 50 and not args.smoke:
                original = protocol["original_step50_CD_x1000"]
                delta = row["CD_x1000"] - original
                print(f"step=50 CD x1000: archived={original:.9f}, "
                      f"rerun={row['CD_x1000']:.9f}, delta={delta:+.9f}", flush=True)
        plan = refine(results, winner(results))
    require(sha256(args.checkpoint) == digest, "Weight file changed")
    save(out / "per_frame.csv", details)
    best = winner(results)
    by_step = {(r["step"], r["sequence_id"]): r["CD_x1000"] for r in sequences}
    wins = sum(r["CD_x1000"] < by_step[50, r["sequence_id"]] for r in sequences if r["step"] == best)
    selection = dict(epoch=60, diagnostic=args.smoke, frames=len(frames), tested_steps=sorted(results),
                     best=results[best], baseline=results[50],
                     sequences_improved_vs_50=wins,
                     step50_delta_CD_x1000=None if args.smoke else
                     results[50]["CD_x1000"] - protocol["original_step50_CD_x1000"],
                     original_step50_CD_x1000=protocol["original_step50_CD_x1000"])
    save(out / "selection.json", selection)
    save(out / "status.json", dict(state="completed", diagnostic=args.smoke, completed=list(results),
                                   frames=len(frames), frozen_weights=True))
    print(json.dumps(selection, indent=2), flush=True)
    print(f"Completed Grad-PU epoch 60. Best tested step={best}, "
          f"CD x1000={results[best]['CD_x1000']:.9f}. See {out / 'summary.csv'}", flush=True)


def main(args):
    out = args.output / "smoke" if args.smoke else args.output
    out.mkdir(parents=True, exist_ok=True)
    with output_lock(out / "sweep.lock"):
        status = dict(state="loading", pid=os.getpid(), epoch=60, diagnostic=args.smoke)
        print(f"Grad-PU sweep start: {time.strftime('%Y-%m-%d %H:%M:%S')}, pid={os.getpid()}", flush=True)
        try:
            run(args, out, status)
        except BaseException as exc:
            # A failed preflight of a different run must leave a completed run intact.
            if status["state"] == "running" or not (out / "status.json").exists():
                status.update(state="failed", error=repr(exc))
                save(out / "status.json", status)
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ARCHIVE / "checkpoints/epoch_060.pth")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "fluid_resampling/processed" / VAL)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--smoke", action="store_true", help="Test the workflow with three validation frames")
    try:
        main(parser.parse_args())
    except BlockingIOError:
        raise SystemExit("A Grad-PU sweep is already using this output directory.")
