"""Freeze one scratch L3 checkpoint from validation, then run the unified test once."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from project import METRICS, ROOT
from fluid7_train import START_HASH, fixed_record
from fluid8_l3_validate import RUNS, candidates, selection
from fluid8_l3_train import EPOCHS, OUTPUT, PROCESSED, SMOKE_EPOCHS
from frame import merge_frame, patch_candidates
from network import point_ops
from network.PUCRN import CRNet
from fluid_test_common import sample_seed
from retrain_common import read_json, sha256, write_json
from sample_train_val import output_lock, read_csv, require


def choose(summary, epochs, frames):
    """Apply the existing v1 guardrails first. Keep the fallback explicitly exploratory."""
    eligible = [r for r in summary if r["model"].startswith("L3-scratch-") and r["model"].endswith("-half")]
    require(sorted(r["checkpoint_epoch"] for r in eligible) == epochs
            and all(r["model"] == f"L3-scratch-e{r['checkpoint_epoch']:02d}-half" and r["n_frames"] == frames
                    and (r["MCFE"] is None or np.isfinite(r["MCFE"])) for r in eligible),
            "Incomplete validation ranking")
    choices = selection(summary, epochs)
    arm = choices["L3-scratch"]
    winner = arm["best_passing_v1_filter"] or arm["lowest_valid_mcfe"]
    require(winner, "No L3 checkpoint with valid MCFE on every validation frame")
    reason = ("passed_v1_filter" if arm["best_passing_v1_filter"] else
              "supplementary_no_passing_epoch" if choices["reference"] else "supplementary_no_v1_reference")
    return next(r for r in eligible if r["model"] == winner), choices, reason


def freeze(args, out):
    args.epochs = [SMOKE_EPOCHS] if args.smoke else list(range(10, EPOCHS + 1, 10))
    paths, cfg = candidates(args)
    val = args.output / ("validation-" + "-".join(map(str, args.epochs)))
    status, protocol = read_json(val / "status.json"), read_json(val / "protocol.json")
    count = 1 if args.smoke else 810
    manifest = args.processed / "val_full_boundary_2048_8192_v1/sample_manifest.csv"
    require(status["state"] == "completed" and status["frames"] == protocol["frames"] == count
            and protocol["split"] == "val" and protocol["diagnostic"] == status["diagnostic"] == args.smoke
            and protocol["candidates"] == args.epochs and protocol["manifest_sha256"] == sha256(manifest),
            "Incomplete or incompatible L3 validation")
    for source, expected in protocol["metric_source"].items():
        require(sha256(ROOT / source) == expected, f"Source changed since validation: {source}")
    row, choices, reason = choose(read_json(val / "diagnostics.json"), args.epochs, count)
    if not args.smoke:
        archived = read_json(val / "selection.json")
        require(all(archived[key] == value for key, value in choices.items()), "Validation selection mismatch")
    name = row["model"]
    source = paths[name.removesuffix("-half")]
    digest = protocol["checkpoints"][name]
    require(sha256(source) == digest, "Selected checkpoint differs from validation")
    plan = dict(model=name, epoch=row["checkpoint_epoch"], diagnostic=args.smoke, reason=reason,
                selection="minimum_validation_MCFE_with_v1_filter" if reason == "passed_v1_filter"
                          else "minimum_validation_MCFE_supplementary",
                validation_choices=choices, validation_MCFE=row["MCFE"], validation_frames=count,
                validation_protocol_sha256=sha256(val / "protocol.json"), checkpoint_sha256=digest,
                source=source.name, merge="anchored + half", split="val")
    fixed_record(out / "selection.json", plan)
    checkpoint = out / "best.pth"
    if not checkpoint.exists():
        temp = out / "best.pth.tmp"
        shutil.copyfile(source, temp)
        require(sha256(temp) == digest, "Checkpoint changed during selection")
        temp.replace(checkpoint)
    require(sha256(checkpoint) == digest, "Test weights changed")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(saved["config"] == cfg and saved["epoch"] == plan["epoch"], "Wrong L3 run or epoch")
    print(f"Frozen {name} | {reason} | validation MCFE={row['MCFE']:.8f}", flush=True)
    return plan, saved


def prediction_path(folder, row):
    return folder / "predictions" / row["sequence_id"] / f"fluid_mesh_{int(row['frame_id']):04d}.npz"


@torch.inference_mode()
def predict(net, data, row, folder, digest):
    src, dest = data / row["input_path"], prediction_path(folder, row)
    seed = sample_seed(row["sequence_id"], int(row["frame_id"]))
    fingerprint = sha256(src)
    obs = np.loadtxt(src, dtype=np.float32)
    xyz = dest.with_suffix(".xyz")
    if dest.exists():
        with np.load(dest, allow_pickle=False) as cache:
            points = cache["prediction"]
            require(str(cache["checkpoint_sha256"]) == digest and str(cache["input_sha256"]) == fingerprint
                    and int(cache["seed"]) == seed and np.array_equal(points, np.loadtxt(xyz, dtype=np.float32)),
                    f"Stale prediction: {dest}")
    else:
        torch.manual_seed(seed)
        cloud = merge_frame(obs, patch_candidates(net, obs), "anchored")
        clipped = np.clip(cloud, obs.min(0), obs.max(0))
        points = clipped + np.float32(.5) * (cloud - clipped)
    require(points.shape == (8192, 3) and points.dtype == np.float32 and np.isfinite(points).all()
            and np.array_equal(points[:2048], obs) and fingerprint == sha256(src), f"Bad prediction: {dest}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(".partial.npz")
        np.savez_compressed(partial, prediction=points, seed=seed, input_sha256=fingerprint,
                            checkpoint_sha256=digest)
        np.savetxt(xyz, points, fmt="%.9g")
        partial.replace(dest)


def controls(rows, manifest_hash):
    """Use only matching archived predictions. Never train or select on the test set."""
    available = {}
    for name, parent, digest in (
        ("PUCRN-Fluid-v1-half", "fluid6-v1-boundary-confidence-test", START_HASH),
        ("PSCU", "20261209_fluid_added_three_best", "16f71bc432ee3a260d5f3f29993d6f296a9c76474fbd1de72a96833b973b4b9d"),
    ):
        folder = RUNS / parent / name
        if (folder / "status.json").is_file() and (folder / "provenance.json").is_file():
            state, meta = read_json(folder / "status.json"), read_json(folder / "provenance.json")
            if (state["state"] == "completed" and state["completed"] == state["expected"] == len(rows)
                    and not state["diagnostic"] and meta["manifest_sha256"] == manifest_hash
                    and meta["checkpoint_sha256"] == digest and meta["model"] == name
                    and all(prediction_path(folder, row).with_suffix(ext).is_file()
                            for row in rows for ext in (".xyz", ".npz"))):
                available[name] = str(folder)
                continue
        print(f"Optional test control unavailable: {name}", flush=True)
    return available


def run(args, out):
    plan, saved = freeze(args, out)
    # A smoke run is isolated and can only read validation frames.
    split = "val" if args.smoke else "test"
    data = args.processed / f"{split}_full_boundary_2048_8192_v1"
    manifest = data / "sample_manifest.csv"
    rows = read_csv(manifest)
    keys = {(r["sequence_id"], int(r["frame_id"])) for r in rows}
    ids = {seq for seq, _ in keys}
    require(len(rows) == len(keys) == (810 if args.smoke else 732) and len(ids) == 10
            and all(r["split"] == split and r["status"] == "success" for r in rows), f"Bad {split} manifest")
    if args.smoke:
        rows = rows[:1]
    else:
        patches = args.processed / "training_patches_256_1024_v1/manifest.json"
        require(sha256(patches) == saved["config"]["patch_manifest_sha256"], "Different training split")
        splits = read_json(patches)
        require(ids.isdisjoint(r["sequence_id"] for part in ("train", "val") for r in splits[part]["frames"]),
                "Test sequences overlap training or validation")

    name = plan["model"]
    folder = out / name
    folder.mkdir(exist_ok=True)
    checkpoint = out / "best.pth"
    provenance = dict(plan, split=split, manifest_sha256=sha256(manifest), checkpoint=str(checkpoint),
                      checkpoint_kind="best", inference_script_sha256=sha256(__file__),
                      device=torch.cuda.get_device_name(0), torch=str(torch.__version__),
                      backend="reference", seed_policy="sample_seed(sequence, frame)")
    fixed_record(folder / "provenance.json", provenance)
    point_ops._cuda_ops = None
    net = CRNet("consensus").cuda()
    net.load_state_dict(saved["model"], strict=True)
    net.eval().requires_grad_(False)
    state = dict(model=name, state="running", diagnostic=args.smoke, expected=len(rows), completed=0,
                 checkpoint_selection="best.pth")
    for i, row in enumerate(rows, 1):
        predict(net, data, row, folder, plan["checkpoint_sha256"])
        if i == 1 or i % 20 == 0 or i == len(rows):
            state["completed"] = i
            write_json(folder / "status.json", state)
            print(f"[{split}] {name} inference {i}/{len(rows)}", flush=True)
    require(sha256(checkpoint) == plan["checkpoint_sha256"] and all(
        torch.equal(t.cpu(), saved["model"][k]) for k, t in net.state_dict().items()), "L3 weights changed")
    state.update(state="completed", frozen_state_unchanged=True, checkpoint_unchanged=True)
    write_json(folder / "status.json", state)

    source_file = out / "prediction_sources.json"
    if not source_file.exists():
        sources = {name: str(folder)}
        if not args.smoke:
            sources.update(controls(rows, provenance["manifest_sha256"]))
        write_json(source_file, sources)
    sources = read_json(source_file)
    require(sources.get(name) == str(folder), "Incompatible evaluation sources")
    print("Unified evaluation:", list(sources), flush=True)
    metrics = out / "metrics"
    cmd = [sys.executable, "-B", "-u", str(METRICS / "unified_metrics.py"), "--data", str(data),
           "--split", split, "--sources", str(source_file), "--output", str(metrics), "--workers", str(args.workers)]
    if args.smoke:
        cmd.extend(["--limit", "1"])
    subprocess.run(cmd, check=True)
    scores = {r["model"]: r for r in read_json(metrics / "summary.json")}
    require(set(scores) == set(sources) and scores[name]["n_frames"] == len(rows)
            and scores[name]["checkpoint_epoch"] == plan["epoch"]
            and read_json(metrics / "status.json")["all_prediction_and_input_hashes_verified"],
            "Incomplete metric results")
    write_json(out / "status.json", dict(state="completed", split=split, diagnostic=args.smoke,
                                         selection=plan, metrics=scores))
    print(f"L3 complete: {metrics / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="One validation frame, no test data")
    args = parser.parse_args()
    require(args.workers >= 1, "Expected positive worker count")
    args.output = args.output.resolve()
    if args.smoke:
        args.output = args.output / "smoke"
    out = args.output / ("val_preview" if args.smoke else "test")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with output_lock(out / "evaluation.lock"):
        run(args, out)
