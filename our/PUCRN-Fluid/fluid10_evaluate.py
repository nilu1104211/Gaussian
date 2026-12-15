"""Freeze the validation winner for a B/C/D budget and run the same anchored Half test as G1/G2."""
import shutil
import subprocess
import sys

import torch

from project import METRICS, ROOT, HERE
from fluid7_train import fixed_record
from fluid8_l3_evaluate import controls, predict
from fluid9_evaluate import choose
from fluid10_direction import build_net
from fluid10_validate import candidates, options
from retrain_common import read_json, sha256, write_json
from sample_train_val import output_lock, read_csv, require


def freeze(args):
    """Select from this budget's validation record before accessing any test samples."""
    paths, cfg = candidates(args, controls=False)
    val, out = args.validation, args.evaluation
    status, protocol = read_json(val/"status.json"), read_json(val/"protocol.json")
    count = 1 if args.smoke else 810
    manifest = args.processed / "val_full_boundary_2048_8192_v1/sample_manifest.csv"
    require(status["state"] == "completed" and status["frames"] == protocol["frames"] == count
            and protocol["split"] == "val" and protocol["diagnostic"] == status["diagnostic"] == args.smoke
            and status["direction"] == protocol["direction"] == args.direction
            and status["budget"] == args.epochs[-1] and protocol["candidates"] == args.epochs
            and protocol["manifest_sha256"] == sha256(manifest)
            and status["protocol_sha256"] == sha256(val/"protocol.json")
            and status["diagnostics_sha256"] == sha256(val/"diagnostics.json"),
            "Incomplete or incompatible B/C/D validation")
    for source, expected in protocol["metric_source"].items():
        require(sha256(ROOT/source) == expected, f"Source changed since validation: {source}")
    row, choices, reason = choose(read_json(val/"diagnostics.json"), args.epochs, count, args.direction)
    if not args.smoke:
        archived = read_json(val/"selection.json")
        require(all(archived[key] == value for key, value in choices.items()), "Validation selection mismatch")
    name = row["model"]
    source = paths[name.removesuffix("-half")]
    digest = protocol["checkpoints"][name]
    require(sha256(source) == digest, "Selected checkpoint differs from validation")
    plan = dict(model=name, epoch=row["checkpoint_epoch"], diagnostic=args.smoke, reason=reason,
                direction=args.direction, budget=args.epochs[-1],
                selection="minimum_validation_MCFE_with_v1_filter" if reason == "passed_v1_filter"
                          else "minimum_validation_MCFE_supplementary",
                validation_choices=choices, validation_MCFE=row["MCFE"], validation_frames=count,
                validation_protocol_sha256=status["protocol_sha256"], checkpoint_sha256=digest,
                source=source.name, merge="anchored + half", split="val")
    fixed_record(out/"selection.json", plan)
    checkpoint = out/"best.pth"
    if not checkpoint.exists():
        temp = out/"best.pth.tmp"
        shutil.copyfile(source, temp)
        require(sha256(temp) == digest, "Checkpoint changed during selection")
        temp.replace(checkpoint)
    require(sha256(checkpoint) == digest, "Test weights changed")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(saved["config"] == cfg and saved["epoch"] == plan["epoch"], "Wrong B/C/D run or epoch")
    print(f"Frozen {name} | {reason} | validation MCFE={row['MCFE']:.8f}", flush=True)
    return plan, saved


def samples(args):
    # A smoke run can only read validation frames.
    split = "val" if args.smoke else "test"
    data = args.processed / f"{split}_full_boundary_2048_8192_v1"
    manifest = data/"sample_manifest.csv"
    rows = read_csv(manifest)
    keys = {(r["sequence_id"], int(r["frame_id"])) for r in rows}
    ids = {seq for seq, _ in keys}
    require(len(rows) == len(keys) == (810 if args.smoke else 732) and len(ids) == 10
            and all(r["split"] == split and r["status"] == "success" for r in rows), f"Bad {split} manifest")
    if args.smoke:
        rows = rows[:1]
    else:
        splits = read_json(args.processed / "training_patches_256_1024_v1/manifest.json")
        require(ids.isdisjoint(r["sequence_id"] for part in ("train", "val") for r in splits[part]["frames"]),
                "Test sequences overlap training or validation")
    return split, data, rows, sha256(manifest)


def run(args):
    out = args.evaluation
    plan, saved = freeze(args)
    split, data, rows, manifest_hash = samples(args)
    name = plan["model"]
    folder = out / name
    folder.mkdir(exist_ok=True)
    checkpoint = out/"best.pth"
    device = torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"
    provenance = dict(plan, split=split, manifest_sha256=manifest_hash, checkpoint=str(checkpoint),
                      checkpoint_kind="best", inference_script_sha256=sha256(__file__),
                      l3_predict_sha256=sha256(HERE/"fluid8_l3_evaluate.py"),
                      ranking_sha256=sha256(HERE/"fluid9_evaluate.py"),
                      device=device, torch=str(torch.__version__),
                      backend="reference", seed_policy="sample_seed(sequence, frame)")
    fixed_record(folder/"provenance.json", provenance)
    net = build_net(args.direction).to(args.device)
    net.load_state_dict(saved["model"], strict=True)
    net.eval().requires_grad_(False)
    state = dict(model=name, state="running", diagnostic=args.smoke, expected=len(rows), completed=0,
                 checkpoint_selection="best.pth")
    for i, row in enumerate(rows, 1):
        predict(net, data, row, folder, plan["checkpoint_sha256"])
        if i == 1 or i % 20 == 0 or i == len(rows):
            state["completed"] = i
            write_json(folder/"status.json", state)
            print(f"[{split}] {name} inference {i}/{len(rows)}", flush=True)
    require(sha256(checkpoint) == plan["checkpoint_sha256"] and all(
        torch.equal(t.cpu(), saved["model"][k]) for k, t in net.state_dict().items()), "B/C/D weights changed")
    state.update(state="completed", frozen_state_unchanged=True, checkpoint_unchanged=True)
    write_json(folder/"status.json", state)

    source_file = out/"prediction_sources.json"
    if not source_file.exists():
        sources = {name: str(folder)}
        if not args.smoke:
            sources.update(controls(rows, manifest_hash))
        write_json(source_file, sources)
    sources = read_json(source_file)
    require(sources.get(name) == str(folder), "Incompatible evaluation sources")
    print("Unified evaluation:", list(sources), flush=True)
    metrics = out/"metrics"
    cmd = [sys.executable, "-B", "-u", str(METRICS/"unified_metrics.py"), "--data", str(data),
           "--split", split, "--sources", str(source_file), "--output", str(metrics), "--workers", str(args.workers)]
    if args.smoke:
        cmd.extend(["--limit", "1"])
    subprocess.run(cmd, check=True)
    scores = {r["model"]: r for r in read_json(metrics/"summary.json")}
    status = read_json(metrics/"status.json")
    require(set(scores) == set(sources) and scores[name]["n_frames"] == len(rows)
            and scores[name]["checkpoint_epoch"] == plan["epoch"] and status["state"] == "completed"
            and status["completed"] == status["expected"] == len(rows) and status["diagnostic"] == args.smoke
            and status["all_prediction_and_input_hashes_verified"], "Incomplete metric results")
    write_json(out/"status.json", dict(state="completed", split=split, diagnostic=args.smoke,
               selection=plan, metrics=scores))
    print(f"{args.direction} complete: {metrics / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    args = options(__doc__, workers=4)
    args.evaluation.mkdir(parents=True, exist_ok=True)
    with output_lock(args.evaluation/"evaluation.lock"):
        run(args)
