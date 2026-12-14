"""Full-frame validation of a single G1/G2 scratch run with L3 controls and ranking."""
import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from project import ROOT, METRICS, HERE, COMPARE
from fluid7_train import fixed_record
from fluid7_validate import score_one
from fluid9_train import EPOCHS, OUTPUT, PROCESSED, SMOKE_EPOCHS
from fluid8_l3_validate import REFERENCES
from fluid9_direction import DESCRIPTION, build_net
from frame import merge_frame, patch_candidates
from network.PUCRN import CRNet
from network import point_ops
from fluid_test_common import sample_seed
from retrain_common import sha256, read_json, write_json
from sample_train_val import output_lock, read_csv, write_csv
import unified_metrics as metrics


def candidates(args):
    folder = args.output / "train"
    cfg = read_json(folder/"config.json")
    status = read_json(folder/"status.json")
    expected = SMOKE_EPOCHS if args.smoke else EPOCHS
    if (cfg.get("direction") != args.direction
            or any(cfg.get(k) != v for k, v in DESCRIPTION[args.direction].items())
            or cfg["arm"] != "L3" or cfg["variant"] != "consensus" or cfg["fit_center"] != "GT_anchor"
            or cfg["initialization"] != "random" or cfg["diagnostic"] != args.smoke
            or cfg["epochs"] != expected or cfg["smooth_l1_beta"] != 1.0
            or status["state"] != "completed" or status["epoch"] != expected
            or status["initial_model_sha256"] != cfg["initial_model_sha256"]):
        raise ValueError("Expected completed G1/G2 scratch training")
    for source, expected_hash in cfg["sources"].items():
        if sha256(ROOT / source) != expected_hash:
            raise ValueError(f"Training code changed: {source}")
    paths = {}
    for name, (file, digest) in REFERENCES.items():
        if file.is_file() and sha256(file) == digest:
            paths[name] = file
        else:
            print(f"Skipping missing or changed control {name}: {file}", flush=True)
    for epoch in args.epochs:
        paths[f"{args.direction}-scratch-e{epoch:02d}"] = folder/f"epoch_{epoch:02d}.pth"
    return paths, cfg


def selection(summary, epoch_ids, direction):
    """Rank validation checkpoints only. Any v1 comparison is to fixed epoch 100."""
    by_name = {row["model"]: row for row in summary}
    baseline = by_name.get("v1-e100-half")
    output = {"reference": baseline["model"] if baseline else None}
    valid, eligible = [], []
    for epoch in epoch_ids:
        name = f"{direction}-scratch-e{epoch:02d}-half"
        row = by_name[name]
        if row["MCFE"] is None or row["MCFE_valid_frames"] != row["n_frames"]:
            continue
        valid.append((row["MCFE"], epoch, name))
        if (baseline and baseline["MCFE"] is not None
                and baseline["MCFE_valid_frames"] == baseline["n_frames"]
                and row["MCFE"] < baseline["MCFE"]
                and row["CD_x1000"] <= 1.01 * baseline["CD_x1000"]
                and row["extent_RMSE_percent"] <= baseline["extent_RMSE_percent"]
                and row["bilateral_recovery_percent"] is not None
                and baseline["bilateral_recovery_percent"] is not None
                and row["bilateral_recovery_percent"] >= baseline["bilateral_recovery_percent"]):
            eligible.append(valid[-1])
    output[f"{direction}-scratch"] = dict(lowest_valid_mcfe=min(valid)[2] if valid else None,
                       best_passing_v1_filter=min(eligible)[2] if eligible else None)
    return output


def run(args, out):
    data = args.processed/"val_full_boundary_2048_8192_v1"
    rows = sorted(read_csv(data/"sample_manifest.csv"), key=lambda r:(r["sequence_id"], int(r["frame_id"])))
    keys = {(r["sequence_id"], int(r["frame_id"])) for r in rows}
    if (len(keys) != len(rows) or not rows or
            not all(r["split"] == "val" and r["status"] == "success" for r in rows)):
        raise ValueError("Invalid validation samples")
    if not args.smoke and (len(rows) != 810 or len({s for s, _ in keys}) != 10):
        raise ValueError("Full validation requires 810 frames in 10 sequences")
    sequence_configs = metrics.fluid.sequence_configuration(data, rows)
    if args.smoke:
        rows = rows[:1]
    paths, config = candidates(args)
    print("Validation models:", list(paths), flush=True)
    nets, hashes, epochs = {}, {}, {}
    point_ops._cuda_ops = None
    for label, path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        epoch = saved["epoch"]
        if saved["config"]["variant"] != "consensus" or epoch != int(label.rsplit("-e", 1)[1]):
            raise ValueError(f"Wrong candidate checkpoint for {label}")
        if label not in REFERENCES and saved["config"] != config:
            raise ValueError(f"Unrelated training run for {label}")
        net = (CRNet("consensus") if label in REFERENCES else build_net(args.direction)).to(args.device)
        net.load_state_dict(saved["model"])
        nets[label] = net.eval().requires_grad_(False)
        digest = sha256(path)
        for mode in ("anchored","half"):
            name = f"{label}-{mode}"
            hashes[name], epochs[name] = digest, epoch
    sources = [Path(__file__).resolve(), HERE/"fluid9_direction.py", HERE/"fluid8_l3_validate.py", METRICS/"fluid_test_common.py", HERE/"fluid7_validate.py", HERE/"frame.py", METRICS/"unified_metrics.py",
               METRICS/"evaluate_main_metrics.py", METRICS/"geometry_metrics.py",
               COMPARE/"evaluate_pugaussian_protocol.py", COMPARE/"phys_liquid_validation/thickness_geometry.py",
               *sorted((HERE/"network").glob("*.py"))]
    protocol = dict(split="val", frames=len(rows), diagnostic=args.smoke, device=args.device,
                    manifest_sha256=sha256(data/"sample_manifest.csv"), checkpoints=hashes,
                    metric_source={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
                    candidates=args.epochs, controls=[k for k in paths if k in REFERENCES],
                    missing_controls=[k for k in REFERENCES if k not in paths],
                    primary=f"{args.direction} scratch, anchored + half, fixed v1 epoch-100 reference when available",
                    selection="minimum valid MCFE plus a separate filter vs frozen v1: better MCFE, all frames valid, "
                              "CD <= 1.01 * v1 CD, extent <= v1, bilateral recovery >= v1")
    fixed_record(out/"protocol.json", protocol)
    stamp = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    def retire(pending):
        done, rest = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            future.result()
        return rest
    pending = set()
    started, completed = time.monotonic(), 0
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool, torch.inference_mode():
        for index, row in enumerate(rows, 1):
            seq, frame = row["sequence_id"], int(row["frame_id"])
            record = out/"frames"/seq/f"{frame:04d}.json"
            if record.exists():
                cached = read_json(record)
                fields = (("input_sha256","input_path"), ("bundle_sha256","bundle_path"),
                          ("mesh_sha256","reference_mesh_path"), ("gt_xyz_sha256","gt_path"))
                if (cached["protocol_sha256"] != stamp or set(cached["scores"]) != set(hashes)
                        or any(cached[k] != sha256(data/row[p]) for k,p in fields)):
                    raise ValueError(f"Stale cached validation frame: {record}")
                continue
            observed = np.loadtxt(data/row["input_path"], dtype=np.float32)
            points = {}
            for label, net in nets.items():
                torch.manual_seed(sample_seed(seq,frame))
                cloud = merge_frame(observed, patch_candidates(net,observed), "anchored")
                if cloud.shape != (8192,3) or not np.array_equal(observed,cloud[:2048]) or not np.isfinite(cloud).all():
                    raise ValueError(f"Invalid anchored prediction: {label}, {seq}, {frame}")
                clipped = np.clip(cloud, observed.min(0), observed.max(0))
                points[label+"-anchored"] = cloud
                points[label+"-half"] = clipped + np.float32(.5) * (cloud - clipped)
            pending.add(pool.submit(score_one, data, out, row, sequence_configs[seq], stamp, hashes, points))
            if len(pending) >= args.workers:
                pending = retire(pending)
            completed += 1
            if completed == 1 or index % 10 == 0:
                elapsed = time.monotonic() - started
                print(f"Validation frames submitted: {index}/{len(rows)}, "
                      f"{elapsed/completed:.2f}s/frame, ETA {elapsed/completed*(len(rows)-index)/60:.1f} min", flush=True)
        while pending:
            pending = retire(pending)
    results = [read_json(out/"frames"/r["sequence_id"]/f"{int(r['frame_id']):04d}.json") for r in rows]
    summary = metrics.summarize(results, list(hashes), epochs, out)
    fields = ("model", "checkpoint_epoch", "MCFE", "MCFE_3h", "MCFE_5h", "MCFE_8h", "CD_x1000",
              "HD_x1000", "P2F_x1000", "P2M_x1000", "extent_RMSE_percent", "thickness_error_percent",
              "thin_common_relative_MAE_percent", "bilateral_recovery_percent", "MCFE_valid_frames")
    write_csv(out/"half_comparison.csv", [{k: row[k] for k in fields} for row in summary
                                          if row["model"].endswith("-half")])
    if not args.smoke:
        choices = selection(summary, args.epochs, args.direction)
        choices["missing_controls"] = protocol["missing_controls"]
        write_json(out/"selection.json", choices)
        print("Validation selection", choices, flush=True)
    print(f"Validation results: {out / 'half_comparison.csv'}", flush=True)
    write_json(out/"status.json", dict(state="completed", frames=len(results), diagnostic=args.smoke))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--direction", required=True, choices=tuple(DESCRIPTION))
    p.add_argument("--processed", type=Path, default=PROCESSED)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Workers must be positive")
    args.epochs = list(range(10, EPOCHS + 1, 10))
    if args.smoke:
        args.output, args.epochs = args.output/"smoke", [SMOKE_EPOCHS]
    args.output = args.output.resolve() / args.direction
    out = args.output / ("validation-" + "-".join(map(str, args.epochs)))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with output_lock(out/"validation.lock"):
        run(args, out)
