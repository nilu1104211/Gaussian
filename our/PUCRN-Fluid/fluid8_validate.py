"""Validate scratch v1 L4/L5 checkpoints with shared anchors, before and after half."""
import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from project import ROOT, METRICS, HERE, COMPARE
from fluid7_train import START, START_HASH, fixed_record
from fluid7_validate import score_one
from fluid8_train import ARMS, BETA, EPOCHS, OUTPUT, PROCESSED
from frame import merge_frame, patch_candidates
from network.PUCRN import CRNet
from network import point_ops
from fluid_test_common import sample_seed
from retrain_common import sha256, read_json, write_json
from sample_train_val import output_lock, read_csv
import unified_metrics as metrics


def candidates(args):
    paths, configs = {}, {}
    # The archived v1 is optional, and is only ever used in evaluation.
    if START.is_file() and sha256(START) == START_HASH:
        paths["v1-e100"] = START
    else:
        print("Archived v1 unavailable or changed. Comparing L4 and L5 without a baseline.", flush=True)
    for arm in ARMS:
        folder = args.output / arm
        cfg = read_json(folder/"config.json")
        if (cfg["arm"] != arm or cfg["variant"] != "consensus" or cfg["initialization"] != "random"
                or cfg["diagnostic"] != args.smoke or cfg["epochs"] != (1 if args.smoke else EPOCHS)
                or cfg["smooth_l1_beta"] != BETA[arm]):
            raise ValueError(f"Unexpected configuration for {arm}")
        configs[arm] = cfg
        for epoch in args.epochs:
            paths[f"{arm}-e{epoch:02d}"] = folder/f"epoch_{epoch:02d}.pth"
    def shared(cfg):
        return {k: v for k, v in cfg.items() if k not in ("arm", "smooth_l1_beta")}
    if shared(configs["L4"]) != shared(configs["L5"]):
        raise ValueError("L4/L5 must match in initialization, training conditions and data")
    return paths, configs


def selection(summary, epoch_ids):
    """Rank validation checkpoints only. Any v1 comparison is to fixed epoch 100."""
    by_name = {row["model"]: row for row in summary}
    baseline = by_name.get("v1-e100-half")
    output = {"reference": baseline["model"] if baseline else None}
    for arm in ARMS:
        valid, eligible = [], []
        for epoch in epoch_ids:
            name = f"{arm}-e{epoch:02d}-half"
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
        output[arm] = dict(lowest_valid_mcfe=min(valid)[2] if valid else None,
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
    paths, configs = candidates(args)
    nets, hashes, epochs = {}, {}, {}
    point_ops._cuda_ops = None
    for label, path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        epoch = saved["epoch"]
        if label == "v1-e100":
            if epoch != 100 or saved["config"]["variant"] != "consensus":
                raise ValueError("Invalid archived v1 reference")
        else:
            arm = label.split("-")[0]
            if label != f"{arm}-e{epoch:02d}" or saved["config"] != configs[arm]:
                raise ValueError(f"Wrong candidate checkpoint for {label}")
        net = CRNet("consensus").to(args.device)
        net.load_state_dict(saved["model"])
        nets[label] = net.eval().requires_grad_(False)
        digest = sha256(path)
        for mode in ("anchored","half"):
            name = f"{label}-{mode}"
            hashes[name], epochs[name] = digest, epoch
    sources = [Path(__file__), HERE/"fluid7_validate.py", HERE/"frame.py", METRICS/"unified_metrics.py",
               METRICS/"evaluate_main_metrics.py", METRICS/"geometry_metrics.py",
               COMPARE/"evaluate_pugaussian_protocol.py", COMPARE/"phys_liquid_validation/thickness_geometry.py",
               *sorted((HERE/"network").glob("*.py"))]
    protocol = dict(split="val", frames=len(rows), diagnostic=args.smoke, device=args.device,
                    manifest_sha256=sha256(data/"sample_manifest.csv"), checkpoints=hashes,
                    metric_source={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
                    candidates=args.epochs, primary="anchored + half, fixed v1 epoch-100 reference when available",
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
            if index % 10 == 0:
                print(f"Validation frames submitted: {index}/{len(rows)}", flush=True)
        while pending:
            pending = retire(pending)
    results = [read_json(out/"frames"/r["sequence_id"]/f"{int(r['frame_id']):04d}.json") for r in rows]
    summary = metrics.summarize(results, list(hashes), epochs, out)
    if not args.smoke:
        choices = selection(summary, args.epochs)
        write_json(out/"selection.json", choices)
        print("Validation selection", choices, flush=True)
    print(f"Validation summary: {out / 'summary.csv'}", flush=True)
    write_json(out/"status.json", dict(state="completed", frames=len(results), diagnostic=args.smoke))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", type=Path, default=PROCESSED)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--epochs", type=int, nargs="+", default=list(range(10, EPOCHS+1, 10)))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.workers < 1 or any(n < 1 or n > EPOCHS for n in args.epochs):
        p.error("Positive worker count and candidate epochs 1..100 required")
    args.epochs = sorted(set(args.epochs))
    if args.smoke:
        args.output, args.epochs = args.output/"smoke", [1]
    out = args.output / ("validation-" + "-".join(map(str, args.epochs)))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with output_lock(out/"validation.lock"):
        run(args, out)
