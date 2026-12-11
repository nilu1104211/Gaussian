"""Compare frozen v1 and all fluid7 candidates on the same validation anchors and probes."""
import argparse
import hashlib
import json
import multiprocessing
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from project import ROOT, METRICS, HERE, COMPARE
from fluid7_train import ARMS, START, START_HASH, OUTPUT, fixed_record
from frame import merge_frame, patch_candidates
from network.PUCRN import CRNet
from network import point_ops
from fluid_test_common import sample_seed
from retrain_common import sha256, read_json, write_json
from sample_train_val import output_lock, read_csv
import unified_metrics as metrics


def score_one(data, out, row, cfg, stamp, hashes, points):
    seq, frame = row["sequence_id"], int(row["frame_id"])
    infile_hash = sha256(data/row["input_path"])
    # The existing evaluator verifies both prediction formats. Materialize only
    # the current frame per worker, then keep its metrics for restart and analysis.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        scratch = Path(tmp)
        folders = {}
        for name, cloud in points.items():
            folders[name] = scratch/name
            folder = folders[name]/"predictions"/seq
            folder.mkdir(parents=True)
            path = folder/f"fluid_mesh_{frame:04d}.npz"
            np.savez(path, prediction=cloud, seed=sample_seed(seq, frame),
                     input_sha256=infile_hash, checkpoint_sha256=hashes[name])
            np.savetxt(path.with_suffix(".xyz"), cloud, fmt="%.9g")
        result = metrics.evaluate_frame((data, folders, scratch/"metrics", row, cfg, stamp, hashes))
        curves_file = scratch/"metrics/fluid_geometry/curvature"/seq/f"{frame:04d}.npz"
        with np.load(curves_file, allow_pickle=False) as curves:
            gt, common = curves["gt_curvature"], curves["common"]
            high = np.zeros_like(common)
            if common.any():
                ids = np.flatnonzero(common)
                high[ids[np.argsort(gt[0, ids])[-max(1, int(np.ceil(.2 * len(ids)))):]]] = True
            for name in points:
                case = result["scores"][name]
                values = curves[name]
                case["own_valid_fraction"] = float((np.isfinite(gt) & np.isfinite(values)).all(0).mean())
                for label, mask in (("high", high), ("lower", common & ~high)):
                    error = values[0, mask] - gt[0, mask]
                    case[label+"_3h_bias"] = float(error.mean()) if len(error) else None
                    case[label+"_3h_MAE"] = float(np.abs(error).mean()) if len(error) else None
    write_json(out/"frames"/seq/f"{frame:04d}.json", result)


def selection(summary, epoch_ids):
    by_name = {row["model"]:row for row in summary}
    choices = {}
    for arm in ARMS[1:]:
        eligible = []
        for epoch in epoch_ids:
            name = f"{arm}-e{epoch:02d}-half"
            row = by_name[name]
            control = by_name[f"L0-e{epoch:02d}-half"]
            if (row["MCFE"] is not None and control["MCFE"] is not None
                    and row["MCFE"] < control["MCFE"] and row["MCFE_valid_frames"] == row["n_frames"]
                    and row["CD_x1000"] <= 1.01 * control["CD_x1000"]
                    and row["extent_RMSE_percent"] <= control["extent_RMSE_percent"]
                    and row["bilateral_recovery_percent"] is not None
                    and control["bilateral_recovery_percent"] is not None
                    and row["bilateral_recovery_percent"] >= control["bilateral_recovery_percent"]):
                eligible.append((row["MCFE"], name))
        choices[arm] = min(eligible)[1] if eligible else None
    return choices


def run(args, out):
    data = args.processed/"val_full_boundary_2048_8192_v1"
    rows = sorted(read_csv(data/"sample_manifest.csv"), key=lambda r:(r["sequence_id"], int(r["frame_id"])))
    keys = {(r["sequence_id"], int(r["frame_id"])) for r in rows}
    if (len(keys) != len(rows) or not rows or
            not all(r["split"] == "val" and r["status"] == "success" for r in rows)):
        raise ValueError("Invalid validation samples")
    if not args.smoke and (len(rows) != 810 or len({s for s, _ in keys}) != 10):
        raise ValueError("Full validation requires 810 frames in 10 sequences")
    configs = metrics.fluid.sequence_configuration(data, rows)
    if args.smoke:
        rows = rows[:1]
    if sha256(START) != START_HASH:
        raise ValueError("Frozen v1 checkpoint changed")
    paths = {"v1-e100":START}
    configurations = {}
    for arm in ARMS:
        last = torch.load(args.output/arm/"last.pth", map_location="cpu", weights_only=False)
        if (last["epoch"] != (1 if args.smoke else 20) or last["config"]["arm"] != arm
                or last["config"]["diagnostic"] != args.smoke):
            raise ValueError(f"Incomplete fluid7 run: {arm}")
        configurations[arm] = last["config"]
        if any(value != configurations["L0"].get(key) for key, value in last["config"].items() if key != "arm"):
            raise ValueError(f"Training conditions differ for {arm} and L0")
        del last
        for epoch in args.epochs:
            paths[f"{arm}-e{epoch:02d}"] = args.output/arm/f"epoch_{epoch:02d}.pth"
    nets, hashes, epochs = {}, {}, {}
    point_ops._cuda_ops = None
    for label, path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        epoch = saved["epoch"]
        if label != "v1-e100" and (label != f"{saved['config']['arm']}-e{epoch:02d}"
                                  or saved["config"]["initial_sha256"] != START_HASH
                                  or saved["config"] != configurations[label.split("-")[0]]):
            raise ValueError(f"Wrong candidate weight: {path}")
        net = CRNet("consensus").to(args.device)
        net.load_state_dict(saved["model"])
        nets[label] = net.eval().requires_grad_(False)
        digest = sha256(path)
        for mode in ("anchored","half"):
            name = f"{label}-{mode}"
            hashes[name], epochs[name] = digest, epoch
    sources = [Path(__file__), HERE/"frame.py", METRICS/"unified_metrics.py",
               METRICS/"evaluate_main_metrics.py", METRICS/"geometry_metrics.py",
               COMPARE/"evaluate_pugaussian_protocol.py", COMPARE/"phys_liquid_validation/thickness_geometry.py",
               *sorted((HERE/"network").glob("*.py"))]
    protocol = dict(split="val", frames=len(rows), diagnostic=args.smoke, device=args.device,
                    manifest_sha256=sha256(data/"sample_manifest.csv"), checkpoints=hashes,
                    metric_source={p.relative_to(ROOT).as_posix():sha256(p) for p in sources},
                    candidates=args.epochs, primary="anchored + half, versus same-epoch L0 + half",
                    selection="minimum MCFE among candidates improving L0 MCFE, all frames valid, "
                              "CD <= 1.01 * L0 CD, extent <= L0, bilateral recovery >= L0")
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
            pending.add(pool.submit(score_one, data, out, row, configs[seq], stamp, hashes, points))
            if len(pending) >= args.workers:
                pending = retire(pending)
            if index % 10 == 0:
                print(f"Validation frames submitted: {index}/{len(rows)}", flush=True)
        while pending:
            pending = retire(pending)
    results = [read_json(out/"frames"/r["sequence_id"]/f"{int(r['frame_id']):04d}.json") for r in rows]
    summary = metrics.summarize(results, list(hashes), epochs, out)
    if not args.smoke:
        write_json(out/"selection.json", selection(summary, args.epochs))
    write_json(out/"status.json", dict(state="completed", frames=len(results), diagnostic=args.smoke))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--processed", type=Path, default=Path("/home/zk/fluid_resampling/processed"))
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--epochs", type=int, nargs="+", default=[10,20], help="Fine-tuning epochs to compare")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.workers < 1 or any(n < 1 or n > 20 for n in args.epochs):
        p.error("Positive worker count and candidate epochs 1..20 required")
    args.epochs = sorted(set(args.epochs))
    if args.smoke:
        args.output, args.epochs = args.output/"smoke", [1]
    out = args.output / ("validation-" + "-".join(map(str,args.epochs)))
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with output_lock(out/"validation.lock"):
        run(args, out)
