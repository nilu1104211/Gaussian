"""Paired full-frame evaluation of CD, MCFE and extent, on validation or test."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from project import HERE, METRICS
from frame import merge_frame, patch_candidates
from network.PUCRN import CRNet
from network import point_ops
from evaluate import sequence_configuration
from geometry_metrics import curvature, read_obj
from infer_official import sample_seed
from retrain_common import sha256, write_json, read_json
from sample_train_val import output_lock, write_csv


def score_frame(bundle, mesh_path, outputs, config, seed):
    length = config["L"]
    origin = np.asarray(config["origin"])
    def normalized(points):
        return (points.astype(np.float64) * bundle["scale"] + bundle["center"] - origin) / length

    gt = normalized(bundle["gt"])
    reference = normalized(bundle["scr_reference"])
    indices = np.sort(np.random.default_rng(seed).choice(8192, 1024, replace=False))
    anchors = reference[indices]
    radii = config["radii_over_L"]
    truth = np.stack([curvature(reference, anchors, r)[0] for r in radii])
    vertices, faces = read_obj(mesh_path)
    mesh_span = np.ptp((vertices[np.unique(faces)] - origin) / length, axis=0)
    gt_tree = cKDTree(gt)
    common = np.isfinite(truth).all(axis=0)
    predictions, scores = {}, {}
    for name, points in outputs.items():
        if points.shape != (8192, 3) or not np.isfinite(points).all():
            raise ValueError(f"Malformed full-frame output: {name}")
        xyz = normalized(points)
        tree = cKDTree(xyz)
        cd = np.mean(gt_tree.query(xyz)[0] ** 2) + np.mean(tree.query(gt)[0] ** 2)
        extent = np.sqrt(np.mean((np.ptp(xyz, axis=0) - mesh_span) ** 2))
        nearest = xyz[tree.query(anchors)[1]]
        values = np.stack([curvature(xyz, nearest, r)[0] for r in radii])
        common &= np.isfinite(values).all(axis=0)
        predictions[name] = values
        scores[name] = dict(CD_x1000=float(1000 * cd), extent_RMSE_percent=float(100 * extent))
    for name, values in predictions.items():
        score = scores[name]
        score["MCFE_common_valid_fraction"] = float(common.mean())
        errors = np.abs(values[:, common] - truth[:, common])
        usable = common.mean() >= .7
        score["MCFE"] = float(errors.mean()) if usable else None
        for i, scale in enumerate((3, 5, 8)):
            score[f"MCFE_{scale}h"] = float(errors[i].mean()) if usable else None
    return scores


def average(rows):
    result = {}
    for field in ("CD_x1000", "MCFE", "extent_RMSE_percent", "MCFE_common_valid_fraction",
                  "MCFE_3h", "MCFE_5h", "MCFE_8h"):
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = float(np.mean(values)) if values else None
    return result


def load_model(path, device, diagnostic):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if checkpoint.get("model_name") == "PU-CRN" and config.get("native_model") == "E0":
        variant = "crn"
    elif "variant" in config:
        variant = config["variant"]
    else:
        raise ValueError(f"Expected a Phys-Liquid E0 or PUCRN-Fluid checkpoint: {path}")
    if (config.get("smoke") or config.get("diagnostic") or config.get("dataset_diagnostic")) and not diagnostic:
        raise ValueError("Smoke/diagnostic weights require an explicit diagnostic frame limit")
    net = CRNet(variant)
    net.load_state_dict(checkpoint["model"], strict=True)
    return net.to(device).eval(), variant, checkpoint["epoch"]


def evaluate(args):
    with (args.data / "sample_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows.sort(key=lambda r: (r["sequence_id"], int(r["frame_id"])))
    split = {r["split"] for r in rows}
    if split not in ({"val"}, {"test"}) or any(r["status"] != "success" for r in rows):
        raise ValueError("Expected a successful validation or test manifest")
    configs = sequence_configuration(args.data, rows)
    if not args.limit and (len(configs) != 10 or len(rows) != (810 if split == {"val"} else 732)):
        raise ValueError("Incomplete split; use --limit to label a diagnostic run")
    if args.limit:
        idx = np.linspace(0, len(rows) - 1, min(len(rows), args.limit), dtype=int)
        rows = [rows[i] for i in idx]
    if args.backend == "reference":
        point_ops._cuda_ops = None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    by_path, cases, details = {}, {}, {}
    for name, filename, mode in args.case:
        if mode not in ("fps", "anchored", "supported") or name in cases:
            raise ValueError("Use unique case names and merge modes fps, anchored or supported")
        path = Path(filename).resolve()
        if path not in by_path:
            by_path[path] = load_model(path, args.device, bool(args.limit))
        net, variant, epoch = by_path[path]
        cases[name] = (path, mode)
        details[name] = dict(checkpoint=str(path), sha256=sha256(path), epoch=epoch, variant=variant, merge=mode)
    protocol = dict(split=next(iter(split)), manifest=sha256(args.data / "sample_manifest.csv"),
                    cases=details, limit=args.limit, frame_count=len(rows), device=args.device,
                    pointnet_backend="reference" if point_ops._cuda_ops is None or args.device == "cpu" else "cuda",
                    implementation={p.name: sha256(p) for p in [Path(__file__), HERE / "frame.py",
                                    METRICS / "geometry_metrics.py", METRICS / "evaluate.py",
                                    *sorted((HERE / "network").glob("*.py"))]})
    out = args.output
    plan = out / "protocol.json"
    if plan.exists():
        if read_json(plan) != protocol:
            raise ValueError("Output directory already has a different cohort or protocol")
    elif any(p.name != "evaluation.lock" for p in out.iterdir()):
        raise ValueError("Choose a fresh output directory")
    write_json(plan, protocol)
    results = []
    for index, row in enumerate(rows, 1):
        seq, frame = row["sequence_id"], int(row["frame_id"])
        record = out / "frames" / seq / f"{frame:04d}.json"
        if record.is_file():
            scores = read_json(record)
        else:
            observed = np.loadtxt(args.data / row["input_path"], dtype=np.float32)
            outputs = {}
            for path, (net, _, _) in by_path.items():
                candidate = patch_candidates(net, observed)
                for name, (source, mode) in cases.items():
                    if path == source:
                        outputs[name] = merge_frame(observed, candidate, mode)
            with np.load(args.data / row["bundle_path"], allow_pickle=False) as bundle:
                scores = score_frame(bundle, args.data / row["reference_mesh_path"], outputs,
                                     configs[seq], sample_seed(seq, frame))
            write_json(record, scores)
        for name, scores_for_case in scores.items():
            results.append(dict(case=name, sequence=seq, frame=frame, **scores_for_case))
        if index == 1 or index % 25 == 0:
            print(f"{index}/{len(rows)} frames", flush=True)
    write_csv(out / "per_frame.csv", results)
    grouped = defaultdict(list)
    for row in results:
        grouped[row["case"], row["sequence"]].append(row)
    sequences = [dict(case=name, sequence=seq, frames=len(group),
                      mcfe_frames=sum(r["MCFE"] is not None for r in group), **average(group))
                 for (name, seq), group in grouped.items()]
    write_csv(out / "per_sequence.csv", sequences)
    summary = []
    for name in cases:
        group = [row for row in sequences if row["case"] == name]
        summary.append(dict(case=name, sequences=len(group), frames=sum(r["frames"] for r in group),
                            mcfe_frames=sum(r["mcfe_frames"] for r in group),
                            mcfe_sequences=sum(r["MCFE"] is not None for r in group), **average(group)))
    write_csv(out / "summary.csv", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Full-frame split directory with sample_manifest.csv")
    parser.add_argument("--case", nargs=3, action="append", required=True, metavar=("NAME", "CHECKPOINT", "MERGE"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int, help="Evaluate a deterministic diagnostic subset")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--backend", choices=("auto", "reference"), default="reference",
                        help="The recorded Phys-Liquid E0 used reference PointNet operators")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with output_lock(args.output / "evaluation.lock"):
        evaluate(args)
