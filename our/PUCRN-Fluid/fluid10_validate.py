"""Validate one B/C/D scratch arm on full frames using the G1/G2 ranking protocol."""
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
from fluid8_l3_validate import REFERENCES
from fluid9_validate import selection
from fluid10_direction import DESCRIPTION, build_net
from fluid10_train import EPOCHS, OUTPUT, PROCESSED, SMOKE_EPOCHS
from frame import merge_frame, patch_candidates
from network.PUCRN import CRNet
from network import point_ops
from fluid_test_common import sample_seed
from retrain_common import sha256, read_json, write_json
from sample_train_val import output_lock, read_csv, require, write_csv
import unified_metrics as metrics


def options(description, *, workers):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--direction", "--group", required=True, choices=tuple(DESCRIPTION))
    parser.add_argument("--epochs", type=int, choices=range(10, EPOCHS + 1, 10), default=EPOCHS,
                        help="Use checkpoints at 10-epoch intervals up to this budget")
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=workers)
    parser.add_argument("--smoke", action="store_true", help="One validation frame, no test data")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Workers must be positive")
    args.processed = args.processed.resolve()
    args.output = args.output.resolve()
    if args.smoke:
        args.output /= "smoke"
    args.output /= args.direction
    args.epochs = [SMOKE_EPOCHS] if args.smoke else list(range(10, args.epochs + 1, 10))
    args.validation = args.output / ("validation-" + "-".join(map(str, args.epochs)))
    test_dir = "test" if args.epochs[-1] == EPOCHS else f"test-e{args.epochs[-1]}"
    args.evaluation = args.output / ("val_preview" if args.smoke else test_dir)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    point_ops._cuda_ops = None
    return args


def candidates(args, *, controls=True):
    """A longer training run can still be evaluated at an earlier budget."""
    folder = args.output / "train"
    cfg, status = read_json(folder/"config.json"), read_json(folder/"status.json")
    horizon = SMOKE_EPOCHS if args.smoke else EPOCHS
    require(cfg["direction"] == args.direction
            and all(cfg.get(k) == v for k, v in DESCRIPTION[args.direction].items())
            and cfg["arm"] == "L3" and cfg["variant"] == "consensus" and cfg["fit_center"] == "GT_anchor"
            and cfg["initialization"] == "random" and cfg["smooth_l1_beta"] == 1.
            and cfg["diagnostic"] == status["diagnostic"] == args.smoke
            and cfg["epochs"] == horizon and args.epochs[-1] <= status["epoch"] <= horizon
            and status["state"] == "completed" and status["initial_model_sha256"] == cfg["initial_model_sha256"],
            f"Expected completed {args.direction} scratch training through epoch {args.epochs[-1]}")
    for source, expected in cfg["sources"].items():
        require(sha256(ROOT/source) == expected, f"Training code changed: {source}")
    patches = args.processed / "training_patches_256_1024_v1/manifest.json"
    require(sha256(patches) == cfg["patch_manifest_sha256"], "Training split differs from checkpoint")
    paths = {}
    if controls:
        for name, (file, digest) in REFERENCES.items():
            if file.is_file() and sha256(file) == digest:
                paths[name] = file
            else:
                print(f"Skipping missing or changed control {name}: {file}", flush=True)
    for epoch in args.epochs:
        paths[f"{args.direction}-scratch-e{epoch:02d}"] = folder/f"epoch_{epoch:02d}.pth"
    return paths, cfg


def models(args):
    paths, config = candidates(args)
    print("Validation models:", list(paths), flush=True)
    nets, hashes, epochs = {}, {}, {}
    for label, path in paths.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        epoch = saved["epoch"]
        require(saved["config"]["variant"] == "consensus" and epoch == int(label.rsplit("-e", 1)[1]),
                f"Wrong candidate checkpoint for {label}")
        if label in REFERENCES:
            net = CRNet("consensus")
        else:
            require(saved["config"] == config, f"Unrelated training run for {label}")
            net = build_net(args.direction)
        net.load_state_dict(saved["model"], strict=True)
        nets[label] = net.to(args.device).eval().requires_grad_(False)
        digest = sha256(path)
        for mode in ("anchored", "half"):
            name = f"{label}-{mode}"
            hashes[name], epochs[name] = digest, epoch
    return nets, hashes, epochs


def submit_frames(args, rows, data, configs, nets, hashes, stamp):
    """Cache scored validation frames. Common valid probes depend on the whole candidate list."""
    def retire(pending):
        done, rest = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            future.result()
        return rest

    out = args.validation
    records, pending = [], set()
    started, completed = time.monotonic(), 0
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool, torch.inference_mode():
        for index, row in enumerate(rows, 1):
            seq, frame = row["sequence_id"], int(row["frame_id"])
            record = out/"frames"/seq/f"{frame:04d}.json"
            records.append(record)
            if record.exists():
                cached = read_json(record)
                fields = (("input_sha256", "input_path"), ("bundle_sha256", "bundle_path"),
                          ("mesh_sha256", "reference_mesh_path"), ("gt_xyz_sha256", "gt_path"))
                require(cached["protocol_sha256"] == stamp and set(cached["scores"]) == set(hashes)
                        and all(cached[k] == sha256(data/row[p]) for k, p in fields),
                        f"Stale cached validation frame: {record}")
                continue
            observed = np.loadtxt(data/row["input_path"], dtype=np.float32)
            points = {}
            for label, net in nets.items():
                torch.manual_seed(sample_seed(seq, frame))
                cloud = merge_frame(observed, patch_candidates(net, observed), "anchored")
                require(cloud.shape == (8192, 3) and np.array_equal(observed, cloud[:2048])
                        and np.isfinite(cloud).all(), f"Invalid anchored prediction: {label}, {seq}, {frame}")
                clipped = np.clip(cloud, observed.min(0), observed.max(0))
                points[label+"-anchored"] = cloud
                points[label+"-half"] = clipped + np.float32(.5) * (cloud - clipped)
            pending.add(pool.submit(score_one, data, out, row, configs[seq], stamp, hashes, points))
            if len(pending) >= args.workers:
                pending = retire(pending)
            completed += 1
            if completed == 1 or index % 10 == 0:
                elapsed = time.monotonic() - started
                print(f"Validation frames submitted: {index}/{len(rows)}, "
                      f"{elapsed/completed:.2f}s/frame, ETA {elapsed/completed*(len(rows)-index)/60:.1f} min", flush=True)
        while pending:
            pending = retire(pending)
    return [read_json(path) for path in records]


def run(args):
    data = args.processed/"val_full_boundary_2048_8192_v1"
    out = args.validation
    rows = sorted(read_csv(data/"sample_manifest.csv"), key=lambda r: (r["sequence_id"], int(r["frame_id"])))
    keys = {(r["sequence_id"], int(r["frame_id"])) for r in rows}
    require(rows and len(keys) == len(rows) and all(r["split"] == "val" and r["status"] == "success" for r in rows),
            "Invalid validation samples")
    if not args.smoke:
        require(len(rows) == 810 and len({s for s, _ in keys}) == 10, "Expected 810 frames in 10 validation sequences")
    configs = metrics.fluid.sequence_configuration(data, rows)
    if args.smoke:
        rows = rows[:1]
    nets, hashes, epochs = models(args)
    sources = [Path(__file__).resolve(), HERE/"fluid10_direction.py", HERE/"fluid9_direction.py",
               HERE/"fluid9_validate.py", HERE/"fluid8_l3_validate.py", HERE/"fluid7_validate.py",
               HERE/"frame.py", METRICS/"fluid_test_common.py", METRICS/"unified_metrics.py",
               METRICS/"evaluate_main_metrics.py", METRICS/"geometry_metrics.py",
               COMPARE/"evaluate_pugaussian_protocol.py", COMPARE/"phys_liquid_validation/thickness_geometry.py",
               *sorted((HERE/"network").glob("*.py"))]
    protocol = dict(split="val", frames=len(rows), direction=args.direction, diagnostic=args.smoke, device=args.device,
                    manifest_sha256=sha256(data/"sample_manifest.csv"), checkpoints=hashes,
                    metric_source={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
                    candidates=args.epochs, controls=[k for k in nets if k in REFERENCES],
                    missing_controls=[k for k in REFERENCES if k not in nets],
                    primary=f"{args.direction} scratch, anchored + half, fixed v1 epoch-100 reference when available",
                    selection="minimum valid MCFE plus a separate filter vs frozen v1: better MCFE, all frames valid, "
                              "CD <= 1.01 * v1 CD, extent <= v1, bilateral recovery >= v1")
    fixed_record(out/"protocol.json", protocol)
    stamp = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    results = submit_frames(args, rows, data, configs, nets, hashes, stamp)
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
    write_json(out/"status.json", dict(state="completed", frames=len(results), diagnostic=args.smoke,
               direction=args.direction, budget=args.epochs[-1], protocol_sha256=sha256(out/"protocol.json"),
               diagnostics_sha256=sha256(out/"diagnostics.json")))


if __name__ == "__main__":
    args = options(__doc__, workers=2)
    args.validation.mkdir(parents=True, exist_ok=True)
    with output_lock(args.validation/"validation.lock"):
        run(args)
