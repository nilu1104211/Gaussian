"""Grad-PU full-frame validation and checkpoint selection shared with v2 testing."""
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_pugaussian_protocol import point_scores
from fluid_test_common import sample_seed
from retrain_common import sha256
from sample_train_val import require

STEP_SIZE = 50
SELECTION = "minimum_validation_full_frame_CD"


def configure_inference(adapter):
    require(adapter.kind == "Grad-PU" and adapter.config["test_step_size"] == STEP_SIZE,
            "Expected the step-50 Grad-PU configuration")
    adapter.args.test_step_size = STEP_SIZE


def load_validation_frames(manifest, smoke):
    base = Path(manifest["config"]["base"])
    root = base / "processed/val_full_boundary_2048_8192_v1"
    rows = manifest["val"]["frames"]
    if not manifest["config"]["diagnostic"]:
        require(len(rows) == 810 and len({r["sequence_id"] for r in rows}) == 10,
                "Expected 810 held-out validation frames in 10 sequences")
    frames = []
    for row in rows[:2] if smoke else rows:
        path = root / row["bundle_path"]
        require(sha256(path) == row["sha256"], f"Changed validation bundle: {path}")
        with np.load(path, allow_pickle=False) as bundle:
            observed, gt = bundle["input"], bundle["gt"]
        require(observed.shape == (2048, 3) and gt.shape == (8192, 3)
                and np.isfinite(observed).all() and np.isfinite(gt).all(), f"Invalid frame: {path}")
        frames.append((row["sequence_id"], int(row["frame_id"]), observed, gt))
    require(bool(frames), "No validation frames")
    return frames


def validate_frames(adapter, frames):
    import torch
    from retrain_worker import isolated_rng, seed_all

    scores = defaultdict(list)
    # Match test precision; restore the training process's settings and RNG afterwards.
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        with isolated_rng(), torch.no_grad():
            for index, (sequence, frame, observed, gt) in enumerate(frames, 1):
                seed_all(sample_seed(sequence, frame))
                cd = point_scores(adapter.infer(observed), gt)["CD"]
                require(math.isfinite(cd), f"Nonfinite validation CD: {sequence}/{frame}")
                scores[sequence].append(cd)
                if index % 100 == 0:
                    print(f"Full-frame validation {index}/{len(frames)}", flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, cudnn
    return float(np.mean([np.mean(values) for values in scores.values()]))


def selected_epoch(folder, epochs):
    with (folder / "epochs.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [(int(row["epoch"]), float(row["val_frame_CD_sq"])) for row in csv.DictReader(stream)]
    require([epoch for epoch, _ in rows] == list(range(1, epochs + 1))
            and all(math.isfinite(cd) for _, cd in rows), "Incomplete validation history")
    return min(rows, key=lambda item: item[1])
