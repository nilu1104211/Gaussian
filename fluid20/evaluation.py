"""CPU comparison of the original fluid models and three tangent-gain snapshots."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from fluid18_refine.head import FullFrameRefine
from fluid19.common import atomic, save_rows
from fluid19.evaluate import FIELDS, REFINED, score

from .features import geometry
from .refine import N, adjust, conserve, retract, validate
from .simple import redistribute


SNAPSHOTS = ("t5_gain_initial", "t5_gain_best", "t5_gain_final")
MODELS = ("B", REFINED, *SNAPSHOTS)


def _predictions(row, old, snapshots):
    raw = row["raw"]
    validate(raw)
    if not np.array_equal(raw[:N], row["x"]):
        raise ValueError(f"Unaligned B frame: {row['id']}")
    pred = {"B": raw, REFINED: old(torch.from_numpy(raw.copy())).numpy()}
    # All three new snapshots use the same descriptors and the same Half + T5.
    prep = row.get("prep")
    if prep is None:
        features = geometry(raw)[0]
        half = retract(raw, .5)
        tangent = adjust(half)
    else:
        features, half, tangent = prep
    if features.shape != (len(raw)-N, 10) or features.dtype != np.float32:
        raise ValueError(f"Invalid gain features: {row['id']}")
    for name, (w, b) in zip(SNAPSHOTS, snapshots):
        # Match the two-channel dot product in refine.describe before slicing.
        gains = 1 + .5*np.tanh(features @ w.T + b)
        moved = redistribute(half, tangent, gains[:, :1])
        pred[name] = conserve(raw, moved)
    return pred


def evaluate(rows, out, initial, best, final, old_path, workers):
    """Score every supplied frame on shared valid curvature sites, preserving row order."""
    frames = [row["id"] for row in rows]
    if not frames or len(set(frames)) != len(frames):
        raise ValueError("Evaluation requires nonempty, unique frame IDs")
    snapshots = (initial, best, final)
    for w, b in snapshots:
        if (w.shape != (2, 10) or b.shape != (2,)
                or not np.isfinite(w).all() or not np.isfinite(b).all()):
            raise ValueError("Expected finite gain parameters of shape (2,10) and (2,)")
    state = torch.load(old_path, map_location="cpu", weights_only=True)
    if state["config"]["dataset"] != "fluid" or state["epoch"] != 20:
        raise ValueError("Expected the selected fluid19 epoch 20 head")
    old = FullFrameRefine()
    old.load_state_dict(state["head"], strict=True)
    old.eval().requires_grad_(False)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def one(row):
        return score(row, _predictions(row, old, snapshots))

    detail = []
    masks = np.empty((len(rows), 1024), dtype=bool)
    errors = {name: np.empty((len(rows), 3, 1024), dtype=np.float64) for name in MODELS}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (items, mask, deltas) in enumerate(pool.map(one, rows)):
            detail.extend(items)
            masks[i] = mask
            for name in MODELS:
                errors[name][i] = deltas[name]
            if (i+1) % 25 == 0 or i+1 == len(rows):
                print("fluid20 scored", i+1, "/", len(rows), flush=True)

    groups = np.asarray([row["group"] for row in rows])
    sequences = np.unique(groups)
    summary = []
    for name in MODELS:
        data = np.asarray([[r[k] for k in FIELDS] for r in detail if r["model"] == name])
        if data.shape != (len(rows), len(FIELDS)) or not np.isfinite(data).all():
            raise ValueError(f"Incomplete or nonfinite evaluation for {name}")
        means = np.mean([data[groups == seq].mean(0) for seq in sequences], axis=0)
        summary.append(dict(model=name, frames=len(rows), min_sites=int(masks.sum(1).min()),
                            **dict(zip(FIELDS, means.tolist()))))

    def store(path):
        with path.open("wb") as stream:
            np.savez_compressed(stream, frame=frames, mask=masks, **errors)

    atomic(out/"errors.npz", store)
    save_rows(out/"per_frame.csv", detail)
    save_rows(out/"summary.csv", summary)
    return summary
