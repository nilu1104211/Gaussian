"""Compare six frozen validation outputs on the same curvature sites after selection."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from fluid19.common import atomic, save_rows
from fluid19.evaluate import FIELDS, score
from fluid20_cross.boundary import estimates
from fluid20_cross.inference import load_weights

from .cache import read_inputs


def evaluate(rows, out, initial, best, final, workers):
    """Use sequence-equal averages and retain every frame in input order."""
    frames = [r["id"] for r in rows]
    if not frames or len(set(frames)) != len(frames):
        raise ValueError("Expected nonempty, unique validation frames")
    weights = load_weights()
    heads = dict(initial=initial, best=best, final=final)
    names = ("B", "support_rank", "box_rank_local", *heads)

    @torch.inference_mode()
    def one(row):
        raw, xyz, ids = read_inputs(row)
        if not np.array_equal(raw, row["raw"]):
            raise ValueError(f"B50 cache mismatch at {row['id']}")
        previous = estimates(raw, xyz, ids, weights, modes=("box_rank_local",), controls=True)
        clouds = dict(B=raw, support_rank=previous["support_rank"],
                      box_rank_local=previous["box_rank_local"])
        for name, head in heads.items():
            clouds[name] = head(row["prep"]).numpy()
        for name, cloud in clouds.items():
            if not np.array_equal(cloud[:2048], row["x"]):
                raise ValueError(f"Changed observations: {name}/{row['id']}")
        return score(row, clouds)

    detail = []
    masks = np.empty((len(rows), 1024), dtype=bool)
    errors = {name: np.empty((len(rows), 3, 1024), dtype=np.float64) for name in names}
    with ThreadPoolExecutor(workers) as pool:
        for i, (items, mask, deltas) in enumerate(pool.map(one, rows)):
            masks[i] = mask
            detail.extend(items)
            for name in names:
                errors[name][i] = deltas[name]
            if (i+1) % 25 == 0 or i+1 == len(rows):
                print("fluid21 validation", i+1, "/", len(rows), flush=True)

    groups = np.asarray([r["group"] for r in rows])
    sequences = np.unique(groups)
    summary = []
    for name in names:
        data = np.asarray([[r[k] for k in FIELDS] for r in detail if r["model"] == name])
        if data.shape != (len(rows), len(FIELDS)) or not np.isfinite(data).all():
            raise ValueError(f"Incomplete or nonfinite validation scores for {name}")
        means = np.mean([data[groups == g].mean(0) for g in sequences], axis=0)
        summary.append(dict(model=name, frames=len(rows), sequences=len(sequences),
                            min_sites=int(masks.sum(1).min()), total_sites=int(masks.sum()),
                            **dict(zip(FIELDS, means.tolist()))))

    def store(path):
        with path.open("wb") as stream:
            np.savez_compressed(stream, frame=frames, mask=masks, **errors)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    atomic(out/"errors.npz", store)
    save_rows(out/"per_frame.csv", detail)
    save_rows(out/"summary.csv", summary)
    return summary
