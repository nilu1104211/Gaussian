"""Joint four-arm weld scores. Each frame gets equal weight in the final table."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from fluid19.common import atomic, save_rows
from fluid19.evaluate import FIELDS, score
from fluid19.refinement import weld_rows


ARMS = ("PU-CRN", "B_CD", "B", "Refine23")


def _changes(values, means):
    """Paired frame deltas. A positive percent reduction means lower error."""
    rows = []
    for a, b in ((0, 1), (1, 2), (2, 3), (0, 3)):
        for k, metric in enumerate(FIELDS):
            before, after = means[a, k], means[b, k]
            delta = values[:, b, k] - values[:, a, k]
            rows.append(dict(before=ARMS[a], after=ARMS[b], metric=metric,
                             delta_after_minus_before=float(after - before),
                             percent_reduction=float(100 * (before - after) / before) if before else None,
                             better_frames=int((delta < 0).sum()), frames=len(delta)))
    return rows


def evaluate(root, out, clouds, workers, check=False, *, split="test"):
    """Score anchored predictions in the frozen roster order, with a validation-only smoke mode."""
    if check:
        split = "val"
    n = 2 if check else {"val": 81, "test": 82}[split]
    if set(clouds) != set(ARMS):
        raise ValueError(f"Expected predictions for {ARMS}")
    for name in ARMS:
        a = clouds[name]
        if a.shape != (n, 8192, 3) or a.dtype != np.float32:
            raise ValueError(f"Expected {n} float32 weld frames for {name}")
    rows = weld_rows(Path(root), split, limit=n if check else None)
    frames = [row["id"] for row in rows]
    groups = np.asarray([row["group"] for row in rows])
    labels = np.unique(groups)
    if len(rows) != n or len(set(frames)) != n or (not check and len(labels) != 16):
        raise ValueError(f"Unexpected weld {split} roster")
    for i, row in enumerate(rows):
        for name in ARMS:
            if not np.array_equal(clouds[name][i, :2048], row["x"]):
                raise ValueError(f"Moved observations or frame order mismatch at {name}/{frames[i]}")

    def one(i):
        # score intersects the original H5 mask with valid reference and prediction
        # curvatures across all three radii, and rejects frames below 717 sites.
        return score(rows[i], {name: clouds[name][i] for name in ARMS})

    masks = np.empty((n, 1024), dtype=bool)
    errors = {name: np.empty((n, 3, 1024), dtype=np.float64) for name in ARMS}
    values = np.empty((n, len(ARMS), len(FIELDS)), dtype=np.float64)
    detail = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (items, mask, deltas) in enumerate(pool.map(one, range(n))):
            masks[i] = mask
            by_name = {r["model"]: r for r in items}
            for j, name in enumerate(ARMS):
                item = by_name[name]
                errors[name][i] = deltas[name]
                values[i, j] = [item[k] for k in FIELDS]
                detail.append(dict(model=name, group=groups[i], frame=frames[i],
                                   sites=item["sites"], **{k: item[k] for k in FIELDS}))
            if (i + 1) % 20 == 0 or i + 1 == n:
                print("weld", split, "scored", i + 1, "/", n, flush=True)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite weld metrics")

    counts = masks.sum(axis=1)
    means = values.mean(axis=0)
    summary = [dict(model=name, frames=n, sequences=len(labels),
                    min_sites=int(counts.min()), total_sites=int(counts.sum()),
                    **dict(zip(FIELDS, mean.tolist())))
               for name, mean in zip(ARMS, means)]
    per_group = []
    for label in labels:
        group = values[groups == label]
        for name, mean in zip(ARMS, group.mean(axis=0)):
            per_group.append(dict(model=name, group=label, frames=len(group),
                                  **dict(zip(FIELDS, mean.tolist()))))

    def store(path):
        with path.open("wb") as stream:
            np.savez_compressed(stream, frame=frames, mask=masks, **errors)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    atomic(out/"errors.npz", store)
    save_rows(out/"per_frame.csv", detail)
    save_rows(out/"per_group.csv", per_group)
    save_rows(out/"changes.csv", _changes(values, means))
    save_rows(out/"summary.csv", summary)
    return summary
