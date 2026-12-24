"""Compare anchored B, the frozen prior and the selected refinement on common sites."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from fluid19.common import OUTPUT, atomic, digest, save_array, save_json, save_rows
from fluid19.evaluate import FIELDS, score
from fluid19.join_fluid import _frame
from weld21.evaluation import _archive

ARCHIVE = OUTPUT / "weld/test"
CURRENT = ("B", "previous", "best")


def evaluate(domain, rows, out, head, workers, *, test=False):
    """Evaluate fixed predictions. Only the final weld test reads the historical archive."""
    frames = [r["id"] for r in rows]
    groups = np.array([r["group"] for r in rows])
    sequences = np.unique(groups)
    out = Path(out)
    if domain not in ("fluid", "weld") or not frames or len(set(frames)) != len(rows):
        raise ValueError("Expected distinct frames from fluid or weld")
    if out.resolve() == ARCHIVE.resolve():
        raise ValueError("Cannot overwrite the weld archive")
    if test and domain == "fluid" and (len(rows), len(sequences)) != (732, 10):
        raise ValueError("Expected all 732 test frames from ten fluid sequences")
    archived = test and domain == "weld"
    errors = {name: np.empty((len(rows), 3, 1024)) for name in CURRENT}
    if archived:
        table, old_masks, old_errors = _archive(ARCHIVE, rows)
        errors.update(old_errors)
    if test:
        predictions = np.empty((len(rows), 8192, 3), dtype=np.float32)
    names = list(errors)
    masks = np.empty((len(rows), 1024), dtype=bool)
    data = np.empty((len(rows), len(names), len(FIELDS)))
    detail = []

    @torch.inference_mode()
    def one(row):
        clouds = dict(B=row["raw"], previous=row["prep"][0].numpy(), best=head(row["prep"]).numpy())
        if any(not np.array_equal(p[:2048], row["x"]) for p in clouds.values()):
            raise ValueError(f"Moved observations at {row['id']}")
        items, mask, deltas = score(row, clouds)
        return ({r["model"]: r for r in items}, mask, deltas), clouds["best"]

    with ThreadPoolExecutor(workers) as pool:
        for i, (new, best) in enumerate(pool.map(one, rows)):
            key = frames[i]
            if test:
                predictions[i] = best
            for name in CURRENT:
                errors[name][i] = new[2][name]
            masks[i] = new[1]
            old = None
            if archived:
                old = table[key], old_masks[i], {n: e[i] for n, e in old_errors.items()}
                masks[i] &= old_masks[i]
            # Verify each source on its own mask before recomputing joint MCFE.
            scores, count = _frame(key, new, old)
            for j, name in enumerate(names):
                data[i, j] = scores[name]
                detail.append(dict(model=name, group=rows[i]["group"], frame=key, sites=count,
                                   **dict(zip(FIELDS, scores[name]))))

    counts = masks.sum(1)
    values = data
    if domain == "fluid":
        values = np.stack([data[groups == g].mean(0) for g in sequences])
    summary = [dict(model=name, frames=len(rows), sequences=len(sequences),
                    min_sites=int(counts.min()), total_sites=int(counts.sum()),
                    **dict(zip(FIELDS, means.tolist())))
               for name, means in zip(names, values.mean(0))]

    def store(path):
        with path.open("wb") as stream:
            np.savez_compressed(stream, frame=frames, mask=masks, **errors)

    out.mkdir(parents=True, exist_ok=True)
    atomic(out/"errors.npz", store)
    save_rows(out/"per_frame.csv", detail)
    save_rows(out/"summary.csv", summary)
    if test:
        save_array(out/"best.npy", predictions)
        meta = dict(protocol="refine22-joint-v1", dataset=domain, split="test",
                    frames=len(rows), sequences=len(sequences), common_sites=int(counts.sum()),
                    aggregation="equal sequences" if domain == "fluid" else "equal frames",
                    prediction_sha256=digest(out/"best.npy"),
                    tables={f: digest(out/f) for f in ("summary.csv", "per_frame.csv", "errors.npz")})
        if archived:
            delta = data[:, names.index("B")] - data[:, names.index("B_fluid19")]
            meta["archive_protocol_sha256"] = digest(ARCHIVE/"protocol.json")
            meta["B_comparison"] = dict(identical_per_frame=bool((delta == 0).all()),
                                        max_abs_delta=dict(zip(FIELDS, np.abs(delta).max(0).tolist())))
        save_json(out/"protocol.json", meta)
    return summary
