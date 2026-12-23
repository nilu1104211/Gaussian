"""Equal-frame weld validation and post-selection joint evaluation with Fluid19."""
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import numpy as np
import torch

from fluid19.common import MODELS, PROTOCOL, atomic, digest, read, save_array, save_json, save_rows
from fluid19.evaluate import FIELDS, REFINED, score
from fluid19.join_fluid import _frame

from .backbone import B_SHA


def _archive(folder, rows):
    """Check the archived scores on their own sites before taking the intersection."""
    meta = read(folder/"protocol.json")
    if (meta["protocol"] != PROTOCOL or meta["dataset"] != "weld"
            or meta["frames"] != len(rows) or len(rows) != 82
            or meta["backbone_sha256"] != B_SHA or meta["model_checksums"]["B"] != B_SHA
            or any(digest(folder/f) != meta["tables"][f] for f in ("per_frame.csv", "errors.npz"))):
        raise ValueError("Expected the verified Fluid19 weld test archive with the selected B")
    frames = [r["id"] for r in rows]
    groups = {r["id"]: r["group"] for r in rows}
    names = {n: ("B_fluid19" if n == "B" else n) for n in (*MODELS, REFINED)}
    table = {key: {} for key in frames}
    with (folder/"per_frame.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key, name = r["frame"], names.get(r["model"])
            if (key not in table or r["group"] != groups[key] or not name
                    or name in table[key]):
                raise ValueError(f"Unexpected or duplicate test score at {key}/{name}")
            table[key][name] = r
    if any(len(t) != len(names) for t in table.values()):
        raise ValueError("Missing archived weld test scores")
    with np.load(folder/"errors.npz", allow_pickle=False) as z:
        mask = z["mask"]
        if (z["frame"].tolist() != frames or mask.shape != (len(rows), 1024)
                or mask.dtype != bool or int(mask.sum()) != meta["common_sites"]):
            raise ValueError("Wrong Fluid19 frame order or curvature mask")
        valid = np.stack([r["mask"] for r in rows])
        errors = {}
        for old, name in names.items():
            e = z[old]
            if e.shape != (len(rows), 3, 1024) or (e < 0).any():
                raise ValueError(f"Invalid archived curvature errors for {old}")
            valid &= np.isfinite(e).all(1)
            errors[name] = e
        if not np.array_equal(valid, mask):
            raise ValueError("Fluid19 curvature sites differ from the weld reference")
    return table, mask, errors


def evaluate(rows, out, best, workers, *, archive=None):
    """Evaluate B, the initial proposal and the selected head on the same sites."""
    frames = [r["id"] for r in rows]
    if not frames or len(set(frames)) != len(frames):
        raise ValueError("Expected distinct weld frames")
    out = Path(out)
    masks = np.empty((len(rows), 1024), dtype=bool)
    errors = {}
    if archive is not None:
        archive = Path(archive)
        if archive.resolve() == out.resolve():
            raise ValueError("Cannot overwrite the Fluid19 archive")
        table, old_masks, errors = _archive(archive, rows)
        predictions = np.empty((len(rows), 8192, 3), dtype=np.float32)

    current = ("B", "initial", "best")
    for name in current:
        errors[name] = np.empty((len(rows), 3, 1024), dtype=np.float64)
    names = list(errors)

    @torch.inference_mode()
    def one(row):
        clouds = dict(B=row["raw"], initial=row["prep"][0].numpy(), best=best(row["prep"]).numpy())
        if any(not np.array_equal(p[:2048], row["x"]) for p in clouds.values()):
            raise ValueError(f"Moved observed points at {row['id']}")
        items, mask, deltas = score(row, clouds)
        return ({r["model"]: r for r in items}, mask, deltas), clouds["best"]

    data = np.empty((len(rows), len(names), len(FIELDS)))
    detail = []
    with ThreadPoolExecutor(workers) as pool:
        for i, (new, cloud) in enumerate(pool.map(one, rows)):
            key = frames[i]
            masks[i] = new[1]
            for name in current:
                errors[name][i] = new[2][name]
            old = None
            if archive is not None:
                predictions[i] = cloud
                masks[i] &= old_masks[i]
                old = table[key], old_masks[i], {n: e[i] for n, e in errors.items() if n not in current}
            scores, count = _frame(key, new, old)
            for j, name in enumerate(names):
                data[i, j] = scores[name]
                detail.append(dict(model=name, group=rows[i]["group"], frame=key, sites=count,
                                   **dict(zip(FIELDS, scores[name]))))

    counts = masks.sum(1)
    summary = [dict(model=name, frames=len(rows), min_sites=int(counts.min()),
                    total_sites=int(counts.sum()), **dict(zip(FIELDS, data[:, j].mean(0).tolist())))
               for j, name in enumerate(names)]

    def store(path):
        with path.open("wb") as stream:
            np.savez_compressed(stream, frame=frames, mask=masks, **errors)

    out.mkdir(parents=True, exist_ok=True)
    atomic(out/"errors.npz", store)
    save_rows(out/"per_frame.csv", detail)
    save_rows(out/"summary.csv", summary)
    if archive is not None:
        save_array(out/"best.npy", predictions)
        delta = data[:, names.index("B")] - data[:, names.index("B_fluid19")]
        comparison = dict(identical_per_frame=bool((delta == 0).all()),
                          max_abs_delta=dict(zip(FIELDS, np.abs(delta).max(0).tolist())))
        print("Current vs archived B", comparison, flush=True)
        save_json(out/"protocol.json", dict(
            protocol="weld21-joint-v1", dataset="weld", split="test", frames=len(rows),
            aggregation="equal frames", common_sites=int(counts.sum()), backbone_sha256=B_SHA,
            archive_protocol_sha256=digest(archive/"protocol.json"), B_comparison=comparison,
            prediction_sha256=digest(out/"best.npy"),
            tables={f: digest(out/f) for f in ("summary.csv", "per_frame.csv", "errors.npz")}))
    return summary
