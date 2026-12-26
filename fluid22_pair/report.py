"""Joint, post-selection reporting. Never opens a training or validation checkpoint."""
from __future__ import annotations

import csv
import sys
import numpy as np

from fluid19.common import atomic, digest, read, save_json, save_rows
from fluid19.evaluate import FIELDS, score
from fluid19.refinement import weld_rows
from fluid19.fluid_test import load_test
from .data import Frames
from .worker import MODELS, OUT, ROOTS, mean, space


def summarize(domain, detail, names):
    result = []
    for name in names:
        rows = [r for r in detail if r["model"] == name]
        groups = [r["group"] for r in rows]
        values = [[r[k] for k in FIELDS] for r in rows]
        item = dict(model=name, frames=len(rows), min_sites=min(r["sites"] for r in rows))
        item.update(zip(FIELDS, mean(domain, values, groups).tolist()))
        result.append(item)
    return result


def run(domain):
    dest = OUT/domain
    space(dest, 120)
    root = ROOTS[domain]
    data = Frames(domain, "test", root)
    arrays, hashes, cds = {}, {}, {}
    for model in MODELS:
        folder = dest/model
        selected, test = read(folder/"selection.json"), read(folder/"test.json")
        arr = np.load(folder/"test.npy", mmap_mode="r")
        if (test["frames"] != data.ids or test["source"] != data.fingerprint
                or test["epoch"] != selected["best_epoch"]
                or test["checkpoint"] != selected["sha256"] or test["checkpoint"] != digest(folder/"best.pth")
                or test["prediction"] != digest(folder/"test.npy")
                or test["scores"] != digest(folder/"test_frames.csv")
                or arr.shape != (len(data), 8192, 3) or arr.dtype != np.float32):
            raise ValueError(f"Inconsistent test cache for {model}")
        hashes[model] = test["prediction"]
        arrays[model] = arr
        with (folder/"test_frames.csv").open(encoding="utf-8-sig") as f:
            cds[model] = list(csv.DictReader(f))
    meta = dest/"protocol.json"
    if meta.exists():
        record = read(meta)
        if (record["predictions"] == hashes and all((dest/k).is_file() and digest(dest/k) == v
                                                   for k,v in record["tables"].items())):
            print(domain, "joint report already complete")
            return
    rows = load_test(root) if domain == "fluid" else weld_rows(root, "test")
    details, masks = [], []
    errors = {name: [] for name in arrays}
    for i, row in enumerate(rows):
        if row["id"] != data.ids[i]:
            raise ValueError(f"Geometry and prediction frame order differ at {i}")
        results, mask, err = score(row, {name: a[i] for name, a in arrays.items()})
        for r in results:
            name = r["model"]
            reference = cds[name][i]
            if (reference["frame"] != row["id"] or
                    not np.isclose(float(reference["CD_x1000"]), r["CD_x1000"], rtol=1e-7, atol=1e-9)):
                raise ValueError("Frame-level CD mismatch")
            errors[name].append(err[name])
        details.extend(results)
        masks.append(mask)
        if (i+1) % 50 == 0:
            print(domain, "scored", i+1, "/", len(data))
    if len(masks) != len(data):
        raise ValueError("Incomplete test coverage")
    summary = summarize(domain, details, arrays)
    for row in summary:
        print(row)
    def write(path):
        with path.open("wb") as f:
            np.savez_compressed(f, frame=data.ids, mask=np.stack(masks), **errors)
    atomic(dest/"errors.npz", write)
    save_rows(dest/"per_frame.csv", details)
    save_rows(dest/"summary.csv", summary)
    save_json(meta, dict(domain=domain, predictions=hashes, frames=len(data), common_sites=int(np.sum(masks)),
                         mcfe="Fluid19 joint valid sites for these two models only",
                         tables={p: digest(dest/p) for p in ("errors.npz","per_frame.csv","summary.csv")}))


if __name__ == "__main__":
    run(sys.argv[1])
