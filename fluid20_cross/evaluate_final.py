"""Score the validation-selected bounded model and fixed controls on Phys-Liquid."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from fluid19.common import atomic, digest, read, save_array, save_json, save_rows
from fluid19.evaluate import score
from fluid19.fluid_test import load_test
from fluid20.refine import retract

from .boundary import MODES, estimates
from .cache_test import B_SHA, CACHE, DATA
from .final import MODE
from .inference import HEAD_SHA, load_weights
from .join_test import join
from .select_size import DEST as VAL, code_id, inputs

NAMES = ("B_local", "t5_gain_best", "support_rank", "fluid20_final")


def selection():
    s = read(VAL/"selection.json")
    if (s["split"] != "val" or s["frames"] != 810 or s["sequences"] != 10
            or s["code"] != code_id() or s["head_sha256"] != HEAD_SHA
            or s["backbone_sha256"] != B_SHA or tuple(s["candidates"]) != MODES):
        raise ValueError("Validation provenance mismatch")
    from fluid19.join_fluid import _csv
    v = _csv(VAL/"summary.csv")
    if ([r["model"] for r in v if r["model"] in MODES] !=
            sorted(MODES, key=lambda m: next(float(r["CD_x1000"]) for r in v if r["model"] == m))
            or s["selected"] != next(r["model"] for r in v if r["model"] in MODES)):
        raise ValueError("Invalid validation selection")
    return s


def one(job):
    row, cache, mode, weights = job
    raw, xyz, ids = inputs(cache, row["id"])
    result = estimates(raw, xyz, ids, weights, modes=(mode,), controls=True)
    clouds = dict(B_local=raw, t5_gain_best=result["t5_gain_best"],
                  support_rank=result["support_rank"], fluid20_final=result[mode])
    if any(not np.array_equal(y[:2048], row["x"]) for y in clouds.values()):
        raise ValueError("Observation or cache mismatch: "+row["id"])
    y = clouds["fluid20_final"]
    bound = retract(raw, .5)
    if not np.array_equal(y.min(0), bound.min(0)) or not np.array_equal(y.max(0), bound.max(0)):
        raise ValueError("Envelope mismatch: "+row["id"])
    detail, mask, errors = score(row, clouds)
    return detail, mask, errors, y, result["support_rank"]


def run(root, cache, workers):
    sel = selection()
    mode = sel["selected"]
    if mode != MODE:
        raise ValueError("The checked-in size-constrained inference mode differs from validation")
    out = cache/"selected"
    out.mkdir(parents=True, exist_ok=True)
    if (out/"protocol.json").exists() and read(out/"protocol.json")["selection"] != sel:
        raise ValueError("Choose a new cache directory for a changed experiment")
    weights = load_weights()
    print("Locked by validation CD:", mode, flush=True)
    rows = list(load_test(root))
    keys = [r["id"] for r in rows]
    if len(set(keys)) != 732:
        raise ValueError("Incomplete test set")
    detail = []
    masks = np.empty((732, 1024), dtype=bool)
    predictions = np.empty((732, 8192, 3), dtype=np.float32)
    previous = np.empty_like(predictions)
    errors = {name: np.empty((732, 3, 1024), dtype=np.float64) for name in NAMES}
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        jobs = ((row, cache, mode, weights) for row in rows)
        for i, (items, mask, err, y, control) in enumerate(pool.map(one, jobs)):
            if any(r["frame"] != keys[i] for r in items) or tuple(err) != NAMES:
                raise ValueError("Misordered test results")
            detail.extend(items)
            masks[i] = mask
            predictions[i] = y
            previous[i] = control
            for name in NAMES:
                errors[name][i] = err[name]
            if i == 0 or (i+1) % 50 == 0 or i+1 == 732:
                print("scored", i+1, "/ 732", round(time.monotonic()-start, 1), "s", flush=True)

    def store(path):
        with path.open("wb") as stream:
            np.savez_compressed(stream, frame=keys, mask=masks, **errors)

    save_array(out/"fluid20_final.npy", predictions)
    save_array(out/"support_rank.npy", previous)
    save_rows(out/"per_frame.csv", detail)
    save_rows(out/"frames.csv", [dict(index=i, frame=k) for i, k in enumerate(keys)])
    atomic(out/"errors.npz", store)
    save_json(out/"protocol.json", dict(dataset="Phys-Liquid", split="test", frames=len(keys),
              selection=sel, models=NAMES, common_sites=int(masks.sum()),
              sha256={k:digest(out/k) for k in ("fluid20_final.npy", "support_rank.npy", "per_frame.csv", "errors.npz", "frames.csv")}))
    for row in join(out):
        print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    run(args.root, args.cache, args.workers)
