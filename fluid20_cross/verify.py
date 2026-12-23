"""Check the selected branch in isolation and recompute validation CD via NN distances."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

from .validate import CACHE, DEST, VAL, METRICS, cKDTree, np, records, write
from .inference import HEAD_SHA, apply, load_weights


def unit(y):
    # Keep the reporting protocol's float32 normalization. Compute distances in float64.
    p = y - y.mean(0, keepdims=True)
    return (p / np.sqrt((p*p).sum(1)).max()).astype(np.float64)


def verify(folder, workers):
    meta = json.loads((folder/"selection.json").read_text(encoding="utf-8"))
    if meta["smoke"] or meta["head_sha256"] != HEAD_SHA or meta["split"] != "val":
        raise ValueError("Expected a completed validation run with the selected head")
    mode = meta["selected"]
    with (folder/"per_frame.csv").open(encoding="utf-8-sig") as f:
        detail = list(csv.DictReader(f))
    with (folder/"summary.csv").open(encoding="utf-8-sig") as f:
        summary = list(csv.DictReader(f))
    jobs = list(records())
    names = meta["controls"] + meta["candidates"]
    groups = np.array([item["sequence_id"] for _, _, item, _ in jobs])
    if len(jobs) != 810 or len(detail) != len(jobs)*len(names):
        raise ValueError("Incomplete frame scores")
    with np.load(folder/"masks.npz") as z:
        mask = z["mask"]
        np.testing.assert_array_equal(z["frame"], [r[0] for r in jobs])
    if mask.shape != (810, 1024) or mask.sum() != meta["sites"] or mask.sum(1).min() < 717:
        raise ValueError("Invalid shared mask")
    for i, name in enumerate(names):
        for j, r in enumerate(detail[i::len(names)]):
            if (r["model"] != name or r["frame"] != jobs[j][0] or r["group"] != groups[j]
                    or int(r["sites"]) != mask[j].sum()):
                raise ValueError("Unpaired validation rows")
    values = np.array([[float(r[k]) for k in METRICS] for r in detail]).reshape(810, len(names), 3)
    means = np.mean([values[groups == g].mean(0) for g in np.unique(groups)], axis=0)
    order = np.argsort(means[:, 0], kind="stable")
    if ([names[i] for i in order] != [r["model"] for r in summary]
            or names[order[0]] != meta["best_including_controls"]
            or next(names[i] for i in order if names[i] in meta["candidates"]) != mode):
        raise ValueError("Selection not in validation CD order")
    np.testing.assert_allclose(means[order], [[float(r[k]) for k in METRICS] for r in summary],
                               rtol=0, atol=1e-12)
    weights = load_weights()

    def check(job):
        key, _, item, _ = job
        with np.load(CACHE/"outputs"/(key+".npz")) as z, np.load(CACHE/"candidates"/(key+".npz")) as pool:
            y = apply(z["B"], pool["xyz"], z["ids"], mode=mode, weights=weights)
        with np.load(VAL/item["bundle_path"]) as bundle:
            if not np.array_equal(y[:2048], bundle["input"]):
                raise ValueError("Changed observations: "+key)
            gt = unit(bundle["gt"])
        p = unit(y)
        return 1000*((cKDTree(p).query(gt)[0]**2).mean()+(cKDTree(gt).query(p)[0]**2).mean())

    with ThreadPoolExecutor(workers) as pool:
        scores = np.array(list(pool.map(check, jobs)))
    original = values[:, names.index(mode), 0]
    np.testing.assert_allclose(scores, original, rtol=1.e-6, atol=1.e-7)
    write(folder/"verify_cd.csv", [dict(frame=key, model=mode, CD_x1000=a, independent=b, delta=b-a)
                                    for (key, *_), a, b in zip(jobs, original, scores)])
    print("Verified", mode, "on", len(scores), "frames. Mean CDx1000", scores.mean(),
          "mean difference", (scores-original).mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    verify(args.out, args.workers)
