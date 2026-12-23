"""Compare frozen B50 refinements on the 810 local validation frames, no test data."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

from fluid20.proposals import B_SHA, CACHE, NEW, OUT, ROOT, version
from fluid20.validate import (METHODS, VAL, cKDTree, curves, np, point_scores,
                              read_obj, records, sample_seed)

DEST = ROOT / "tmp/fluid20/cross810"
HEAD = ROOT / "compare/phys-liquid-runs/fluid20-v1/refine/best.pth"
HEAD_SHA = "94be4341c31c8fed7822eaeea7131e69d878fa9beeb602f9fdef038ec4c30466"
CONTROLS = ("B", "head20", "half_cross", "t5_gain_best")
METRICS = ("CD_x1000", "MCFE", "extent_RMSE_percent")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def controls(key, paths, stamps):
    # The historical proposal ID binds the selected B, patch candidates and
    # algorithms. Only their per-site errors, never a previous mean, are reused.
    uid = sha256((stamps[0] + digest(paths[0]) + digest(paths[1])).encode()).hexdigest()
    with np.load(CACHE/"scores"/(key+".npz")) as old, np.load(OUT/"scores"/(key+".npz")) as prev:
        if (str(old["frame"]) != key or str(prev["frame"]) != key
                or str(prev["uid"]) != uid + stamps[1] or tuple(prev["methods"]) != METHODS
                or tuple(old["methods"][[0, 2]]) != CONTROLS[:2]):
            raise ValueError(f"Inconsistent validation score cache for {key}")
        j = METHODS.index("half_cross")
        cd = list(prev["cd"][[0, 1, j]])
        extent = list(prev["extent"][[0, 1, j]])
        errors = list(old["errors"][[0, 2]]) + [prev["errors"][NEW.index("half_cross")]]
        return cd, extent, errors


def evaluate(job):
    from .refine import variants, MODES
    (key, _, row, cal), weights, stamps = job
    paths = [CACHE/folder/(key+".npz") for folder in ("outputs", "candidates")]
    with np.load(paths[0]) as base, np.load(paths[1]) as patches:
        raw, ids, xyz = base["B"], base["ids"], patches["xyz"]
        if (str(base["frame"]) != key or str(patches["frame"]) != key or str(patches["sha"]) != B_SHA
                or not np.array_equal(raw[:2048], patches["observed"])
                or not np.array_equal(raw[2048:], xyz[ids])):
            raise ValueError(f"Misaligned B50 candidates for {key}")
    raw.flags.writeable = False
    outputs = variants(raw, xyz, ids, weights)
    if tuple(outputs) != (CONTROLS[-1], *MODES):
        raise ValueError(f"Unexpected variants for {key}: {tuple(outputs)}")
    cd, extent, errors = controls(key, paths, stamps)
    with np.load(VAL/row["bundle_path"]) as z:
        x, gt, sr = z["input"], z["gt"], z["scr_reference"]
        scale, center = float(z["scale"]), z["center"]
        if not np.array_equal(x, raw[:2048]) or not np.array_equal(x, gt[z["input_indices"]]):
            raise ValueError(f"Validation input mismatch for {key}")
    length, origin, radii = cal
    vertices, faces = read_obj(VAL/row["reference_mesh_path"])
    target = np.ptp(vertices[np.unique(faces)], axis=0)/length
    reference = (sr.astype("f8")*scale + center - origin)/length
    rng = np.random.default_rng(sample_seed(row["sequence_id"], int(row["frame_id"])))
    sites = reference[np.sort(rng.choice(8192, 1024, replace=False))]
    truth = curves(reference, sites, radii)
    centroid = raw.mean(0, dtype="f8")
    radius = np.linalg.norm(raw-centroid, axis=1).max()
    for name, y in outputs.items():
        if (y.dtype != np.float32 or y.shape != (8192, 3) or not np.isfinite(y).all()
                or not np.array_equal(y[:2048], x)
                or np.linalg.norm(y-centroid, axis=1).max() != radius
                or np.linalg.norm(y.mean(0, dtype="f8") - centroid) >= 1e-6):
            raise ValueError(f"Invalid prediction or geometry drift for {name}/{key}")
        cd.append(point_scores(y, gt)["CD"]*1000)
        cloud = y.astype("f8")*(scale/length) + (center-origin)/length
        extent.append(100*np.sqrt(np.mean((np.ptp(cloud, axis=0)-target)**2)))
        queries = cloud[cKDTree(cloud).query(sites)[1]]
        errors.append(np.abs(curves(cloud, queries, radii)-truth))
    errors = np.stack(errors)
    mask = np.isfinite(errors).all((0, 1))
    if mask.sum() < 717:
        raise ValueError(f"Only {mask.sum()} jointly valid sites for {key}")
    scores = np.column_stack((cd, errors[:, :, mask].mean((1, 2)), extent))
    if not np.isfinite(scores).all():
        raise ValueError(f"Invalid scores for {key}")
    return scores, mask


def write(path, rows):
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(dest, models, jobs, results, smoke, source):
    groups = np.array([r["sequence_id"] for _, _, r, _ in jobs])
    keys = [k for k, *_ in jobs]
    seqs = np.unique(groups)
    values = np.stack([s for s, _ in results])
    masks = np.stack([m for _, m in results])
    if (len(seqs) != 10 or len(set(keys)) != len(jobs)
            or values.shape != (10 if smoke else 810, len(models), 3)):
        raise ValueError("Incomplete or repeated validation frames")
    by_seq = np.stack([values[groups == g].mean(0) for g in seqs])
    means = by_seq.mean(0)
    first = len(CONTROLS)
    winner = first + int(np.argmin(means[first:, 0]))
    ranked = np.argsort(means[:, 0], kind="stable")
    summary = [dict(model=models[i], frames=len(jobs), sequences=len(seqs),
                    sites=int(masks.sum()), min_sites=int(masks.sum(1).min()),
                    **dict(zip(METRICS, means[i]))) for i in ranked]
    detail = [dict(group=groups[i], frame=key, model=name, sites=int(masks[i].sum()),
                   missing=int(int(jobs[i][2]["components_without_input"]) > 0),
                   **dict(zip(METRICS, values[i, j])))
              for i, key in enumerate(keys) for j, name in enumerate(models)]
    sequence = [dict(group=g, model=name, frames=int((groups == g).sum()),
                     **dict(zip(METRICS, by_seq[i, j])))
                for i, g in enumerate(seqs) for j, name in enumerate(models)]
    paired = []
    draws = np.random.default_rng(42).integers(len(seqs), size=(10000, len(seqs)))
    for i, before in enumerate(CONTROLS):
        for j in range(first, len(models)):
            d, ds = values[:, j]-values[:, i], by_seq[:, j]-by_seq[:, i]
            lo, hi = np.percentile(ds[draws].mean(1), [2.5, 97.5], axis=0)
            for k, metric in enumerate(METRICS):
                paired.append(dict(before=before, after=models[j], metric=metric,
                    baseline=means[i, k], result=means[j, k], delta=means[j, k]-means[i, k],
                    relative_pct=100*(means[j, k]/means[i, k]-1),
                    better=int((d[:, k]<0).sum()), equal=int((d[:, k]==0).sum()),
                    worse=int((d[:, k]>0).sum()), sequences_better=int((ds[:, k]<0).sum()),
                    all_three_better=int((d<0).all(1).sum()), median_delta=np.median(d[:, k]),
                    bootstrap_low=lo[k], bootstrap_high=hi[k]))
    meta = dict(split="val", smoke=smoke, frames=len(jobs), controls=CONTROLS,
                candidates=models[first:], selected=None if smoke else models[winner],
                rule="Minimum sequence-averaged CD_x1000 among new modes, first on ties",
                best_including_controls=None if smoke else models[ranked[0]],
                sites=int(masks.sum()), min_sites=int(masks.sum(1).min()),
                backbone_sha256=B_SHA, head_sha256=HEAD_SHA, source_sha256=source)
    dest.mkdir(parents=True, exist_ok=True)
    for file, rows in (("summary.csv", summary), ("per_frame.csv", detail),
                       ("by_sequence.csv", sequence), ("paired.csv", paired)):
        write(dest/file, rows)
    np.savez_compressed(dest/"masks.npz", frame=keys, mask=masks)
    tmp = dest/"selection.part"
    tmp.write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    tmp.replace(dest/"selection.json")
    for row in summary:
        print(row["model"], *(f"{row[m]:.9f}" for m in METRICS))
    print("SMOKE OK" if smoke else "Selected "+models[winner], dest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--threads", action="store_true", help="Use a shared process for limited memory")
    parser.add_argument("--smoke", action="store_true", help="First frame per sequence, no selection")
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Expected at least one worker")
    from fluid20.features import load_gains
    from .refine import MODES
    models = (*CONTROLS, *MODES)
    if not MODES or len(models) != len(set(models)):
        raise ValueError("Expected unique new refinement names")
    if digest(HEAD) != HEAD_SHA:
        raise ValueError(f"Expected original Fluid20 best.pth at {HEAD}")
    weights = load_gains(HEAD)
    stamps = version(), digest(ROOT/"fluid20/validate.py")
    sources = [Path(__file__), Path(__file__).with_name("refine.py")]
    source = sha256("".join(digest(p) for p in sources).encode()).hexdigest()
    jobs = [r for r in records() if not args.smoke or r[1] == 0]
    dest = args.out/"smoke" if args.smoke else args.out
    start = time.monotonic()
    print("Validation", len(jobs), "frames", models, flush=True)
    results = []
    executor = ThreadPoolExecutor if args.threads else ProcessPoolExecutor
    with executor(max_workers=args.workers) as pool:
        for n, result in enumerate(pool.map(evaluate, ((r, weights, stamps) for r in jobs)), 1):
            results.append(result)
            if n == 1 or n % 40 == 0 or n == len(jobs):
                print("scored", n, "/", len(jobs), round(time.monotonic()-start, 1), "s", flush=True)
    summarize(dest, models, jobs, results, args.smoke, source)


if __name__ == "__main__":
    main()
