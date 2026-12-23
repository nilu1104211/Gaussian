"""Recompute the Phys-Liquid test comparison on a shared set of curvature sites."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fluid19.common import OUTPUT, ROOT, save_rows
from fluid19.join_fluid import _METRICS, _archive, _csv, _frame, _old_errors, _server

DEST = ROOT / "tmp/fluid20/cross_test732/selected"
SERVER = OUTPUT / "fluid/test"
PSCU_EXTENT = 0.18035774760471693


def local_results(folder, frames):
    table = {key: {} for key in frames}
    for row in _csv(folder/"per_frame.csv"):
        key, model = row["frame"], row["model"]
        if (not model or key not in table or row["group"] != key.rsplit("_", 1)[0]
                or model in table[key]):
            raise ValueError(f"Unexpected or duplicate local test row {key}/{model}")
        table[key][model] = row
    names = tuple(table[frames[0]])
    if not names or any(set(row) != set(names) for row in table.values()):
        raise ValueError("Missing local model or frame")
    with np.load(folder/"errors.npz", allow_pickle=False) as z:
        keys = z["frame"].astype(str).tolist()
        if len(keys) != len(frames) or set(keys) != set(frames):
            raise ValueError("Local errors do not cover all 732 distinct frames")
        mask = z["mask"]
        if mask.dtype != bool or mask.shape != (len(frames), 1024):
            raise ValueError("Invalid local curvature mask")
        valid = np.ones_like(mask)
        errors = {}
        for name in names:
            v = z[name]
            if v.shape != (len(keys), 3, 1024) or (v < 0).any():
                raise ValueError(f"Invalid curvature errors for {name}")
            valid &= np.isfinite(v).all(1)
            errors[name] = v
        if not np.array_equal(mask, valid):
            raise ValueError("Local mask does not match the local model intersection")
    results = {key: (table[key], mask[i], {m: e[i] for m, e in errors.items()})
               for i, key in enumerate(keys)}
    return names, results


def paired(names, local, data, per_seq, means):
    """Signed differences are after minus before. Lower is better for all metrics."""
    draws = np.random.default_rng(42).integers(len(per_seq), size=(10000, len(per_seq)))
    output = []
    for after in local:
        j = names.index(after)
        for i, before in enumerate(names):
            if i == j:
                continue
            delta = data[:, j]-data[:, i]
            ds = per_seq[:, j]-per_seq[:, i]
            low, high = np.percentile(ds[draws].mean(1), [2.5, 97.5], axis=0)
            for k, metric in enumerate(_METRICS):
                output.append(dict(before=before, after=after, metric=metric,
                    baseline=means[i, k], result=means[j, k], delta=means[j, k]-means[i, k],
                    relative_pct=100*(means[j, k]/means[i, k]-1) if means[i, k] else "",
                    better=int((delta[:, k] < 0).sum()), equal=int((delta[:, k] == 0).sum()),
                    worse=int((delta[:, k] > 0).sum()), sequences_better=int((ds[:, k] < 0).sum()),
                    sequences_equal=int((ds[:, k] == 0).sum()), sequences_worse=int((ds[:, k] > 0).sum()),
                    all_three_better=int((delta < 0).all(1).sum()), median_delta=np.median(delta[:, k]),
                    bootstrap_low=low[k], bootstrap_high=high[k]))
    return output


def join(folder=DEST, *, check_only=False):
    """Validate and join. Check-only reads only the eight archives and Fluid19 server outputs."""
    folder = Path(folder)
    archive, masks = _archive()
    frames = list(archive)
    server = _server(SERVER, frames)
    local, new = ((), {}) if check_only else local_results(folder, frames)
    sources = {m: "historical_baseline" for m in archive[frames[0]]}
    sources.update({m: "fluid19_server" for m in server[frames[0]][0]})
    if set(sources).intersection(local):
        raise ValueError("Name collision between local and historical models")
    sources.update({m: "fluid20_local" for m in local})
    names = tuple(sources)
    groups = np.asarray([k.rsplit("_", 1)[0] for k in frames])
    sequences = np.unique(groups)
    counts = np.empty(len(frames), dtype=np.int64)
    data = np.empty((len(frames), len(names), len(_METRICS)))
    for i, key in enumerate(frames):
        historical = (archive[key], masks[i], _old_errors(key))
        # Each table's MCFE must first agree with its own original source mask.
        scores, count = _frame(key, historical, server[key])
        if new:
            _frame(key, new[key])
            common = masks[i] & server[key][1] & new[key][1]
            count = int(common.sum())
            if count < 717:
                raise ValueError(f"Insufficient jointly valid sites at {key}: {count}")
            for rows, _, errors in (historical, server[key], new[key]):
                for model, err in errors.items():
                    r = rows[model]
                    scores[model] = (float(r[_METRICS[0]]), float(err[:, common].mean()),
                                     float(r[_METRICS[2]]))
        counts[i] = count
        data[i] = [scores[n] for n in names]
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Invalid joined scores")
    per_seq = np.stack([data[groups == g].mean(0) for g in sequences])
    means = per_seq.mean(0)
    if not np.isclose(means[names.index("PSCU"), 2], PSCU_EXTENT, atol=1.e-12, rtol=0):
        raise ValueError("PSCU extent differs from original sequence-weighted score")
    summary = [dict(model=n, source=sources[n], frames=len(frames), sequences=len(sequences),
                    min_sites=int(counts.min()), total_sites=int(counts.sum()),
                    **dict(zip(_METRICS, means[j]))) for j, n in enumerate(names)]
    if not check_only:
        detail = [dict(group=groups[i], frame=key, model=n, source=sources[n], sites=int(counts[i]),
                       **dict(zip(_METRICS, data[i, j]))) for i, key in enumerate(frames)
                  for j, n in enumerate(names)]
        by_seq = [dict(group=g, model=n, source=sources[n], frames=int((groups == g).sum()),
                       **dict(zip(_METRICS, per_seq[i, j]))) for i, g in enumerate(sequences)
                  for j, n in enumerate(names)]
        differences = paired(names, local, data, per_seq, means)
        save_rows(folder/"joined_frames.csv", detail)
        save_rows(folder/"by_sequence.csv", by_seq)
        save_rows(folder/"paired.csv", differences)
        save_rows(folder/"with_baselines.csv", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--check-only", action="store_true", help="Verify historical sources only, no writes")
    args = parser.parse_args()
    for item in join(args.out, check_only=args.check_only):
        print(item, flush=True)
