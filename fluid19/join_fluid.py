"""Local CPU-only comparison with the eight frozen Phys-Liquid baselines.

Run with --check-only to verify the archive before any new test results exist.
The regular mode needs protocol.json, per_frame.csv and errors.npz from the
same fluid test. The server's two-model summary is never used or overwritten.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from compare.phys_liquid.fluid_test_common import sample_seed, sha
from fluid18_refine.backbone import WEIGHTS
from .common import OUTPUT, PROTOCOL, ROOT, read, save_rows

_POST = ROOT / "tmp/fluid18_post"
_RUNS = ROOT / "compare/phys-liquid-runs"
_BASELINES = {
    "consensus-fps-unified-best-v1/metrics_unified_v1":
        ("PU-CRN", "PointPAD", "PSCU", "Grad-PU", "ANCF-Net", "RepKPU", "PU-GAT"),
    "fluid12-pufm/pufm_w_attn_bs64/metrics_with_B": ("PUFM_w_attn",),
}
_NAMES = {"Grad-PU": "Grad-PU-step500-e1"}
_NEW = ("B", "B_refine20")
_METRICS = ("CD_x1000", "MCFE", "extent_RMSE_percent")


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _archive():
    table = _POST / "networks_fluid_frames.csv"
    sites = _POST / "networks_fluid_sites.npz"
    # The original mask has no frame keys. Pin its paired table and row order.
    if (sha(table) != "6a7cdc755449d7cab544bc814d390999ffa468ec0974d265214bfa62a000ab9b"
            or sha(sites) != "02ecaf32b99dea4a33d7a7defabe152649425382a9943fc54562e230e14dd34b"):
        raise ValueError("Changed historical Phys-Liquid table or common-site mask")
    with np.load(sites, allow_pickle=False) as z:
        mask = z["mask"]
    models = [_NAMES.get(n, n) for names in _BASELINES.values() for n in names]
    rows = {}
    for r in _csv(table):
        if r["model"] in models:
            frame = f"{r['group']}_{int(r['frame']):04d}"
            rows.setdefault(frame, {})[r["model"]] = r
    frames = list(rows)
    if (len(frames) != 732 or frames != sorted(frames) or mask.shape != (732, 1024)
            or mask.dtype != bool or len({key.rsplit("_", 1)[0] for key in frames}) != 10
            or any(set(r) != set(models) for r in rows.values())):
        raise ValueError("Incomplete Phys-Liquid archive")
    return rows, mask


def _old_errors(key):
    group, number = key.rsplit("_", 1)
    rng = np.random.default_rng(sample_seed(group, int(number)))
    anchors = np.sort(rng.choice(8192, 1024, replace=False))
    truth, errors = None, {}
    for folder, models in _BASELINES.items():
        path = _RUNS / folder / "fluid_geometry/curvature" / group / (number + ".npz")
        with np.load(path, allow_pickle=False) as z:
            if truth is None:
                truth = z["gt_curvature"]
            if (truth.shape != (3, 1024) or not np.array_equal(anchors, z["anchor_indices"])
                    or not np.array_equal(truth, z["gt_curvature"], equal_nan=True)):
                raise ValueError(f"Unaligned historical curvature sites: {path}")
            for name in models:
                errors[_NAMES.get(name, name)] = np.abs(z[name] - truth)
    return errors


def _server(folder, frames):
    meta = read(folder / "protocol.json")
    if (meta["protocol"] != PROTOCOL or meta["dataset"] != "fluid" or meta["frames"] != 732
            or meta["backbone_sha256"] != WEIGHTS["fluid"][1]
            or any(sha(folder / name) != meta["tables"][name]
                   for name in ("per_frame.csv", "errors.npz"))):
        raise ValueError("Expected one verified fluid19 fluid evaluation")
    with np.load(folder / "errors.npz", allow_pickle=False) as z:
        keys = z["frame"].astype(str).tolist()
        errors = {name: z[name] for name in _NEW}
        if (len(keys) != 732 or set(keys) != set(frames)
                or any(v.shape != (732, 3, 1024) or v.dtype != np.float64 or (v < 0).any()
                       for v in errors.values())):
            raise ValueError("Wrong frames or curvature error arrays")
        mask = np.isfinite(errors["B"]).all(1) & np.isfinite(errors["B_refine20"]).all(1)
        if (int(mask.sum()) != meta["common_sites"]
                or ("mask" in z and not np.array_equal(mask, z["mask"]))):
            raise ValueError("Inconsistent server curvature masks")
    rows = {key: {} for key in frames}
    for r in _csv(folder / "per_frame.csv"):
        key, name = r["frame"], r["model"]
        if (key not in rows or key.rsplit("_", 1)[0] != r["group"]
                or name not in _NEW or name in rows[key]):
            raise ValueError(f"Unexpected or duplicate result: {key}/{name}")
        rows[key][name] = r
    if any(len(r) != 2 for r in rows.values()):
        raise ValueError("Missing fluid B or B_refine20 frames")
    return {key: (rows[key], mask[i], {n: e[i] for n, e in errors.items()})
            for i, key in enumerate(keys)}


def _frame(key, old, extra=None):
    # First verify each source on its own mask, then rescore *all* models
    # on the intersection. CD and extent are independent of the sites.
    sources = [old] if extra is None else [old, extra]
    common = np.logical_and.reduce([mask for _, mask, _ in sources])
    if common.sum() < 717:
        raise ValueError(f"Fewer than 717 common sites at {key}, cannot drop this frame")
    values = {}
    for rows, mask, errors in sources:
        for name, err in errors.items():
            row = rows[name]
            if (mask.sum() != int(row["sites"]) or not np.isclose(
                    err[:, mask].mean(), float(row["MCFE"]), rtol=1e-10, atol=1e-12)):
                raise ValueError(f"Original MCFE mismatch at {key}/{name}")
            v = (float(row["CD_x1000"]), float(err[:, common].mean()),
                 float(row["extent_RMSE_percent"]))
            if not np.isfinite(v).all():
                raise ValueError(f"Invalid metrics at {key}/{name}")
            values[name] = v
    return values, int(common.sum())


def join(test_dir=OUTPUT / "fluid/test", *, check_only=False):
    folder = Path(test_dir)
    archive, masks = _archive()
    new = {} if check_only else _server(folder, archive)
    groups, counts, scores = [], [], {}
    for i, (key, rows) in enumerate(archive.items()):
        values, count = _frame(key, (rows, masks[i], _old_errors(key)), new.get(key))
        groups.append(key.rsplit("_", 1)[0])
        counts.append(count)
        for name, metrics in values.items():
            scores.setdefault(name, []).append(metrics)
    group_ids = np.asarray(groups)
    summary = []
    for name, values in scores.items():
        # Average frames within each sequence, then weight the ten sequences equally.
        a = np.asarray(values)
        means = np.mean([a[group_ids == g].mean(0) for g in np.unique(group_ids)], axis=0)
        summary.append(dict(model=name, frames=len(groups), sequences=len(set(groups)),
                            min_sites=min(counts), total_sites=sum(counts), **dict(zip(_METRICS, means))))
    if not check_only:
        save_rows(folder / "with_baselines.csv", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=OUTPUT / "fluid/test")
    parser.add_argument("--check-only", action="store_true", help="Verify only the historical archive, no writes")
    args = parser.parse_args()
    for item in join(args.test_dir, check_only=args.check_only):
        print(item)
    if not args.check_only:
        print(args.test_dir / "with_baselines.csv")
