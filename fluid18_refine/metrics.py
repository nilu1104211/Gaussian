"""Training loss and paired validation on unchanged frame references."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from weld5c_tune.surface_post import adjust_surface

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compare"))
from evaluate_pugaussian_protocol import point_scores
from phys_liquid.geometry_metrics import curvature


def training_loss(head, row):
    """Frozen nearest assignments, differentiable squared distances and span loss."""
    pred = head(torch.from_numpy(row["raw"]))
    ref = torch.from_numpy(row["gt"])
    weight = torch.from_numpy(row["weight"])
    p = pred.detach().numpy()
    # Both directional terms inherit the confidence of their reference point.
    a = torch.from_numpy(cKDTree(row["gt"]).query(p)[1])
    b = torch.from_numpy(cKDTree(p).query(row["gt"])[1])

    def term(delta, w):
        return (delta.square().sum(1) * w).sum() / w.sum().clamp_min(1.e-8)

    cd = term(pred - ref[a], weight[a]) + term(ref - pred[b], weight)
    # The target and predicted spans must use the same coordinate system.
    target = pred.new_tensor(row["span"]) / float(row["factor"])
    extent = (pred.amax(0) - pred.amin(0) - target).square().mean()
    return torch.stack((cd, extent))


def curves(points, sites, radii):
    return np.stack([curvature(points, sites, r)[0] for r in radii])


def measure(row, pred):
    if not np.array_equal(pred[:2048], row["x"]) or not np.isfinite(pred).all():
        raise ValueError(f"Invalid prediction for {row['id']}")
    cloud = pred.astype("f8") * row["factor"] + row["offset"]
    cd = point_scores(pred, row["gt"])["CD"] * 1000
    extent = np.sqrt(np.mean((np.ptp(cloud, axis=0) - row["span"]) ** 2)) * 100
    sites = cloud[cKDTree(cloud).query(row["sites"])[1]]
    error = np.abs(curves(cloud, sites, row["radii"]) - row["truth"])
    return float(cd), float(extent), error


def prepare_validation(row):
    rng = np.random.default_rng(row["seed"])
    ids = np.sort(rng.choice(8192, 1024, replace=False))
    row["sites"] = row["sr"][ids]
    row["truth"] = curves(row["sr"], row["sites"], row["radii"])
    row["baseline"] = measure(row, adjust_surface(row["raw"]))


@torch.no_grad()
def compare(head, row, check_init=False):
    fixed_cd, fixed_size, fixed_err = row["baseline"]
    if check_init:
        y = head(torch.from_numpy(row["raw"])).numpy()
        if not np.array_equal(y, adjust_surface(row["raw"])):
            raise ValueError("Initial head does not match the fixed refinement")
    if head is None:
        cd, size, err = row["baseline"]
    else:
        cd, size, err = measure(row, head(torch.from_numpy(row["raw"])).numpy())
    mask = np.isfinite(fixed_err).all(0) & np.isfinite(err).all(0)
    if "mask" in row:
        mask &= row["mask"]
    if mask.sum() < 717:
        raise ValueError(f"Too few paired curvature sites on validation frame {row['id']}: {mask.sum()}")
    return dict(group=row["group"], frame=row["id"], sites=int(mask.sum()),
                CD_x1000=cd, MCFE=float(err[:, mask].mean()), extent_RMSE_percent=size,
                fixed_CD_x1000=fixed_cd, fixed_MCFE=float(fixed_err[:, mask].mean()),
                fixed_extent_RMSE_percent=fixed_size)


def summarize(dataset, rows):
    """Phys-Liquid uses equal sequence weights, weld uses equal frame weights."""
    groups = np.array([r["group"] for r in rows])
    result = dict(frames=len(rows), min_sites=min(r["sites"] for r in rows))
    for key in ["CD_x1000", "MCFE", "extent_RMSE_percent"]:
        for name in (key, "fixed_" + key):
            values = np.array([r[name] for r in rows])
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite validation {name}")
            if dataset == "fluid":
                values = [values[groups == g].mean() for g in np.unique(groups)]
            result[name] = float(np.mean(values))
    return result
