"""Training-only metadata and differentiable 3h supervision for the fluid7 ablation."""
import numpy as np
import h5py
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from project import METRICS  # configure the existing project import paths
from evaluate_main_metrics import sequence_configuration
from geometry_metrics import curvature
from retrain_common import sha256, stable_seed
from sample_train_val import read_csv


def prepare_geometry(processed, patches, manifest, dest, anchors, seed):
    """Store indices into the unchanged dense target; joint rotation preserves these indices."""
    root = processed / "train_full_boundary_2048_8192_v1"
    rows = sorted(read_csv(root / "sample_manifest.csv"),
                  key=lambda r: (r["sequence_id"], int(r["frame_id"])))
    info = manifest["train"]
    keys = [(r["sequence_id"], int(r["frame_id"])) for r in rows]
    if (keys != [(r["sequence_id"], int(r["frame_id"])) for r in info["frames"]]
            or not all(r["split"] == "train" and r["status"] == "success" for r in rows)):
        raise ValueError("Training frame/patch manifest mismatch")
    configs = sequence_configuration(root, rows)
    # Quantiles use a deterministic subset of training patches only.
    sample = set(np.linspace(0, info["patch_count"] - 1, min(512, info["patch_count"]), dtype=int))
    thresholds = []
    patch_ids = np.full((info["patch_count"], anchors), -1, dtype=np.int16)
    radius = np.empty(len(patch_ids), dtype=np.float32)
    inv_metric_radius = np.empty_like(radius)
    per_frame = info["patches_per_frame"]
    with h5py.File(patches / "train.h5", "r") as file:
        for frame, row in enumerate(rows):
            cfg = configs[row["sequence_id"]]
            bundle = root / row["bundle_path"]
            if sha256(bundle) != info["frames"][frame]["sha256"]:
                raise ValueError(f"Training frame changed: {bundle}")
            with np.load(bundle, allow_pickle=False) as pair:
                full, scale = pair["gt"], float(pair["scale"])
            metric_r = cfg["radii_over_L"][0]
            saved_r = metric_r * cfg["L"] / scale
            full_tree = None
            for local, center_idx in enumerate(file["center_index"][frame]):
                idx = frame * per_frame + local
                q = file["poisson_1024"][idx]
                norm = np.linalg.norm(q - q.mean(0), axis=1).max()
                radius[idx], inv_metric_radius[idx] = saved_r / norm, 1 / metric_r
                # 1024-NN patch: a ball strictly inside its outer radius is complete.
                dist = np.linalg.norm(q.astype(np.float64) - full[center_idx], axis=1)
                candidates = np.flatnonzero(dist + saved_r < dist.max())
                if len(candidates) < anchors:
                    if full_tree is None:
                        full_tree = cKDTree(full)
                    count = cKDTree(q).query_ball_point(q, saved_r, return_length=True)
                    total = full_tree.query_ball_point(q, saved_r, return_length=True)
                    candidates = np.flatnonzero((count == total) & (count >= 12))
                rng = np.random.default_rng(stable_seed(seed, "fluid7-anchors", idx))
                ids = rng.choice(candidates, min(anchors, len(candidates)), replace=False)
                patch_ids[idx, :len(ids)] = ids
                if idx in sample and len(ids):
                    k, _ = curvature(q.astype(np.float64), q[ids].astype(np.float64), saved_r)
                    thresholds.extend(k[np.isfinite(k)] * cfg["L"] / scale)
            if (frame + 1) % 500 == 0:
                print(f"Prepared 3h anchors for {frame + 1}/{len(rows)} training frames", flush=True)
    if not thresholds or not np.isfinite(radius).all() or np.any(radius <= 0):
        raise ValueError("Invalid training curvature references")
    partial = dest.with_suffix(".partial.npz")
    np.savez_compressed(partial, indices=patch_ids, radius=radius, inv_metric_radius=inv_metric_radius,
                        quantiles=np.quantile(thresholds, [.2, .8]))
    partial.replace(dest)


def neighborhood(points, centers, radius):
    # Discrete membership is fixed for this forward pass. Gathered coordinates keep gradients.
    with torch.no_grad():
        d = torch.cdist(centers, points, compute_mode="donot_use_mm_for_euclid_dist")
        count = (d <= radius[:, None, None]).sum(-1)
        width = max(12, int(count.max().item()))
        distance, ids = d.topk(width, largest=False, sorted=True)
        mask = distance <= radius[:, None, None]
    batch = torch.arange(len(points), device=points.device)[:, None, None]
    delta = (points[batch, ids] - centers.unsqueeze(2)) / radius[:, None, None, None]
    return delta.double(), mask, count


def fit(delta, mask, basis, count):
    x, y, z = (delta @ basis).unbind(-1)
    design = torch.stack((torch.ones_like(x), x, y, x.square()/2, x*y, y.square()/2), dim=-1)
    design = design * mask.unsqueeze(-1)
    transpose = design.transpose(-2, -1)
    gram = transpose @ design
    rhs = transpose @ z.unsqueeze(-1)
    with torch.no_grad():
        eigen = torch.linalg.eigvalsh(gram.detach())
        valid = (count >= 12) & (eigen[..., 0] > 0) & (eigen[..., -1] < 1e8 * eigen[..., 0])
    # Never send a singular neighborhood into the differentiable solve.
    eye = torch.eye(6, dtype=gram.dtype, device=gram.device)
    coef = torch.linalg.solve(torch.where(valid[..., None, None], gram, eye), rhs).squeeze(-1)
    _, dx, dy, dxx, dxy, dyy = coef.unbind(-1)
    h = ((1 + dy.square()) * dxx - 2 * dx * dy * dxy + (1 + dx.square()) * dyy)
    h = h / (2 * (1 + dx.square() + dy.square()).pow(1.5))
    return h.abs(), valid


def curvature_loss(arm, pred, target, ids, radius, inv_metric_radius, quantiles):
    batch = torch.arange(len(target), device=target.device)[:, None]
    with torch.no_grad():
        centers = target[batch, ids.clamp_min(0).long()]
        gt, mask, count = neighborhood(target, centers, radius)
        mean = (gt * mask.unsqueeze(-1)).sum(-2) / count.clamp_min(1).unsqueeze(-1)
        centered = (gt - mean.unsqueeze(-2)) * mask.unsqueeze(-1)
        _, axes = torch.linalg.eigh(centered.transpose(-2, -1) @ centered)
        basis = axes[..., [1, 2, 0]]
        truth, usable = fit(gt, mask, basis, count)
        truth = truth * inv_metric_radius[:, None]
        usable = usable & (ids >= 0)
    delta, mask, count = neighborhood(pred, centers, radius)
    estimate, successful = fit(delta, mask, basis, count)
    err = estimate * inv_metric_radius[:, None] - truth
    penalty = F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=1.)
    # Missing predictions keep their GT denominator. Pull the 12th nearest point
    # toward the anchor and charge the error of missing the reference curvature.
    distance12 = torch.linalg.vector_norm(delta[:, :, 11], dim=-1)
    missing = 1 + distance12 + F.smooth_l1_loss(truth, torch.zeros_like(truth), reduction="none")
    penalty = torch.where(successful, penalty, missing)
    q20, q80 = quantiles
    if arm == "L3":
        factor = ((truth - q20) / max(q80 - q20, 1e-12)).clamp(0, 1)
        if q80 - q20 <= 1e-12:
            factor = torch.full_like(truth, .5)
        weight = 1 + torch.where(err < 0, factor, 1 - factor)
        penalty = penalty * torch.where(successful, weight, 1.)
    if arm == "L2":
        high = usable & (truth >= q80)
        low = usable & ~high
        # Renormalize only if one stratum is absent from this batch.
        mass = .4 * high.any() + .6 * low.any()
        loss = (.4 * (penalty * high).sum() / high.sum().clamp_min(1)
                + .6 * (penalty * low).sum() / low.sum().clamp_min(1)) / mass.clamp_min(1e-12)
    else:
        loss = (penalty * usable).sum() / usable.sum().clamp_min(1)
    counts = torch.stack((usable.sum(), (usable & successful).sum(), (ids >= 0).sum()))
    return loss, counts
