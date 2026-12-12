"""Fluid8 BDCC with prediction-side recentering and frozen GT tangent bases."""
import torch
from torch.nn import functional as F

from fluid7_curvature import fit, neighborhood

BETA = {"L4": 1.0, "L5": .25}


def _match_prediction(pred, centers, radius):
    # One query supplies both the new fit center and the original GT coverage test.
    with torch.no_grad():
        distances = torch.cdist(centers, pred, compute_mode="donot_use_mm_for_euclid_dist")
        nearest, indices = distances.topk(12, largest=False, sorted=True)
        covered = nearest[..., -1] <= radius[:, None]
    # The assignment is discrete. Both selected coordinates must retain gradients.
    fit_centers = pred.gather(1, indices[..., :1].expand(-1, -1, 3))
    twelfth = pred.gather(1, indices[..., -1:].expand(-1, -1, 3))
    offset = (twelfth - centers) / radius[:, None, None]
    return fit_centers, covered, torch.linalg.vector_norm(offset.double(), dim=-1)


def curvature_loss(arm, pred, target, ids, radius, inv_metric_radius, quantiles):
    """L4 uses the L3 transition at 1.0; L5 uses 0.25 for valid fits only."""
    if arm not in BETA:
        raise ValueError(f"Expected L4 or L5, got {arm!r}")
    with torch.no_grad():
        batch = torch.arange(len(target), device=target.device)[:, None]
        centers = target[batch, ids.clamp_min(0).long()]
        gt, mask, count = neighborhood(target, centers, radius)
        mean = (gt * mask.unsqueeze(-1)).sum(-2) / count.clamp_min(1).unsqueeze(-1)
        centered = (gt - mean.unsqueeze(-2)) * mask.unsqueeze(-1)
        _, axes = torch.linalg.eigh(centered.transpose(-2, -1) @ centered)
        basis = axes[..., [1, 2, 0]]
        truth, usable = fit(gt, mask, basis, count)
        truth = truth * inv_metric_radius[:, None]
        usable = usable & (ids >= 0)
        q20, q80 = quantiles
        if q80 - q20 <= 1e-12:
            factor = torch.full_like(truth, .5)
        else:
            factor = ((truth - q20) / (q80 - q20)).clamp(0, 1)

    fit_centers, covered, distance12 = _match_prediction(pred, centers, radius)
    delta, mask, count = neighborhood(pred, fit_centers, radius)
    estimate, fit_ok = fit(delta, mask, basis, count)
    successful = covered & fit_ok
    err = estimate * inv_metric_radius[:, None] - truth
    weight = 1 + torch.where(err < 0, factor, 1 - factor)
    penalty = F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none", beta=BETA[arm])
    # A locally valid fit on a distant surface cannot replace missing GT coverage.
    missing = 1 + distance12 + F.smooth_l1_loss(truth, torch.zeros_like(truth), reduction="none")
    penalty = torch.where(successful, weight * penalty, missing)
    loss = (penalty * usable).sum() / usable.sum().clamp_min(1)
    counts = torch.stack((usable.sum(), (usable & successful).sum(), (ids >= 0).sum()))
    return loss, counts
