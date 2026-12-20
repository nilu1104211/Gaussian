"""Confidence follows the target through FPS, nearest-neighbour assignments and EMD."""
from copy import deepcopy
from itertools import islice
import math

import numpy as np
import torch
import torch.nn.functional as F


def reduce_points(values, weights):
    # One denominator for both streams. A fully weak patch must not regain unit weight.
    return (values * weights).sum() / weights.sum().clamp_min(1.0e-8)


def chamfer(pred, gt, w, nndistance):
    p, idx, t, _ = nndistance(pred.contiguous(), gt.contiguous())
    return 0.5 * (reduce_points(p, w.gather(1, idx.long())) + reduce_points(t, w))


def three_stage(stages, gt, w):
    from network.model_loss import nndistance
    from network.point_ops import furthest_point_sample

    ids = furthest_point_sample(gt.contiguous(), stages[0].shape[1]).long()
    sparse = gt.gather(1, ids[..., None].expand(-1, -1, 3))
    return chamfer(stages[0], sparse, w.gather(1, ids), nndistance) + sum(
        chamfer(p, gt, w, nndistance) for p in stages[1:]
    )


def dcd(pred, gt, w, distance):
    # PointPAD calc_dcd_full: T=1000, n_p=1, equal 1024-point sets.
    if pred.shape != gt.shape or gt.shape[:2] != w.shape:
        raise ValueError("PointPAD target/weight shape mismatch")
    d1, d2, i1, i2 = distance(gt.contiguous(), pred.contiguous())

    def direction(d, ids, confidence):
        ids = ids.long()
        counts = torch.zeros_like(d).scatter_add_(1, ids, torch.ones_like(d))
        penalty = 1 - torch.exp(-1000 * d) / (counts.gather(1, ids) + 1.0e-6)
        return reduce_points(penalty, confidence)

    return 0.5 * (direction(d1, i1, w) + direction(d2, i2, w.gather(1, i2.long())))


def flow_loss(error, w, indices):
    assigned = w.gather(1, indices.long())
    # Keep the original sum, including the scale of the final, shorter batch.
    return reduce_points(error.square().sum(1), assigned) * assigned.numel()


def flow_step(engine, batch):
    from models.utils import midpoint_interpolate_v2

    engine.optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        mid = midpoint_interpolate_v2(4, engine.native.as_channels(batch["input"]))
        goal = engine.native.as_channels(batch["gt"])
        t = 1 - torch.cos(torch.rand(len(mid), device=mid.device) * math.pi / 2)
        noisy = mid + 0.01 * torch.randn_like(mid)
        _, ix = engine.aligner(
            noisy.transpose(1, 2).contiguous(), goal.transpose(1, 2).contiguous(), 0.01, 100
        )
        if not ((ix >= 0) & (ix < goal.shape[2])).all():
            raise ValueError("Invalid PUFM EMD assignment")
        goal = goal.gather(2, ix.long().unsqueeze(1).expand(-1, 3, -1))
        query = t[:, None, None] * goal + (1 - t[:, None, None]) * noisy
    error = engine.net(query, mid, t) - (goal - noisy)
    loss = flow_loss(error, batch["weight"].to(mid.device), ix)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite flow loss")
    engine.scaler.scale(loss).backward()
    engine.scaler.step(engine.optimizer)
    engine.scaler.update()
    engine.ema.step_ema(engine.shadow, engine.net)
    return loss.item()


def pscu(stages, y, w, distance):
    losses = []
    for stage in stages[:3]:
        # Only targets query predictions, so no zero-weight target attracts a prediction.
        d = distance(y.contiguous(), stage.contiguous())[0]
        losses.append(((w * d).sum(1) / w.sum(1).clamp_min(1.0e-8)).mean())
    return 1000 * (sum(losses) + stages[3].square().mean())


def curve_l3(pred, target, w, ids, radius, inv_radius, quantiles):
    from fluid7_curvature import fit, neighborhood

    rows = torch.arange(len(target), device=target.device)[:, None]
    with torch.no_grad():
        centers = target[rows, ids.clamp_min(0)]
        # Excluded sites may be input context, but may not enter the target surface fit.
        active = target.masked_fill((w <= 0).unsqueeze(-1), 1.0e3)
        gt, mask, n = neighborhood(active, centers, radius)
        mean = (gt * mask.unsqueeze(-1)).sum(-2) / n.clamp_min(1).unsqueeze(-1)
        centered = (gt - mean.unsqueeze(-2)) * mask.unsqueeze(-1)
        _, axes = torch.linalg.eigh(centered.transpose(-2, -1) @ centered)
        basis = axes[..., [1, 2, 0]]
        truth, valid = fit(gt, mask, basis, n)
        truth = truth * inv_radius[:, None]
        confidence = w[rows, ids.clamp_min(0)]
        valid = valid & (ids >= 0) & (confidence > 0)
    delta, mask, n = neighborhood(pred, centers, radius)
    estimate, ok = fit(delta, mask, basis, n)
    err = estimate * inv_radius[:, None] - truth
    penalty = F.smooth_l1_loss(err, torch.zeros_like(err), reduction="none")
    missing = (
        1
        + torch.linalg.vector_norm(delta[:, :, 11], dim=-1)
        + F.smooth_l1_loss(truth, torch.zeros_like(truth), reduction="none")
    )
    low, high = quantiles
    factor = (
        ((truth - low) / (high - low)).clamp(0, 1) if high - low > 1.0e-12 else torch.full_like(truth, 0.5)
    )
    penalty = torch.where(ok, penalty * (1 + torch.where(err < 0, factor, 1 - factor)), missing)
    return reduce_points(penalty, confidence * valid), (valid & ok).sum()


def b_terms(net, batch, geom):
    device = next(net.parameters()).device
    points, gt, w = (batch[k].to(device) for k in ("input", "gt", "weight"))
    stages = net(points.transpose(1, 2))
    cd = three_stage(stages, gt, w)
    idx = batch["patch_index"]
    meta = (geom[k][idx].to(device) for k in ("indices", "radius", "inv_metric_radius"))
    curve, fits = curve_l3(stages[-1], gt, w, *meta, geom["quantiles"])
    return cd, curve, fits


def calibrate(net, loader, geom):
    from retrain_worker import rng_state, restore_rng
    from retrain_common import stable_seed

    original, rng = deepcopy(net.state_dict()), rng_state()
    flags = [(p, p.requires_grad) for p in net.parameters()]
    gen = loader.generator.get_state()
    try:
        net.requires_grad_(False)
        net.refinement_stage.requires_grad_(True)
        loader.generator.manual_seed(stable_seed(42, "fluid8-calibration"))
        params = tuple(net.refinement_stage.parameters())
        ratios = []
        for batch in islice(loader, 16):
            cd, curve, fits = b_terms(net, batch, geom)
            if not fits.item():
                continue
            norms = []
            for term in (cd, curve):
                grads = torch.autograd.grad(term, params, retain_graph=(term is cd))
                norms.append(torch.stack([g.detach().norm() for g in grads]).norm().item())
            if min(norms) <= 0 or not np.isfinite(norms).all():
                raise FloatingPointError("Invalid weighted L3 gradient norms")
            ratios.append(norms[0] / norms[1])
        if not ratios:
            raise ValueError("No usable fits in L3 calibration")
        return float(0.10 * np.median(ratios))
    finally:
        net.load_state_dict(original)
        for p, flag in flags:
            p.requires_grad_(flag)
        loader.generator.set_state(gen)
        restore_rng(rng)
