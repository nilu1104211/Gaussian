"""Losses and gradient calibration for the three independent Fluid10 runs."""
from copy import deepcopy
from itertools import islice

import numpy as np
import torch

from train_fluid import restore_rng, rng_state, stable_seed, three_stage_cd
from fluid7_curvature import curvature_loss
from fluid10_direction import pair_support


PAIR_FRACTION = .05
CALIBRATION_BATCHES = 16
SCAN_LIMIT = 128


def terms(args, net, batch, geom, criterion):
    device = args.device
    target = batch["gt"].to(device)
    stages, aux = net(batch["input"].to(device).transpose(1, 2), return_aux=True)
    cd = three_stage_cd(stages, target, batch["radius"].to(device), criterion)
    idx = batch["patch_index"]
    curve, counts = curvature_loss(args.arm, stages[-1], target, geom["indices"][idx].to(device),
                                  geom["radius"][idx].to(device), geom["inv_metric_radius"][idx].to(device),
                                  geom["quantiles"])
    risk, spacing = aux["risk"], aux["spacing"].detach()
    zero = counts.new_zeros(())
    if args.pair:
        active = risk & batch["pair_valid"].to(device)
        pair, outside = pair_support(aux["pair"], batch["pair_center"].to(device),
                                     batch["pair_radius"].to(device), batch["pair_h"].to(device), active)
        eligible = active.sum()
    else:
        pair, eligible, outside = cd.new_zeros(()), zero, zero
    stats = torch.stack((risk.sum(), risk.any(dim=1).sum(), eligible, outside, (outside > 0).long()))
    return cd, curve, pair, counts, stats, (spacing * risk).sum()


def shared_params(net):
    # Both losses reach the shared 128->64 block, including when the spacing head is new.
    return tuple(net.upsampling_stage_2.param_head[-3].parameters())


def grad_ratio(net, base, pair):
    norms = []
    for loss in (base, pair):
        grads = torch.autograd.grad(loss, shared_params(net), retain_graph=True)
        norms.append(torch.stack([g.detach().norm() for g in grads]).norm().item())
    if not np.isfinite(norms).all():
        raise FloatingPointError(f"Nonfinite shared-head calibration gradients: {norms}")
    return norms[0] / norms[1] if min(norms) > 1e-12 else None


def pair_weight(ratios):
    return float(PAIR_FRACTION * np.median(ratios)) if ratios else 0.


def calibrate_pair(args, net, loader, geom, criterion, curve_weight):
    """Use unchanged shuffled training batches only. Restore BN, RNG and gradient flags."""
    initial, rng = deepcopy(net.state_dict()), rng_state()
    flags = [(p, p.requires_grad) for p in net.parameters()]
    generator_state = loader.generator.get_state()
    ratios, scanned, total = [], 0, np.zeros(5, dtype=np.int64)
    try:
        net.requires_grad_(False)
        for p in shared_params(net):
            p.requires_grad_(True)
        loader.generator.manual_seed(stable_seed(args.seed, "fluid10-pair-calibration"))
        for batch in islice(loader, SCAN_LIMIT):
            cd, curve, pair, _, stats, _ = terms(args, net, batch, geom, criterion)
            scanned += 1
            values = stats.cpu().numpy()
            total += values
            if values[-1]:
                ratio = grad_ratio(net, cd + curve_weight * curve, pair)
                if ratio:
                    ratios.append(ratio)
            del cd, curve, pair
            if len(ratios) == CALIBRATION_BATCHES:
                break
        return dict(scanned=scanned, risk_parents=int(total[0]), risk_patches=int(total[1]),
                    eligible_parents=int(total[2]), outside_parents=int(total[3]), nonzero_batches=int(total[4]),
                    gradient_ratios=ratios, lambda_pair=pair_weight(ratios))
    finally:
        net.load_state_dict(initial)
        for p, enabled in flags:
            p.requires_grad_(enabled)
        loader.generator.set_state(generator_state)
        restore_rng(rng)
