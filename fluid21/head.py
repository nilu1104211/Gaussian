"""Learn residual gains around the exact Fluid20 support_rank output."""
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

from fluid20.features import geometry
from fluid20.refine import N, adjust, conserve, cross, describe, surface, validate
from fluid20.simple import redistribute
from fluid20_cross.refine import radial_weights

FORMAT = "fluid21-geometry-v1"
FEATURES = 18


def prepare(raw, candidates, ids, weights):
    """Detached proposals, computed once per B frame. This function accepts no labels."""
    validate(raw)
    if (candidates is None or ids is None or candidates.dtype != np.float32
            or not np.isfinite(candidates).all()):
        raise ValueError("Missing or invalid B50 candidate pool")
    gains, step, boundary = describe(raw, weights, candidates, ids)
    f, normal, h, x, over = geometry(raw)
    tangent = adjust(boundary)
    moved = redistribute(boundary, tangent, gains[:, :1])
    base = conserve(raw, moved)
    local = surface(boundary, gains, tangent)
    delta = cross(local, step).astype("f8") - moved
    rank = radial_weights(base, delta)["support_rank"][:, None]
    proposal = base.copy()
    proposal[N:] = base[N:] + rank*delta[N:]
    initial = conserve(base, proposal)

    # Directional proposals are evaluated at the inherited tangent endpoint.
    # A rejected projection can undo a tangent move, not a normal correction.
    rolled_back = (local[N:] == boundary[N:]).all(1, keepdims=True)
    dt = (moved[N:] - boundary[N:]) * np.where(rolled_back, 1-rank, 1.)
    dn = (local[N:] - moved[N:]) * rank * (~rolled_back)
    dc = step*rank

    # Same nearest foreign-patch rule as Fluid20, with evidence for the new gates.
    p = raw[N:].astype("f8")
    d, nn_ids = cKDTree(candidates).query(p, k=12)
    foreign = nn_ids//1024 != (ids//1024)[:, None]
    other = candidates[nn_ids[np.arange(len(p)), foreign.argmax(1)]].astype("f8")
    diff = other-p
    dist = np.linalg.norm(diff, axis=1)
    valid = foreign.any(1) & (dist <= h) & (d[:, 1] > 0)
    height = np.abs(np.sum(diff*normal, axis=1))
    witness = other - np.clip(other, x.min(0), x.max(0))
    support = np.clip(np.sign(over)*witness/np.maximum(np.abs(over), 1.e-12), 0., 1.)
    support[~valid] = 0.
    if np.any(dc[~valid] != 0.):
        raise ValueError("A cross-patch proposal has no valid counterpart")
    features = np.c_[f, valid, np.where(valid, dist/h, 0.), np.where(valid, height/h, 0.),
                     np.linalg.norm(dn, axis=1)/h, rank, support]
    if features.shape != (6144, FEATURES) or not np.isfinite(features).all():
        raise ValueError("Invalid refinement features")
    return tuple(torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
                 for a in (initial, features, dt, dn, dc, np.abs(over)))


class GeometryHead(nn.Module):
    """Trainable tangent, normal, cross-patch and three boundary controls on CPU."""

    def __init__(self, weights):
        super().__init__()
        w, b = (torch.as_tensor(a, dtype=torch.float32).clone() for a in weights)
        if w.shape != (2, 10) or b.shape != (2,) or not torch.isfinite(w).all() or not torch.isfinite(b).all():
            raise ValueError("Expected the two Fluid20 gains")
        self.register_buffer("initial_w", w)
        self.register_buffer("initial_b", b)
        self.gain = nn.Linear(10, 2)
        self.cross = nn.Linear(FEATURES, 1)
        self.boundary = nn.Linear(FEATURES, 3)
        with torch.no_grad():
            self.gain.weight.copy_(w)
            self.gain.bias.copy_(b)
            for layer in (self.cross, self.boundary):
                layer.weight.zero_()
                layer.bias.zero_()

    def controls(self, f):
        # Center at the previous logits. The old normal tanh is near saturation.
        # Scaling the inherited displacement preserves a usable gradient at step zero.
        logits = F.linear(f[:, :10], self.gain.weight-self.initial_w,
                          self.gain.bias-self.initial_b)
        return .5*logits.tanh(), self.cross(f).tanh(), self.boundary(f).tanh()

    def forward(self, prep):
        seed, f, dt, dn, dc, excess = prep
        obs, p = seed[:N], seed[N:]
        gain, cross_gain, correction = self.controls(f)
        shift = gain[:, :1]*dt + gain[:, 1:]*dn + cross_gain*dc
        # Only the incremental surface motion is centered. A point without
        # proposals is never recruited to compensate for another point.
        active = ((dt != 0) | (dn != 0) | (dc != 0)).any(1, keepdim=True)
        mean = shift.sum(0) / active.sum().clamp_min(1)
        q = p + (shift-mean)*active
        # An axis can retract to the observations or relax toward the original
        # extension. No terminal fixed Half box can erase the size gradient.
        outside = q - torch.clamp(q, min=obs.amin(0), max=obs.amax(0))
        amount = outside.abs()
        limit = torch.maximum(excess, amount)
        kept = torch.minimum((amount - correction*limit).clamp_min(0.), limit)
        y = q + outside.sign()*(kept-amount)
        return torch.cat((obs, y), 0)

    def prior(self):
        return tuple(v.detach().cpu().numpy().copy() for v in (self.initial_w, self.initial_b))
