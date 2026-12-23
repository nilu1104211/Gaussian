"""CPU geometry and differentiable version of the selected t5_gain inference path."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from .refine import N, adjust, conserve, gain_weights, retract, validate
from .simple import redistribute


FORMAT = "fluid20-t5-gain-v1"


def weights_from_snapshot(state):
    if state.get("format") != FORMAT or state["config"]["dataset"] != "fluid":
        raise ValueError("Expected a Fluid20 tangent gain checkpoint")
    w, b = (state[key].detach().cpu().numpy().copy() for key in ("weight", "bias"))
    if (w.shape != (2, 10) or b.shape != (2,) or w.dtype != np.float32 or b.dtype != np.float32
            or not np.isfinite(w).all() or not np.isfinite(b).all()):
        raise ValueError("Invalid Fluid20 gain weights")
    return w, b


def load_gains(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return weights_from_snapshot(state) if state.get("format") == FORMAT else gain_weights(path)


def geometry(raw):
    """The original ten descriptors, computed before any boundary correction."""
    validate(raw)
    q = raw.astype(np.float64)
    x, p = q[:N], q[N:]
    ds, kk = cKDTree(q).query(p, k=13)
    h = max(np.median(ds[:, -1])*np.sqrt(np.pi/12), 1e-10)
    rel = q[kk[:, 1:]] - p[:, None]
    rel -= rel.mean(axis=1, keepdims=True)
    ev, axes = np.linalg.eigh(rel.transpose(0, 2, 1) @ rel)
    normal = axes[:, :, 0]
    over = p - np.clip(p, x.min(0), x.max(0))
    feat = np.c_[np.abs(over)/h, np.abs(normal), ds[:, 1]/h, ds[:, -1]/h,
                 cKDTree(x).query(p)[0]/h, ev[:, 0]/np.maximum(ev[:, 1], 1e-10)]
    return feat.astype(np.float32), normal, h, x, over


def prepare(raw):
    half = retract(raw, .5)
    return geometry(raw)[0], half, adjust(half)


def predict(raw, prep, weights):
    """Exactly the same arithmetic as fluid20.inference.apply for t5_gain."""
    f, half, tangent = prep
    w, b = weights
    gain = 1 + .5*np.tanh(f @ w.T + b)
    return conserve(raw, redistribute(half, tangent, gain[:, :1]))


def train_cloud(raw, prep, layer):
    """Only gain and accepted displacements receive gradients. Masks are discrete."""
    features, half, tangent = map(torch.from_numpy, prep)
    ref = torch.from_numpy(raw)
    gain = 1 + .5*layer(features).tanh()
    p = half[N:].double()
    y = (p + gain * (tangent[N:] - p)).float()
    lo, hi = half.amin(0), half.amax(0)
    locked = ((p == lo) | (p == hi) | (y < lo) | (y > hi)).any(1)
    proposal = torch.where(locked[:, None], half[N:], y)
    center = ref.double().mean(0)
    radius = torch.linalg.vector_norm(ref.double() - center, dim=1)
    old = ref[N:].double()
    d = proposal.double() - old
    active = (d.detach() != 0).any(1) & (radius[N:] < radius.max())
    while active.any():
        ids = torch.where(active)[0]
        step = d[ids]
        points = (old[ids] + (step - step.mean(0))).float()
        bad = torch.linalg.vector_norm(points.detach().double() - center, dim=1) > radius.max()
        if not bad.any():
            return ref.index_copy(0, ids+N, points)
        active[ids[bad]] = False
    return ref + 0*gain.sum()


def cd_loss(raw, prep, target, layer):
    """Independently normalize both clouds, then backpropagate through NN distances."""
    def unit(y):
        z = y - y.mean(0, keepdim=True)
        return z / torch.linalg.vector_norm(z, dim=1).amax().clamp_min(1e-12)

    p = unit(train_cloud(raw, prep, layer))
    gt = unit(torch.from_numpy(target))
    q = p.detach().numpy()
    i = torch.from_numpy(cKDTree(gt.numpy()).query(q)[1])
    j = torch.from_numpy(cKDTree(q).query(gt.numpy())[1])
    return (p-gt[i]).square().sum(1).mean() + (gt-p[j]).square().sum(1).mean()
