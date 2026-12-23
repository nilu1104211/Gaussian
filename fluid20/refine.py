"""Inference-only geometry after anchored FPS. Inputs contain no labels or metadata."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from weld5c_tune.post import adjust
from weld5c_tune.surface_post import _project, retract

N = 2048
ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "compare/phys-liquid-runs/fluid19-v1/fluid/refine/best.pth"


def gain_weights(path=DEFAULT):
    """Read only the two learned gains. Neither the old head nor the backbone is edited."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["config"]["dataset"] != "fluid" or ck["epoch"] != 20:
        raise ValueError("Expected the fluid19 validation-selected fluid head")
    layer = ck["head"]
    return tuple(layer["gates."+k][3:].detach().numpy().copy() for k in ("weight","bias"))


def validate(cloud):
    if (cloud.shape != (8192, 3) or cloud.dtype != np.float32 or not np.isfinite(cloud).all()):
        raise ValueError("Expected finite float32 anchored B output, shape (8192, 3)")


def conserve(raw, proposed):
    """Keep observed samples and outer radius, cancel net drift of the moving points.

    Projection onto zero-sum translations with an active set of fixed points.
    The center and support radius always refer to the original B output.
    No rescaling or moving the input to compensate for the new samples.
    """
    validate(raw)
    validate(proposed)
    if not np.array_equal(raw[:N], proposed[:N]):
        raise ValueError("Observed samples moved")
    center = raw.mean(0, dtype=np.float64)
    radius = np.linalg.norm(raw-center, axis=1)
    outer = radius.max()
    p = raw[N:].astype(np.float64)
    d = proposed[N:] - p
    active = np.any(d != 0, axis=1) & (radius[N:] < outer)
    result = raw.copy()
    while active.any():
        idx = np.flatnonzero(active)
        delta = d[idx]
        y = (p[idx] + (delta - delta.mean(0))).astype(np.float32)
        outside = np.linalg.norm(y-center, axis=1) > outer
        if not outside.any():
            result[N+idx] = y
            break
        active[idx[outside]] = False
    return result


def describe(raw, weights, candidates=None, indices=None):
    """Obtain T5/normal gains, and a matched point from another block if available."""
    validate(raw)
    obs = raw[:N].astype(np.float64)
    q = raw.astype(np.float64)
    p = q[N:]
    ds, kk = cKDTree(q).query(p, k=13)
    h = max(np.median(ds[:, -1])*np.sqrt(np.pi/12), 1e-10)
    rel = q[kk[:, 1:]] - p[:, None]
    rel -= rel.mean(axis=1, keepdims=True)
    ev, axes = np.linalg.eigh(rel.transpose(0, 2, 1) @ rel)
    normal = axes[:, :, 0]
    over = p - np.clip(p, obs.min(0), obs.max(0))
    features = np.c_[np.abs(over)/h, np.abs(normal), ds[:, 1]/h, ds[:, -1]/h,
                     cKDTree(obs).query(p)[0]/h, ev[:, 0]/np.maximum(ev[:, 1],1e-10)]
    w, b = weights
    gains = 1 + .5*np.tanh(features.astype(np.float32) @ w.T + b)
    if candidates is None and indices is None:
        return gains, None, None
    if (candidates is None or indices is None or candidates.shape != (24576, 3)
            or indices.shape != (6144,) or not np.issubdtype(indices.dtype, np.integer)
            or indices.min() < 0 or indices.max() >= len(candidates)
            or np.unique(indices).size != len(indices)
            or not np.array_equal(candidates[indices], p)):
        raise ValueError("Need original pre-FPS candidates and matching ordered FPS indices")
    d, ids = cKDTree(candidates).query(p, k=12)
    foreign = ids//1024 != (indices//1024)[:, None]
    other = candidates[ids[np.arange(len(p)), foreign.argmax(1)]].astype(np.float64)
    offset = other-p
    valid = foreign.any(1) & (np.linalg.norm(offset,axis=1) <= h) & (d[:, 1] > 0)
    normal_step = np.clip(.25*(offset*normal).sum(1, keepdims=True), -.10*h, .10*h)*normal
    normal_step[~valid] = 0.
    # Only the part of a coordinate excursion NOT corroborated by the second
    # patch gets half retraction. Invalid matches fall back to the original Half.
    witness = other - np.clip(other, obs.min(0), obs.max(0))
    witness[~valid] = 0.
    supported = np.clip(np.sign(over)*witness, 0, np.abs(over))
    adaptive = raw.copy()
    adaptive[N:] = p - .5*(over-np.sign(over)*supported)
    return gains, normal_step, adaptive


def surface(points, gains, tangent=None):
    """Evaluate the quadratic height at the actual learned tangent endpoint."""
    if tangent is None:
        tangent = adjust(points)
    base = points[N:].astype(np.float64)
    moved = points.copy()
    moved[N:] = base + gains[:, :1]*(tangent[N:]-base)
    projected = _project(points, moved)
    t = moved[N:].astype(np.float64)
    y = (t + gains[:, 1:]*(projected[N:]-t)).astype(np.float32)
    lo, hi = points.min(0), points.max(0)
    # _project may have rejected the proposal and put the original point back.
    reject = (projected[N:]==points[N:]).all(1) | ((y<lo)|(y>hi)).any(1)
    result = points.copy()
    result[N:] = np.where(reject[:,None], points[N:], y)
    return result


def cross(points, step):
    result = points.copy()
    result[N:] = points[N:] + step
    return result


def refine(raw, weights, *, boundary, candidates=None, indices=None):
    """Run once on the original pre-retraction B frame. See README for variants."""
    gains, step, adaptive = describe(raw, weights, candidates, indices)
    if boundary == "half":
        r = retract(raw, .5)
    elif boundary == "adaptive" and step is not None:
        r = adaptive
    else:
        raise ValueError("Use half, or adaptive with cross-patch data")
    local = surface(r, gains)
    return conserve(raw, local if step is None else cross(local, step))
