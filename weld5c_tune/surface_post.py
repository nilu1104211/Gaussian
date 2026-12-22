"""Shared postprocessing for anchored B output, using only the frame's XYZ coordinates."""
import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .post import adjust
else:
    from post import adjust


def retract(points, fraction=0.125):
    """Shrink only the portion of each added coordinate outside the observed box.

    The first 2048 rows are the observations. Pass the raw anchored output before
    any Half correction. A fraction of 0 reproduces the unmodified output, while
    0.5 reproduces the original Half operation.
    """
    points = np.asarray(points)
    if points.shape != (8192, 3) or points.dtype != np.float32 or not np.isfinite(points).all():
        raise ValueError("Expected 8192 finite float32 XYZ points, with 2048 input points first")
    if not 0 <= fraction <= 1:
        raise ValueError("Retraction fraction must be between 0 and 1")
    result = points.copy()
    if fraction:
        observed, new = points[:2048], points[2048:]
        clipped = np.clip(new, observed.min(0), observed.max(0))
        result[2048:] = clipped + np.float32(1.0 - fraction) * (new - clipped)
    return result


def _terms(u, v):
    return np.stack([np.ones_like(u), u, v, u*u, u*v, v*v], axis=-1)


def _project(points, tangent):
    """Correct height after tangential redistribution, preserving the retracted spans."""
    cloud = points.astype(np.float64)
    ref = cloud[2048:]
    p = tangent[2048:].astype(np.float64)
    d, ids = cKDTree(cloud).query(ref, k=25)
    h = np.median(d[:, 12]) * np.sqrt(np.pi / 12)
    radius = np.maximum(d[:, -1], 1.e-10)
    offsets = (cloud[ids[:, 1:]] - ref[:, None]) / radius[:, None, None]
    centered = offsets - offsets.mean(1, keepdims=True)
    ev, axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    normal = axes[:, :, 0]
    basis = axes[:, :, [1, 2, 0]]
    u, v, z = (offsets @ basis).transpose(2, 0, 1)

    # Reduce the normal step on partial neighborhoods and poorly fitted surfaces.
    angle = np.sort(np.arctan2(v, u), axis=1)
    gap = np.diff(np.c_[angle, angle[:, 0] + 2*np.pi], axis=1).max(1)
    trust = np.clip((np.pi - gap) / 1.10, 0, 1) * np.clip(
        1 - ev[:, 0] / np.maximum(ev[:, 1], 1.e-12), 0, 1
    )
    design = _terms(u, v)
    trans = design.transpose(0, 2, 1)
    gram = trans @ design
    coef = np.linalg.solve(gram + np.eye(6)*1.e-6, trans @ z[:, :, None])[:, :, 0]
    fitted = np.einsum('nki,ni->nk', design, coef)
    residual = np.sqrt(np.mean((fitted - z)**2, 1)) * radius
    trust *= 1 / (1 + (residual / max(0.15*h, 1.e-10))**2)
    du, dv, dz = np.einsum('ni,nij->nj', (p - ref) / radius[:, None], basis).T
    target = np.sum(_terms(du, dv) * coef, axis=1)
    step = np.clip(0.25 * trust * (target - dz) * radius, -0.10*h, 0.10*h)
    output = tangent.copy()
    output[2048:] = p + step[:, None] * normal

    lo, hi = points.min(0), points.max(0)
    keep = ((points == lo) | (points == hi) | (output < lo) | (output > hi)).any(1)
    output[keep] = points[keep]
    if not np.isfinite(output).all() or not np.array_equal(points[:2048], output[:2048]):
        raise ValueError("Invalid surface correction or changed observations")
    if not np.array_equal(output.min(0), lo) or not np.array_equal(output.max(0), hi):
        raise ValueError("Surface correction changed the retracted spans")
    return output


def adjust_surface(points, *, fraction=0.125):
    """Apply weak boundary retraction, five tangent steps and local quadratic correction."""
    retracted = retract(points, fraction)
    return _project(retracted, adjust(retracted))
