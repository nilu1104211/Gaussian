"""Merge local and cross-patch normal corrections without eroding exposed points."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from fluid20.refine import N, adjust, conserve, cross, describe, retract, surface, validate
from fluid20.simple import redistribute

RADIAL = ("support_symmetric", "support_rank", "support_rms")
MODES = ("support_cross", "half_hull", "support_hull", "support_outward", *RADIAL)
BASELINE = "t5_gain_best"


def radial_weights(base, delta):
    """Estimate the risk of further emptying the inside of a sampled surface.

    Use observed radii only. An outward normal update to an already interior
    point can increase the distance to the nearest sample throughout a cavity.
    The empirical radial CDF has no bandwidth or learned global length scale.
    """
    obs = base[:N].astype(np.float64)
    center = obs.mean(0)
    support = np.sort(np.sum((obs-center)**2, axis=1))
    p = base[N:].astype(np.float64)-center
    r2 = np.sum(p*p, axis=1)
    outward = np.sum((p + delta[N:])**2, axis=1) > r2
    rank = np.searchsorted(support, r2, side="right") / N
    return {
        "support_symmetric": rank,
        "support_rank": np.where(outward, rank, 1.),
        "support_rms": (~outward | (r2 >= support.mean())).astype(np.float64),
    }


def exposure(cloud, delta):
    """Mark exterior vertices and those moving into any incident supporting plane.

    The facet normals point outwards. No view direction, scene identifier, target
    surface or threshold for large/small objects is used. In lower dimension
    protect all points and keep the tangent solution.
    """
    try:
        hull = ConvexHull(cloud)
    except QhullError:
        frozen = np.ones(len(cloud), dtype=bool)
        return frozen, frozen.copy()
    exposed = np.zeros(len(cloud), dtype=bool)
    exposed[hull.vertices] = True
    faces = hull.simplices
    dot = np.einsum("fvc,fc->fv", delta[faces], hull.equations[:, :3])
    inward = np.zeros_like(exposed)
    inward[faces[dot < 0]] = True
    return exposed, inward


def _branch(raw, boundary, gains, step, prefix, requested):
    """Compute the old tangent estimate once, then only its residual height change."""
    tangent = adjust(boundary)
    moved = redistribute(boundary, tangent, gains[:, :1])
    base = conserve(raw, moved)
    results = {}
    if prefix == "half" and BASELINE in requested:
        results[BASELINE] = base
    if not any(mode.startswith(prefix + "_") for mode in requested):
        return results

    full = cross(surface(boundary, gains, tangent), step)
    if prefix + "_cross" in requested:
        results[prefix + "_cross"] = conserve(raw, full)
    # Remove the common boundary and tangent terms. Do not apply either twice.
    delta = full.astype(np.float64) - moved
    if prefix == "support" and requested.intersection(RADIAL):
        for name, weight in radial_weights(base, delta).items():
            if name in requested:
                proposed = base.copy()
                proposed[N:] = base[N:] + weight[:, None]*delta[N:]
                results[name] = conserve(base, proposed)
    if not {prefix + "_hull", prefix + "_outward"} & requested:
        return results
    fixed, inward = exposure(base, delta)
    for name, lock in (("hull", fixed), ("outward", inward)):
        mode = prefix + "_" + name
        if mode in requested:
            proposed = base.copy()
            ids = N + np.flatnonzero(~lock[N:])
            proposed[ids] = base[ids] + delta[ids]
            # A zero residual keeps locked points out of the drift compensation.
            results[mode] = conserve(base, proposed)
    return results


def variants(raw, candidates, indices, weights, *, modes=None):
    """Use the original B output and its selected pre-FPS candidates; no labels."""
    validate(raw)
    requested = (BASELINE, *MODES) if modes is None else tuple(modes)
    if not requested or set(requested).difference((BASELINE, *MODES)):
        raise ValueError("Unknown or empty refinement mode list")
    if (candidates is None or indices is None or candidates.dtype != np.float32
            or not np.isfinite(candidates).all()):
        raise ValueError("Expected a finite float32 candidate pool and aligned indices")
    w, b = weights
    if (w.shape != (2, 10) or b.shape != (2,) or not np.isfinite(w).all()
            or not np.isfinite(b).all()):
        raise ValueError("Invalid tangent/normal gains")
    gains, step, supported = describe(raw, weights, candidates, indices)
    want = set(requested)
    results = {}
    if BASELINE in want or "half_hull" in want:
        results.update(_branch(raw, retract(raw, .5), gains, step, "half", want))
    if any(m.startswith("support_") for m in want):
        results.update(_branch(raw, supported, gains, step, "support", want))
    return {name: results[name] for name in requested}
