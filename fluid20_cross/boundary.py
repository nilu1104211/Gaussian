"""Size-constrained post-FPS heads. One fixed envelope, selected by validation CD."""
import numpy as np
from scipy.spatial import cKDTree

from fluid20.refine import N, retract, validate
from .refine import variants

# Only the estimate of point position inside the same envelope changes.
MODES = ("box_rank", "box_cross", "box_tangent", "box_rank_local")


def project(raw, result, *, local=False):
    """Enforce the six Half limits from the unrefined prediction, once.

    Project to a box, keeping an extreme on each supporting plane. For the
    optional local variant, a boundary point may slide on the plane to retain
    its original distance to the centroid within one estimated point spacing.
    """
    validate(raw)
    validate(result)
    if not np.array_equal(raw[:N], result[:N]):
        raise ValueError("Changed observations")
    ref = retract(raw, .5)
    lo, hi = ref.min(0), ref.max(0)
    y = np.clip(result, lo, hi)
    # Each missing extremum is restored by the nearest generated coordinate.
    # If an observation already attains it, clipping has left it unchanged.
    for j in range(3):
        if y[:, j].min() > lo[j]:
            y[N + np.argmin(y[N:, j]), j] = lo[j]
        if y[:, j].max() < hi[j]:
            y[N + np.argmax(y[N:, j]), j] = hi[j]
    if local:
        center = raw.mean(0, dtype=np.float64)
        radii = np.linalg.norm(raw-center, axis=1)
        i = int(radii.argmax())
        pinned = (y[i] == lo) | (y[i] == hi)
        if i >= N and pinned.any() and not pinned.all() and not np.array_equal(y[i], raw[i]):
            v = y[i]-center
            free = ~pinned
            remaining = radii[i]**2 - v[pinned] @ v[pinned]
            length = np.linalg.norm(v[free])
            if length > 0 and remaining > length**2:
                v[free] *= np.sqrt(remaining)/length
                trial = (center+v).astype(np.float32)
                trial[pinned] = y[i, pinned]
                distances = cKDTree(raw).query(raw[N:], k=13)[0]
                h = np.median(distances[:, -1])*np.sqrt(np.pi/12)
                if (np.linalg.norm(trial.astype(np.float64)-raw[i]) <= h
                        and (trial >= lo).all() and (trial <= hi).all()):
                    y[i] = trial
    if (not np.array_equal(y[:N], raw[:N]) or not np.array_equal(y.min(0), lo)
            or not np.array_equal(y.max(0), hi)):
        raise ValueError("The final cloud must preserve the observations and all six Half limits")
    return y


def estimates(raw, candidates, indices, weights, *, modes=MODES, controls=False):
    mapping = {"box_rank": "support_rank", "box_cross": "support_cross",
               "box_tangent": "t5_gain_best", "box_rank_local": "support_rank"}
    needed = [mapping[m] for m in modes]
    if controls:
        needed += ["support_rank", "t5_gain_best"]
    outputs = variants(raw, candidates, indices, weights, modes=tuple(dict.fromkeys(needed)))
    results = {m: project(raw, outputs[mapping[m]], local=(m == "box_rank_local")) for m in modes}
    if controls:
        results.update(support_rank=outputs["support_rank"], t5_gain_best=outputs["t5_gain_best"])
    return results
