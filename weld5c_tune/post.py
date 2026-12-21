"""Validation and test diagnostic only. Frozen scheme C particle adjustment."""
import numpy as np
from scipy.spatial import cKDTree


def adjust(y):
    """Five fixed steps. Only the new 6,144 points may move."""
    # Fixed observations. Correct tangential crowding only where the local fan is closed.
    # Robust global spacing from the 12-neighbor radius of the output itself.
    a = y.astype(float)
    ref = a[2048:].copy()
    d, idx = cKDTree(a).query(ref, k=13)
    h = np.median(d[:, -1]) * np.sqrt(np.pi / 12)
    offset = a[idx[:, 1:]] - ref[:, None]
    cent = offset - offset.mean(1, keepdims=True)
    ev, axes = np.linalg.eigh(cent.transpose(0, 2, 1) @ cent)
    n = axes[:, :, 0]
    uv = offset @ axes[:, :, 1:]
    angle = np.sort(np.arctan2(uv[:, :, 1], uv[:, :, 0]), axis=1)
    gap = np.diff(np.c_[angle, angle[:, 0] + 2 * np.pi], axis=1).max(1)
    # Matched or predicted rim points are not pushed outward.
    free = np.clip((np.pi - gap) / 1.10, 0, 1) * np.clip(
        1 - ev[:, 0] / np.maximum(ev[:, 1], 1e-12), 0, 1
    )
    for j in range(1, 6):
        p = a[2048:]
        if j > 1:
            d, idx = cKDTree(a).query(p, k=9)
        r = d[:, 1:9]
        q = idx[:, 1:9]
        force = np.maximum(h / np.maximum(r, 1e-9) - 1, 0)
        du = (force[:, :, None] * (p[:, None] - a[q])).sum(1) * 0.26
        delta = p - ref + free[:, None] * du
        delta -= (delta * n).sum(1, keepdims=True) * n
        lim = 0.48 * h
        a[2048:] = ref + delta * np.minimum(
            1, lim / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1.0e-9)
        )
    result = a.astype("f4")
    if not np.array_equal(y[:2048], result[:2048]) or not np.isfinite(result).all():
        raise ValueError("Invalid five-step output")
    return result
