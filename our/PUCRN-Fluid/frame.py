"""Native overlapping patch inference with selectable full-frame merge."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from network.operations import fps_subsample, group_knn, normalize_point_batch


@torch.inference_mode()
def patch_candidates(net, observed):
    """Return normalized candidates and the affine transform for a single frame."""
    points = np.asarray(observed, dtype=np.float32)
    if points.shape != (2048, 3) or not np.isfinite(points).all():
        raise ValueError("Expected 2048 finite XYZ observations")
    center = points.mean(axis=0, keepdims=True)
    radius = max(float(np.linalg.norm(points - center, axis=1).max()), 1e-12)
    tensor = torch.as_tensor((points - center) / radius, device=next(net.parameters()).device).T[None]
    _, seeds = fps_subsample(tensor, 24)
    patches, _, _ = group_knn(256, seeds, tensor)
    candidates = []
    for patch in patches.unbind(2):
        local, origin, scale = normalize_point_batch(patch)
        candidates.append(net(local).transpose(1, 2) * scale + origin)
    return torch.cat(candidates, dim=2), center, radius


def boundary_support(observed, patches):
    """Confidence for candidates beyond or near an observed axial extreme.

    All distances use frame coordinates. A different overlapping patch must
    corroborate an extrapolation, and observed neighbors must support its height.
    """
    xyz = patches.reshape(-1, 3).astype(np.float64)
    tree = cKDTree(observed)
    # Estimate the local observation spacing, independent of candidate density.
    spacings = tree.query(observed, k=2)[0][:, 1]
    neighbors = tree.query(xyz, k=8)[1]
    spacing = np.maximum(np.median(spacings[neighbors], axis=1), 1e-8)
    margin = np.minimum(xyz - observed.min(0), observed.max(0) - xyz).min(1)
    edge_weight = np.clip(1.0 - margin / (2 * spacing), 0., 1.)
    quality = np.ones(len(xyz))
    for patch_id, block in enumerate(patches):
        start = patch_id * len(block)
        ids = start + np.flatnonzero(edge_weight[start:start + len(block)] > 0)
        if not len(ids):
            continue
        # Identical predictions in one patch cannot corroborate each other.
        outside = np.concatenate((xyz[:start], xyz[start + len(block):]))
        cross_distance = cKDTree(outside).query(xyz[ids])[0]
        local = observed[neighbors[ids]].astype(np.float64)
        center = local.mean(1)
        centered = local - center[:, None]
        covariance = centered.transpose(0, 2, 1) @ centered / local.shape[1]
        eigenvalues, vectors = np.linalg.eigh(covariance)
        normal_offset = np.abs(((xyz[ids] - center) * vectors[:, :, 0]).sum(1))
        # If a tangent plane is not identifiable, use cross-patch evidence alone.
        flat = (eigenvalues[:, 1] - eigenvalues[:, 0]) / np.maximum(eigenvalues[:, 2], 1e-16)
        plane_error = np.maximum(normal_offset - 2 * np.sqrt(eigenvalues[:, 0].clip(0)), 0)
        error = (cross_distance + flat.clip(0, 1) * plane_error) / spacing[ids]
        quality[ids] -= .75 * edge_weight[ids] * (1 - np.exp(-error ** 2))
    return quality


def anchored_fps(observed, candidates, total, quality=None):
    """Select by distance to the current output, optionally weighted by support."""
    needed = total - len(observed)
    if not 0 <= needed <= len(candidates) or not len(observed):
        raise ValueError("Invalid anchored FPS budget")
    if not needed:
        return observed.copy()
    xyz = np.asarray(candidates, dtype=np.float64)
    tree = cKDTree(xyz)
    nearest = cKDTree(observed).query(xyz)[0]
    if quality is not None and (quality.shape != nearest.shape or not np.isfinite(quality).all()
                                or np.min(quality) <= 0):
        raise ValueError("Candidate weights must have one positive finite value per point")
    ids = np.empty(needed, dtype=np.int64)
    for index in range(needed):
        chosen = nearest.argmax() if quality is None else (quality * nearest).argmax()
        distance = nearest[chosen]
        if distance <= 0:
            raise ValueError("Too few distinct candidate positions to fill the budget")
        ids[index] = chosen
        # A new center cannot improve a distance outside the current maximum.
        radius = distance if quality is None else nearest.max()
        nearby = tree.query_ball_point(xyz[chosen], np.nextafter(radius, np.inf))
        nearby = np.asarray(nearby, dtype=np.intp)
        updated = np.linalg.norm(xyz[nearby] - xyz[chosen], axis=1)
        nearest[nearby] = np.minimum(nearest[nearby], updated)
        nearest[chosen] = 0
    return np.concatenate((observed, candidates[ids]), axis=0)


@torch.inference_mode()
def merge_frame(observed, prediction, mode):
    cloud, center, radius = prediction
    if mode == "fps":
        _, sampled = fps_subsample(cloud, 8192)
        return sampled[0].T.contiguous().cpu().numpy() * radius + center
    if mode in ("anchored", "supported"):
        candidates = cloud[0].T.contiguous().cpu().numpy() * radius + center
        quality = None
        if mode == "supported":
            quality = boundary_support(observed, candidates.reshape(-1, 1024, 3))
        return anchored_fps(observed, candidates, 8192, quality)
    raise ValueError(f"Unknown merge mode: {mode}")
