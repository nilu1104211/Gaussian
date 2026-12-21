"""Additional one-way coverage term for trusted, non-input reference positions."""
import h5py
import numpy as np
import torch


def held_out(data, root):
    """Match WeldTrain's two input streams exactly, including short smoke runs."""
    raw, repaired = data.sizes
    with h5py.File(root / "train/local_4x.h5") as f:
        a = np.concatenate((f["input_indices"][:raw], f["patch_input_indices"][:repaired]))
    ids = torch.from_numpy(a.astype(np.int64))
    if ids.shape != (len(data), 256) or not torch.equal(
        data.y.gather(1, ids[..., None].expand(-1, -1, 3)), data.x
    ):
        raise ValueError("Input and target indices disagree")
    mask = torch.ones_like(data.weight, dtype=torch.bool).scatter_(1, ids, False)
    if not (mask.sum(1) == 768).all():
        raise ValueError("Expected 768 non-input sites per patch")
    return mask


@torch.no_grad()
def tangent_info(x, gt):
    """Local tangent planes from input only. Degenerate or isotropic neighborhoods get no boost."""
    # 12 nearest input neighbors around each reference. No target normals are needed.
    centers = torch.arange(len(x), device=x.device)[:, None, None]
    chunks = []
    for y in gt.split(128, dim=1):
        dist, ids = torch.cdist(y, x).topk(12, dim=2, largest=False, sorted=True)
        q = x[centers, ids]
        q = q - q.mean(2, keepdim=True)
        chunks.append((q.transpose(-1, -2) @ q, dist[..., 0]))
    cov = torch.cat([c for c, _ in chunks], dim=1)
    gap = torch.cat([d for _, d in chunks], dim=1)
    # Stay below the 65,535-matrix batch boundary on older cuSOLVER versions.
    parts = [torch.linalg.eigh(c) for c in cov.split(16, dim=0)]
    eig, axes = (torch.cat(group, dim=0) for group in zip(*parts))
    confidence = ((eig[..., 1] - eig[..., 0]) / eig[..., 2].clamp_min(1e-10)).clamp(0, 1)
    return axes[..., 0], confidence, gap


def coverage(pred, gt, weights, held, normal, confidence, gap):
    from network.point_ops import nearest_indices

    # Assignments are discrete. Backpropagate through the selected output coordinates.
    with torch.no_grad():
        idx = nearest_indices(gt, pred, chunk_size=128)
        valid = weights * held
        # Bounded emphasis on holes. Keep zero-weight and input sites out of the loss.
        mean_gap = (gap * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1e-8)
        emphasis = (gap / mean_gap.clamp_min(1e-8)).clamp(0.5, 2.0)
        w = valid * emphasis
    delta = pred.gather(1, idx[..., None].expand(-1, -1, 3)) - gt
    sq = delta.square().sum(-1)
    tangent_sq = (sq - (delta * normal).sum(-1).square()).clamp_min(0)
    # The full 3D error retains a normal constraint. All patches share one denominator.
    return ((sq + confidence * tangent_sq) * w).sum() / w.sum().clamp_min(1e-8)
