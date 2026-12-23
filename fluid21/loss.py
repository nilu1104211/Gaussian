"""Training-only supervision for the frozen-backbone Phys-Liquid refinement."""
import numpy as np
from scipy.spatial import cKDTree
import torch

from fluid20.refine import N


def _unit(points):
    centered = points - points.mean(dim=0, keepdim=True)
    radius = torch.linalg.vector_norm(centered, dim=1).amax()
    if not torch.isfinite(radius) or radius <= 1.e-12:
        raise ValueError("Degenerate point cloud")
    return centered / radius


def prepare_target(row):
    """Cache training labels separately from all inputs used for inference."""
    gt = _unit(torch.from_numpy(row["gt"]))
    points = gt.numpy().astype(np.float64)
    neighbors = cKDTree(points).query(points, k=13)[1][:, 1:]
    patches = points[neighbors]
    patches -= patches.mean(axis=1, keepdims=True)
    eig, axes = np.linalg.eigh(patches.transpose(0, 2, 1) @ patches)
    # A plane needs two independent tangent directions and a distinct normal.
    # Collinear, collapsed and isotropic neighborhoods receive near-zero weight.
    confidence = np.clip((eig[:, 1]-eig[:, 0])/np.maximum(eig[:, 2], 1.e-12), 0., 1.)
    weighted = axes[:, :, 0]*np.sqrt(confidence[:, None])
    row["loss_target"] = (gt, torch.from_numpy(weighted.astype(np.float32)),
                          torch.as_tensor(row["span"], dtype=torch.float64))


def loss_terms(pred, row):
    """Unscaled CD, reliability-weighted point-to-plane MSE, calibrated span RMSE."""
    gt, weighted_normals, span = row["loss_target"]
    p = _unit(pred)
    # Reassign neighbors every forward pass, differentiating distances only.
    q = p.detach().numpy()
    i = torch.from_numpy(cKDTree(gt.numpy()).query(q)[1])
    j = torch.from_numpy(cKDTree(q).query(gt.numpy())[1])
    delta = p - gt[i]
    cd = delta.square().sum(1).mean() + (gt-p[j]).square().sum(1).mean()
    height = (delta[N:]*weighted_normals[i[N:]]).sum(1)
    surface = height.square().mean()

    # Use the original coordinates and the same sequence calibration as validation.
    # Smoothing keeps the derivative finite at zero and bounds the residual
    # gradient norm by 1/sqrt(3) even when an entire component was missed.
    extent = pred.amax(0).double() - pred.amin(0).double()
    residual = extent*float(row["factor"]) - span
    eps = 1.e-8
    size = (residual.square().mean() + eps**2).sqrt() - eps
    return torch.stack((cd, surface, size.to(pred.dtype)))
