"""4x LGSur-Net adapter for normalized XYZ patches and single-frame inference."""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import torch

from .ops import fps, load_without, pointnet2


SOURCE = Path(__file__).resolve().parents[1] / "n_compare" / "LGSur-Net-main"
RATIO = 4
PATCH = 256
CENTERS = 24
INFER_BATCH = 8
LR = 1e-4
MIN_LR = 1e-5
WARMUP = 30 / 400


@lru_cache(maxsize=1)
def _model():
    pointnet2()  # Load the existing PSCU binary before PU.py imports pointnet2_ops.
    return load_without(SOURCE / "model/PU.py", "_fluid23_lg_model",
                        "from timm.models.layers import DropPath", explicit_cross=True)


@lru_cache(maxsize=1)
def _losses():
    return load_without(SOURCE / "util/loss.py", "_fluid23_lg_loss",
                        "from sklearn.neighbors import KDTree")


def build():
    net = _model().PURBF_normal_10(base_num=4, grid_scale_ratio=0.05, train_up_ratio=RATIO)
    # Checkpoint the FPS-generated UV table as well as the two meshgrid views.
    # Materialize the latter so state_dict loads never write to overlapping storage.
    for name in ("uv_set", "base_cen_u", "base_cen_v"):
        value = getattr(net, name).detach().contiguous()
        delattr(net, name)
        net.register_buffer(name, value)
    return net.cuda()


def optim(net):
    return torch.optim.Adam(net.parameters(), lr=LR)


def lr_at(progress):
    """Use LGSur-Net's warmup fraction and cosine floor at training-step resolution."""
    if progress < WARMUP:
        return LR * progress / WARMUP
    phase = (progress - WARMUP) / (1.0 - WARMUP)
    return MIN_LR + (LR - MIN_LR) * 0.5 * (1.0 + math.cos(math.pi * phase))


@torch.no_grad()
def _normals(target):
    # The upstream sampling script estimates normals on dense points with k=20.
    # Our HDF5 stores only XYZ. Fit a plane per local 20-neighborhood (including
    # self). The original loss is invariant to the sign of its least-variance axis.
    idx = torch.cdist(target, target, compute_mode="donot_use_mm_for_euclid_dist").topk(
        20, largest=False, sorted=False).indices
    near = target[torch.arange(len(target), device=target.device)[:, None, None], idx]
    near -= near.mean(dim=2, keepdim=True)
    _, eigvecs = torch.linalg.eigh(near.transpose(-1, -2) @ near)
    return eigvecs[..., 0].transpose(1, 2).contiguous()


def _forward(net, obs):
    result = net(obs.transpose(1, 2).contiguous(), up_ratio=RATIO)
    if result["dense_pc"].shape != (len(obs), 3, PATCH * RATIO):
        raise ValueError("LGSur-Net returned an unexpected 4x patch shape")
    return result


def loss(net, obs, target):
    if (obs.ndim != 3 or obs.shape[1:] != (PATCH, 3)
            or target.shape != (len(obs), PATCH * RATIO, 3)
            or obs.dtype != torch.float32 or target.dtype != torch.float32):
        raise ValueError("LGSur-Net expects float32 XYZ patches with 256 inputs and 1024 targets")
    normal = _normals(target)
    out = _forward(net, obs)
    losses = _losses()
    cd, i, j = losses.cd_loss(out["dense_pc"], target.transpose(1, 2), 1.0)
    normal_loss = losses.abs_dense_normal_loss(out["dense_n"], normal, i, j, 1.0)
    return 100 * cd + normal_loss


@torch.no_grad()
def predict_with_stats(net, obs, frame_seed):
    """No upstream frame runner. Use 24 overlapping 256-point patches and ordinary FPS."""
    if obs.shape != (2048, 3) or obs.dtype != torch.float32:
        raise ValueError("Expected one float32 frame of 2048 XYZ points")
    centers = fps(obs, CENTERS, frame_seed)
    idx = torch.cdist(centers, obs, compute_mode="donot_use_mm_for_euclid_dist").topk(
        PATCH, largest=False).indices
    patches = obs[idx]
    mean = patches.mean(dim=1, keepdim=True)
    centered = patches - mean
    radius = centered.norm(dim=-1, keepdim=True).amax(dim=1, keepdim=True)
    if not (radius > 0).all():
        raise ValueError("Degenerate LGSur-Net input patch")
    # PU.py draws the UV-row indices with CPU torch.randint, including in eval.
    # Keep those draws frame-local and independent of previous evaluation calls.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(frame_seed))
        outputs = [_forward(net, batch)["dense_pc"].transpose(1, 2)
                   for batch in (centered / radius).split(INFER_BATCH)]
    pool = (torch.cat(outputs) * radius + mean).reshape(-1, 3).contiguous()
    return fps(pool, len(obs) * RATIO, frame_seed), dict(native_points=len(pool), passes=len(outputs))
