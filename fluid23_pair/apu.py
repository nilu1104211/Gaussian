"""APU-SMOG 4x patch training and geodesic whole-frame inference."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
import yaml
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .ops import fps, load_without, pointnet2

SOURCE = Path(__file__).resolve().parents[1] / "n_compare/apusmog-main"
PATCHES = 48
PATCH_BATCH = 4


@lru_cache(maxsize=1)
def _config():
    sections = yaml.safe_load((SOURCE / "configs/apusmog_pu1k.yaml").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**{k: v for section in sections.values() for k, v in section.items()})
    if (cfg.loss != ["augmchamfer"] or cfg.loss_upsampling != ["proj"]
            or cfg.upsampling_factor != 4 or cfg.num_pts_patches != 256
            or cfg.scale_aug or cfg.trans_aug):
        raise ValueError("Unexpected APU-SMOG training configuration")
    return cfg


@torch.no_grad()
def _knn(k, xyz, new_xyz, offset, new_offset):
    """Return flat, global indices for the upstream equal-length patch batches."""
    b = offset.numel()
    n, m = len(xyz) // b, len(new_xyz) // b
    bases = torch.arange(b, device=xyz.device)
    if (not torch.equal(offset, (bases + 1) * n)
            or not torch.equal(new_offset, (bases + 1) * m)):
        raise ValueError("APU-SMOG requires equal-length patches")
    dist, idx = torch.cdist(new_xyz.view(b, m, 3), xyz.view(b, n, 3),
                            compute_mode="donot_use_mm_for_euclid_dist").topk(k, largest=False)
    return (idx + bases[:, None, None] * n).reshape(-1, k).int(), dist.reshape(-1, k)


@lru_cache(maxsize=1)
def _upstream():
    # Keep the generic absolute import names private to this loading step.
    p2 = pointnet2()
    roots = {"models", "utils", "third_party", "optimizer", "engine"}
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.partition(".")[0] in roots}
    sys.path.insert(0, str(SOURCE))
    try:
        utils = ModuleType("utils")
        utils.__path__ = [str(SOURCE / "utils")]
        sys.modules["utils"] = utils
        import third_party.pointnet2
        third_party.pointnet2.pointnet2_utils = p2
        key = "third_party.lib_pointtransformer.pointops.functions.pointops"
        ops = load_without(SOURCE / "third_party/lib_pointtransformer/pointops/functions/pointops.py",
                           key, "import pointops_cuda")
        ops.knnquery = _knn
        from models import build_model
        from optimizer import build_optimizer
        from engine import compute_learning_rate
        from utils.losses import augmchamfer, proj
        from utils.torch_tensor_functions import euler2rot
        from third_party.lib_pointtransformer.pointops.functions import pointops
        if pointops.knnquery is not _knn:
            raise ImportError("Failed to isolate APU-SMOG pointops")
        return SimpleNamespace(model=build_model, optimizer=build_optimizer, lr=compute_learning_rate,
                               augmchamfer=augmchamfer, proj=proj, rotation=euler2rot)
    finally:
        sys.path.pop(0)
        for name in list(sys.modules):
            if name.partition(".")[0] in roots:
                del sys.modules[name]
        sys.modules.update(saved)


def build():
    return _upstream().model(_config()).cuda()


def optim(net):
    return _upstream().optimizer(_config(), net)


def lr_at(progress):
    return float(_upstream().lr(_config(), progress))


def _inputs(x):
    lo, hi = x.amin(1), x.amax(1)
    # Fourier coordinates divide by this span. Pad flat axes only.
    return dict(pointcloud=x, point_cloud_dims_min=lo,
                point_cloud_dims_max=torch.maximum(hi, lo + 1e-6))


def _augment(obs, target):
    # The caller has already normalized both tensors in the sparse input frame.
    # Follow pu1k_patches.py: rotate both sets, jitter and permute only the input.
    b, n, _ = obs.shape
    cfg = _config()
    rotate = torch.rand(b, 1, device=obs.device) < cfg.rotation_aug
    angles = torch.rand(b, 3, device=obs.device) * (2 * np.pi)
    # euler2rot defines yaw with the opposite sign from the dataset's Rmatrix.
    angles = torch.where(rotate, angles, 1e-8)
    angles[:, 2].neg_()
    rotation = _upstream().rotation(angles).transpose(1, 2)
    x = obs.bmm(rotation)
    clean = torch.where(rotate[:, :, None], x, obs)
    dense = torch.where(rotate[:, :, None], target.bmm(rotation), target)
    noise = torch.rand(b, 1, 1, device=obs.device) < cfg.noise_aug
    sigma = torch.rand(b, 1, 1, device=obs.device) * .01
    x = x + noise * (torch.randn_like(x) * sigma).clamp(-.02, .02)
    perm = torch.rand(b, n, device=obs.device).argsort(1)
    return x.gather(1, perm[:, :, None].expand(-1, -1, 3)), clean, dense


def loss(net, obs, target):
    if (obs.ndim != 3 or obs.shape[1:] != (256, 3) or target.shape != (len(obs), 1024, 3)
            or obs.dtype != torch.float32 or target.dtype != torch.float32):
        raise ValueError("Expected paired float32 [B,256,3] and [B,1024,3]")
    cfg, src = _config(), _upstream()
    x, clean, dense = _augment(obs, target)
    data = _inputs(x)
    recon = net(data)[0]
    coarse, *_, refined = net(data, upsampling=cfg.upsampling_factor)
    return (cfg.lambda_loss[0] * src.augmchamfer(recon, clean)
            + cfg.lambda_loss_upsampling[0] * (src.proj(coarse, dense) + src.proj(refined, dense)))


def _patch_ids(xyz, seed):
    """Match GKNN: random-start FPS, then geodesic neighbors on a 16-NN graph."""
    x = np.asarray(xyz, dtype=np.float64)
    centers = np.empty(PATCHES, dtype=np.int64)
    centers[0] = np.random.RandomState(int(seed) % 2**32).randint(len(x))
    min_dist = np.full(len(x), np.inf)
    for i in range(1, PATCHES):
        np.minimum(min_dist, ((x - x[centers[i - 1]]) ** 2).sum(1), out=min_dist)
        centers[i] = min_dist.argmax()
    dist, idx = cKDTree(x).query(x, k=16)
    # Store one directed list per vertex. directed=False traverses either direction,
    # avoiding a doubled edge weight when both vertices select each other.
    graph = csr_matrix((dist.ravel(), idx.ravel(), np.arange(0, idx.size + 1, 16)),
                       shape=(len(x), len(x)))
    paths = dijkstra(graph, directed=False, indices=centers)
    paths[np.isinf(paths)] = 10000.0  # upstream convention for disconnected components
    return np.argsort(paths, axis=1)[:, :256].copy()


@torch.no_grad()
def predict_with_stats(net, obs, frame_seed):
    if obs.shape != (2048, 3) or obs.dtype != torch.float32:
        raise ValueError("Expected a float32 [2048,3] frame")
    ids = _patch_ids(obs.cpu().numpy(), frame_seed)
    patches = obs[torch.as_tensor(ids, device=obs.device)]
    centers = patches.mean(1, keepdim=True)
    local = patches - centers
    radius = local.norm(dim=-1, keepdim=True).amax(1, keepdim=True)
    if not (radius > 0).all():
        raise ValueError("Degenerate APU-SMOG inference patch")
    was_training = net.training
    net.eval()
    try:
        outputs = []
        # Upstream draws component indices once per batch, with independent Gaussian
        # samples for each patch. Keep this microbatch size fixed across all frames.
        for part in (local / radius).split(PATCH_BATCH):
            refined = net(_inputs(part), upsampling=4)[-1]["outputs"]["points_logits"]
            if refined.shape != (len(part), 1024, 3):
                raise ValueError("Unexpected APU-SMOG refinement output")
            outputs.append(refined)
        merged = (torch.cat(outputs) * radius + centers).reshape(-1, 3).contiguous()
        if not torch.isfinite(merged).all():
            raise FloatingPointError("Non-finite APU-SMOG candidate points")
        points = fps(merged, 8192, None)
        return points, dict(native_points=len(merged), merged_points=len(merged),
                            passes=len(outputs), guarded=0)
    finally:
        net.train(was_training)
