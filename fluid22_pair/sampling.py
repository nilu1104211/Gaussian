"""Fixed-count Euclidean FPS, preserving original point coordinates."""
from functools import lru_cache
from pathlib import Path
import importlib.util
import torch


@lru_cache(maxsize=1)
def gpu_fps():
    # Our existing PUFM build uses ordinary FPS. The PointNet++ variant
    # excludes points close to the origin and is not equivalent here.
    from torch.utils.cpp_extension import _get_build_directory
    path = Path(_get_build_directory("pufm_pointops", False)) / "pufm_pointops.so"
    if path.is_file():
        try:
            spec = importlib.util.spec_from_file_location("pufm_pointops", path)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m.furthestsampling_cuda, path
        except (ImportError, OSError, AttributeError) as exc:
            print("Cannot use cached FPS:", exc)
    print("Using reference FPS (slower).")
    return None, None


@torch.no_grad()
def fps(points, n, seed):
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype != torch.float32
            or not 0 < n <= len(points) or not torch.isfinite(points).all()):
        raise ValueError("FPS requires enough finite float32 XYZ points")
    gen = None if seed is None else torch.Generator().manual_seed(int(seed))
    start = int(torch.randint(len(points), (1,), generator=gen))
    op = gpu_fps()[0] if points.is_cuda else None
    if op:
        xyz = points.roll(-start, 0).contiguous()
        indices = torch.empty((1, n), dtype=torch.int32, device=xyz.device)
        dist = xyz.new_full((1, len(xyz)), 1e10)
        op(1, len(xyz), n, xyz.unsqueeze(0), dist, indices)
        idx = indices[0].long()
    else:
        xyz = points
        idx = torch.empty(n, dtype=torch.long, device=points.device)
        idx[0] = start
        dist = xyz.new_full((len(xyz),), 1e10)
        for i in range(1, n):
            delta = xyz - torch.index_select(xyz, 0, idx[i-1:i])
            torch.minimum(dist, (delta * delta).sum(1), out=dist)
            idx[i] = torch.argmax(dist)
    if len(idx.unique()) != n:
        raise ValueError("FPS ran out of distinct candidates")
    return xyz.index_select(0, idx)
