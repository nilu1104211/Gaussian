"""Shared prebuilt PointNet++ operators and narrowly scoped source compatibility."""
from __future__ import annotations

import ast
from functools import lru_cache
import importlib.machinery as machinery
import importlib.util as util
from pathlib import Path
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def pointnet2():
    """Import only a compiled extension matching this Python, never start the vendor JIT."""
    if "pointnet2_ops._ext" not in sys.modules:
        for rel in ("compare/.physliquid-runtime/added_networks/python",
                    "compare/.pugaussian-runtime/python", "compare/.physliquid-runtime/python"):
            folder = ROOT / rel
            if folder.is_dir() and str(folder) not in sys.path:
                sys.path.append(str(folder))
        pkg = util.find_spec("pointnet2_ops")
        binary = pkg and machinery.PathFinder.find_spec("pointnet2_ops._ext", pkg.submodule_search_locations)
        if not binary or not isinstance(binary.loader, machinery.ExtensionFileLoader):
            raise ImportError("Missing compiled pointnet2_ops._ext. Use the PSCU runtime and scdata-v3.")
        ext = util.module_from_spec(binary)
        binary.loader.exec_module(ext)
        sys.modules[binary.name] = ext
    from pointnet2_ops import pointnet2_utils
    return pointnet2_utils


def load_without(path, name, unused_import, *, explicit_cross=False):
    """Omit only the unused import in this worker. Fail if its source has changed."""
    path = Path(path)
    path.resolve().relative_to(ROOT / "n_compare")
    src = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(src, filename=str(path))
    remove = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
              and ast.get_source_segment(src, n) == unused_import]
    if len(remove) != 1:
        raise RuntimeError(f"Unexpected import in {path}: {unused_import}")
    tree.body.remove(remove[0])
    if explicit_cross:
        cross = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and ast.get_source_segment(src, n) == "torch.cross(du, dv)"]
        if len(cross) != 1:
            raise RuntimeError(f"Unexpected LGSur normal calculation in {path}")
        cross[0].keywords.append(ast.keyword(arg="dim", value=ast.Constant(value=-1)))
        ast.fix_missing_locations(tree)
    module = types.ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        exec(compile(tree, str(path), "exec"), module.__dict__)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


@torch.no_grad()
def fps(points, n, seed=None):
    """Ordinary FPS without excluding near-origin points or changing output coordinates."""
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype != torch.float32
            or not 0 < n <= len(points) or not torch.isfinite(points).all()):
        raise ValueError("FPS needs finite float32 XYZ points and a feasible sample count")
    if seed is not None:
        start = int(torch.randint(len(points), (1,), generator=torch.Generator().manual_seed(int(seed))))
        points = points.roll(-start, 0)
    if points.is_cuda:
        # The PSCU kernel skips squared lengths <= 1e-3. Translate only the index lookup.
        lookup = points.contiguous()
        if (lookup.square().sum(1) <= .001).any():
            lookup = lookup.clone()
            lookup[:, 0] += .1 - lookup[:, 0].amin()
        idx = pointnet2().furthest_point_sample(lookup[None], n)[0].long()
    else:
        idx = torch.zeros(n, dtype=torch.long)
        dist = points.new_full((len(points),), float("inf"))
        for i in range(1, n):
            torch.minimum(dist, (points - points[idx[i-1]]).square().sum(1), out=dist)
            idx[i] = dist.argmax()
    if len(idx.unique()) != n:
        raise ValueError("Insufficient distinct FPS candidates")
    return points.index_select(0, idx)
