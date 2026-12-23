"""Frozen weld B75, weld-only gain prior and aligned patch candidates."""
from pathlib import Path
import sys

import numpy as np
import torch

from compare.phys_liquid.fluid_test_common import sample_seed
from fluid19.common import PROTOCOL, ROOT, digest, seed
from fluid20.refine import N, validate
from fluid20_cross.inference import selected_indices
from fluid21.cache import _digest, _save

BASE = ROOT / "compare/phys-liquid-runs/fluid19-v1/weld"
B_SHA = "8c16ba3ff943e73b7fd8c4cc9186c1a3b204fa6b6d03156c6d0986bb4bdfa89a"
PRIOR_SHA = "b7b97da00b7d38cd688f64193b84b444149a52d9f932f36c7bb3576dc256e27d"


def _checkpoint(folder, sha, epoch):
    path = BASE / folder / "best.pth"
    if digest(path) != sha:
        raise ValueError(f"Expected the selected weld {folder} checkpoint at {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = state["config"]
    if (cfg["protocol"] != PROTOCOL or cfg["dataset"] != "weld" or cfg["smoke"]
            or state["epoch"] != epoch):
        raise ValueError(f"Invalid weld {folder} checkpoint at {path}")
    return state


def load_prior():
    """Inherit only the weld tangent and normal gains, dropping the old three box gates."""
    state = _checkpoint("refine", PRIOR_SHA, 3)
    if state["config"]["backbone_sha256"] != B_SHA:
        raise ValueError("The weld refinement prior does not match B75")
    return tuple(state["head"]["gates."+k][3:].detach().numpy().copy() for k in ("weight", "bias"))


def load_backbone():
    state = _checkpoint("B", B_SHA, 75)
    if state["config"]["model"] != "B":
        raise ValueError("Expected weld B75")
    if not torch.cuda.is_available():
        raise RuntimeError("Generating new weld B75 candidates requires CUDA")
    sys.path.insert(0, str(ROOT / "our/PUCRN-Fluid"))
    from fluid10_direction import build_net
    from network import point_ops

    # Match the original fluid19 weld inference backend.
    point_ops._cuda_ops = None
    torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = build_net("B")
    net.load_state_dict(state["model"], strict=True)
    return net.eval().requires_grad_(False).cuda()


@torch.inference_mode()
def predict(net, x):
    """Return B75's native anchored output, same-pass patch coordinates and selected indices."""
    if x.shape != (N, 3) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected 2048 normalized finite float32 XYZ observations")
    from frame import merge_frame, patch_candidates

    candidates = patch_candidates(net, x)
    raw = merge_frame(x, candidates, "anchored")
    if not np.array_equal(raw[:N], x):
        raise ValueError("Weld B75 moved the observed points")
    cloud, center, radius = candidates
    xyz = cloud[0].T.contiguous().cpu().numpy() * radius + center
    return raw, xyz, selected_indices(raw, xyz)


def _metadata(split, row):
    key = row["id"]
    if split not in ("train", "val", "test") or not key.isdigit():
        raise ValueError(f"Invalid weld split/frame: {split}/{key}")
    return dict(frame=key, split=split, sha=B_SHA, seed=sample_seed("weld_new", int(key)))


def read_inputs(row):
    path = Path(row["cache_path"])
    meta = _metadata(path.parent.name, row)
    with np.load(path, allow_pickle=False) as z:
        if any(z[k].item() != v for k, v in meta.items()):
            raise ValueError(f"Wrong weld B75 cache identity: {path}")
        observed, xyz, ids = z["observed"], z["xyz"], z["ids"]
        if (observed.dtype != np.float32 or observed.shape != (N, 3)
                or not np.array_equal(observed, row["x"])
                or xyz.dtype != np.float32 or xyz.shape != (24576, 3) or not np.isfinite(xyz).all()
                or ids.dtype != np.uint16 or ids.shape != (6144,) or ids.max() >= len(xyz)
                or len(np.unique(ids)) != len(ids)
                or _digest(meta, observed, xyz, ids) != z["checksum"].item()):
            raise ValueError(f"Damaged or unaligned weld B75 cache: {path}")
    ids = ids.astype(np.int64)
    raw = np.concatenate((observed, xyz[ids]))
    validate(raw)
    if "raw" in row and not np.array_equal(raw, row["raw"]):
        raise ValueError(f"Cached weld B75 prediction changed: {path}")
    return raw, xyz, ids


def materialize(split, samples, dest):
    """Resume complete frames on CPU. Only missing frames need a CUDA forward pass."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unexpected weld split {split}")
    directory = Path(dest) / "cache" / split
    directory.mkdir(parents=True, exist_ok=True)
    rows, net, created = [], None, 0
    for i, sample in enumerate(samples):
        path = directory / f"{i:05d}.npz"
        if not path.exists():
            meta = _metadata(split, sample)
            if net is None:
                net = load_backbone()
            seed(meta["seed"])
            _save(path, sample, meta, predict(net, sample["x"].copy()))
            created += 1
        row = dict(sample, cache_path=path)
        row["raw"] = read_inputs(row)[0]
        rows.append(row)
        if i == 0 or (i+1) % 100 == 0 or i+1 == len(samples):
            print(split, "weld B75 cache", i+1, "/", len(samples), "new", created, flush=True)
    return rows
