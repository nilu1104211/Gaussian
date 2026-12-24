"""Refine a normalized 2048-point frame or a self-contained v21 B cache."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from fluid20.refine import N, validate
from fluid20_cross.inference import selected_indices
from fluid21 import cache as fluid
from weld21 import backbone as weld
from .data import B_SHA, RUNS
from .head import load_head


def cached_inputs(domain, path):
    """Recheck identity, data and native FPS indices even if the cache file was moved."""
    cache = {"fluid": fluid, "weld": weld}[domain]
    with np.load(path, allow_pickle=False) as z:
        key, split = z["frame"].item(), z["split"].item()
        if split not in ("train", "val", "test"):
            raise ValueError("Unknown cache partition")
        meta = cache._metadata(split, dict(id=key, group=key.rsplit("_", 1)[0]))
        observed, xyz, ids = z["observed"], z["xyz"], z["ids"]
        if (any(z[k].item() != v for k, v in meta.items())
                or observed.dtype != np.float32 or observed.shape != (N, 3)
                or xyz.dtype != np.float32 or xyz.shape != (24576, 3)
                or ids.dtype != np.uint16 or ids.shape != (6144,) or ids.max() >= len(xyz)
                or fluid._digest(meta, observed, xyz, ids) != z["checksum"].item()):
            raise ValueError(f"Damaged or incompatible {domain} cache: {path}")
    raw = np.concatenate((observed, xyz[ids]))
    if not np.array_equal(ids, selected_indices(raw, xyz)):
        raise ValueError("Invalid candidate alignment")
    return raw, xyz, ids.astype(np.int64)


@torch.inference_mode()
def apply(head, raw, xyz, ids):
    result = head(head.prepare(raw, xyz, ids)).numpy()
    validate(result)
    if not np.array_equal(result[:N], raw[:N]):
        raise ValueError("Refinement moved observed points")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=tuple(B_SHA))
    parser.add_argument("input", type=Path, help="Normalized XYZ .npy (CUDA) or aligned B .npz (CPU)")
    parser.add_argument("output", type=Path, help="New normalized [8192, 3] .npy file")
    parser.add_argument("--head", type=Path, help="Selected refine22 checkpoint")
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    if args.output.suffix.lower() != ".npy" or args.output.exists():
        parser.error("Output must be a new .npy file")
    path = args.head or RUNS/"refine22-v1"/args.domain/"refine/best.pth"
    head = load_head(path, args.domain)
    if args.input.suffix.lower() == ".npz":
        inputs = cached_inputs(args.domain, args.input)
    elif args.input.suffix.lower() == ".npy":
        x = np.load(args.input, allow_pickle=False)
        if x.dtype != np.float32 or x.shape != (N, 3) or not np.isfinite(x).all():
            parser.error("Expected normalized float32 XYZ observations of shape (2048, 3)")
        inputs = fluid.build_backbone()(x) if args.domain == "fluid" else weld.predict(weld.load_backbone(), x)
    else:
        parser.error("Input must be a normalized .npy or an aligned .npz")
    result = apply(head, *inputs)
    with args.output.open("xb") as stream:
        np.save(stream, result, allow_pickle=False)


if __name__ == "__main__":
    main()
