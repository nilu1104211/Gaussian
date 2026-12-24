"""Refine a normalized 2048-point frame or a self-contained v21 B cache."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from fluid20.refine import N
from refine22.inference import apply, cached_inputs
from fluid21 import cache as fluid
from weld21 import backbone as weld
from refine22.data import B_SHA, RUNS
from .head import load_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=tuple(B_SHA))
    parser.add_argument("input", type=Path, help="Normalized XYZ .npy (CUDA) or aligned B .npz (CPU)")
    parser.add_argument("output", type=Path, help="New normalized [8192, 3] .npy file")
    parser.add_argument("--head", type=Path, help="Selected refine23 checkpoint")
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    torch.set_num_threads(1)
    if args.output.suffix.lower() != ".npy" or args.output.exists():
        parser.error("Output must be a new .npy file")
    path = args.head or RUNS/"refine23-v1"/args.domain/"refine/best.pth"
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
