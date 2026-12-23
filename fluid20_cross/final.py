"""Run the validation-selected, size-constrained Fluid20 predictor on one frame."""
import argparse
from pathlib import Path

import numpy as np

from .boundary import estimates
from .inference import build_backbone, load_cache, load_weights

MODE = "box_rank_local"


def refine(raw, candidates, indices, weights=None):
    """Use normalized, pre-retraction B50 coordinates from a single forward pass."""
    if weights is None:
        weights = load_weights()
    return estimates(raw, candidates, indices, weights, modes=(MODE,))[MODE]


def build_predictor():
    """Reuse the frozen network and selected head for a stream of normalized inputs."""
    weights = load_weights()
    backbone = build_backbone()

    def predict(x):
        return refine(*backbone(x), weights=weights)

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="float32 [2048,3] .npy or a B50/ids .npz")
    parser.add_argument("output", type=Path, help="new float32 [8192,3] .npy")
    parser.add_argument("--candidates", type=Path, help="matching original patch predictions for .npz input")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy" or args.output.exists():
        parser.error("Expected a new .npy output path")
    if args.input.suffix.lower() == ".npz" and args.candidates is not None:
        out = refine(*load_cache(args.input, args.candidates))
    elif args.input.suffix.lower() == ".npy" and args.candidates is None:
        out = build_predictor()(np.load(args.input, allow_pickle=False))
    else:
        parser.error("Use normalized .npy observations, or a B50 .npz with --candidates")
    with args.output.open("xb") as f:
        np.save(f, out, allow_pickle=False)


if __name__ == "__main__":
    main()
