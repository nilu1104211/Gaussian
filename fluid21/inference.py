"""Apply one trained Fluid21 checkpoint with the exact same preprocessing as training."""
import argparse
from pathlib import Path

import numpy as np
import torch

from fluid20.refine import ROOT, N, validate
from fluid20_cross.inference import HEAD_SHA, load_cache, build_backbone

from .cache import B_SHA
from .head import FORMAT, GeometryHead, prepare

DEFAULT = ROOT/"compare/phys-liquid-runs/fluid21-v1/refine/best.pth"


def load_head(path=DEFAULT):
    record = torch.load(path, map_location="cpu", weights_only=True)
    cfg = record["config"]
    if (record.get("format") != FORMAT or cfg["protocol"] != FORMAT or cfg["dataset"] != "fluid"
            or cfg["backbone_sha256"] != B_SHA or cfg["head_sha256"] != HEAD_SHA
            or record["epoch"] != record["metrics"]["epoch"]):
        raise ValueError("Incompatible model. Use a Fluid21 best.pth or final.pth")
    state = record["head"]
    head = GeometryHead((state["initial_w"], state["initial_b"]))
    head.load_state_dict(state, strict=True)
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("Invalid head parameters")
    return head.eval().requires_grad_(False)


@torch.inference_mode()
def apply(raw, candidates, ids, head):
    out = head(prepare(raw, candidates, ids, head.prior())).numpy()
    validate(out)
    if not np.array_equal(out[:N], raw[:N]):
        raise ValueError("Observation invariant failed")
    return out


def build_predictor(path=DEFAULT):
    head = load_head(path)
    backbone = build_backbone()

    def predict(x):
        return apply(*backbone(x), head)

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Normalized [2048,3] .npy or B + ids .npz")
    parser.add_argument("output", type=Path, help="New normalized [8192,3] .npy")
    parser.add_argument("--candidates", type=Path, help="Aligned xyz archive for B cache input")
    parser.add_argument("--head", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy" or args.output.exists():
        parser.error("Output must be a new .npy path")
    if args.input.suffix.lower() == ".npy" and args.candidates is None:
        out = build_predictor(args.head)(np.load(args.input, allow_pickle=False))
    elif args.input.suffix.lower() == ".npz" and args.candidates is not None:
        out = apply(*load_cache(args.input, args.candidates), load_head(args.head))
    else:
        parser.error("Use .npy observations or a .npz frame with --candidates")
    with args.output.open("xb") as stream:
        np.save(stream, out, allow_pickle=False)


if __name__ == "__main__":
    main()
