"""Apply cross-patch refinement to one normalized input or its aligned B50 cache."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from fluid18_refine.backbone import WEIGHTS
from fluid19.common import fluid_checkpoint
from fluid20.features import load_gains
from fluid20.refine import N, ROOT, validate
from .refine import BASELINE, MODES, variants

HEAD = ROOT / "compare/phys-liquid-runs/fluid20-v1/refine/best.pth"
HEAD_SHA = "94be4341c31c8fed7822eaeea7131e69d878fa9beeb602f9fdef038ec4c30466"
# Lowest mean CD over the 10 validation sequences. No validation data needed at runtime.
DEFAULT_MODE = "support_rank"


def load_weights():
    if sha256(HEAD.read_bytes()).hexdigest() != HEAD_SHA:
        raise ValueError(f"Expected the CD-selected Fluid20 checkpoint at {HEAD}")
    return load_gains(HEAD)


def selected_indices(raw, candidates):
    """Recover native anchored FPS indices exactly, including its first-index ties."""
    validate(raw)
    if (candidates.shape != (24576, 3) or candidates.dtype != np.float32
            or not np.isfinite(candidates).all()):
        raise ValueError("Expected 24 patches of 1024 finite float32 XYZ candidates")
    # Identical positions always have identical nearest distances. Native argmax
    # chooses the first occurrence, then all copies have distance zero.
    first = {}
    for i, point in enumerate(candidates):
        first.setdefault(tuple(point), i)
    try:
        ids = np.array([first[tuple(point)] for point in raw[N:]], dtype=np.int64)
    except KeyError as exc:
        raise ValueError("A selected point is absent from this candidate pool") from exc
    if np.unique(ids).size != 6144 or not np.array_equal(candidates[ids], raw[N:]):
        raise ValueError("B output is not a distinct subset of the supplied candidates")
    return ids


def load_cache(frame_path, candidates_path):
    with np.load(frame_path, allow_pickle=False) as frame, np.load(
            candidates_path, allow_pickle=False) as pool:
        raw, ids, xyz = frame["B"], frame["ids"], pool["xyz"]
        if ("frame" in frame and "frame" in pool and str(frame["frame"]) != str(pool["frame"])):
            raise ValueError("Mismatched frame IDs")
        if "sha" in pool and str(pool["sha"]) != WEIGHTS["fluid"][1]:
            raise ValueError("Candidates are not from the selected B50")
        if "observed" in pool and not np.array_equal(pool["observed"], raw[:N]):
            raise ValueError("Mismatched observations")
    if not np.issubdtype(ids.dtype, np.integer) or not np.array_equal(ids, selected_indices(raw, xyz)):
        raise ValueError("Cached indices do not match the selected B50 candidates")
    return raw, xyz, ids


def build_backbone():
    """Load the original B once and retain candidates from the same forward pass."""
    if not torch.cuda.is_available():
        raise RuntimeError("Raw observations need CUDA for B50. Paired caches work on CPU.")
    path, _ = fluid_checkpoint()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["epoch"] != WEIGHTS["fluid"][0]:
        raise ValueError("Wrong fluid B epoch")
    sys.path.insert(0, str(ROOT / "our/PUCRN-Fluid"))
    from fluid10_direction import build_net
    from frame import merge_frame, patch_candidates
    from network import point_ops

    point_ops._cuda_ops = None
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = build_net("B")
    net.load_state_dict(state["model"], strict=True)
    net.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def predict(x):
        if x.shape != (N, 3) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Expected 2048 normalized finite float32 XYZ observations")
        prediction = patch_candidates(net, x)
        raw = merge_frame(x, prediction, "anchored")
        if not np.array_equal(raw[:N], x):
            raise ValueError("B did not preserve the observations")
        cloud, center, radius = prediction
        xyz = cloud[0].T.contiguous().cpu().numpy() * radius + center
        return raw, xyz, selected_indices(raw, xyz)

    return predict


def apply(raw, candidates, indices, *, mode=DEFAULT_MODE, weights):
    result = variants(raw, candidates, indices, weights, modes=(mode,))[mode]
    validate(result)
    if not np.array_equal(result[:N], raw[:N]):
        raise ValueError("Refinement changed observed points")
    return result


def build_predictor(mode=DEFAULT_MODE):
    """Return a reusable predictor mapping normalized (2048, 3) to (8192, 3)."""
    if mode not in (BASELINE, *MODES):
        raise ValueError(f"Unknown mode {mode}")
    weights = load_weights()
    backbone = build_backbone()

    def predict(x):
        return apply(*backbone(x), mode=mode, weights=weights)

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Normalized XYZ .npy or B + ids .npz")
    parser.add_argument("output", type=Path, help="New .npy in the same coordinate system")
    parser.add_argument("--mode", default=DEFAULT_MODE, choices=(BASELINE, *MODES),
                        help="Refinement mode (default: %(default)s)")
    parser.add_argument("--candidates", type=Path, help="Aligned xyz .npz for cached B only")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy" or args.output.exists():
        parser.error("Specify a new .npy output path")
    if args.input.suffix.lower() == ".npz" and args.candidates is not None:
        data = load_cache(args.input, args.candidates)
        out = apply(*data, mode=args.mode, weights=load_weights())
    elif args.input.suffix.lower() == ".npy" and args.candidates is None:
        out = build_predictor(args.mode)(np.load(args.input, allow_pickle=False))
    else:
        parser.error("Use a single .npy input, or a .npz input with --candidates")
    with args.output.open("xb") as stream:
        np.save(stream, out, allow_pickle=False)


if __name__ == "__main__":
    main()
