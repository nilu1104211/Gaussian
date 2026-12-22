"""Frozen B weights and native full-frame merge, before any boundary correction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "compare/phys-liquid-runs"
# Pin the exact two validation-selected backbones used in the fixed comparison.
WEIGHTS = {
    "fluid": (50, "b7f7db1ac7cdc1832ff5befaba618b4f359574cc60b415073de9d316f9545d22"),
    "weld": (90, "5899e3786daa1b9e3308eb7034dda8a2368e88e1f2a5a1cab701f449733e938e"),
}


def checkpoint(dataset: str) -> tuple[Path, str]:
    """Verify provenance even on a cache-only run. No test frames are needed."""
    if dataset == "fluid":
        root = RUNS / "fluid10-bcd/B"
        path = root / "train/epoch_50.pth"
        # The validation-selected export is a byte-for-byte copy of epoch 50.
        if not path.exists() and (root / "test/best.pth").is_file():
            path = root / "test/best.pth"
    elif dataset == "weld":
        root = RUNS / "weld5c-proj-v1/B_half_cover_proj"
        path = root / "best_cd.pth"
        selection = root / "selection.json"
        if selection.exists():
            cd = json.loads(selection.read_text(encoding="utf-8-sig"))["cd"]
            if (cd["epoch"], cd["sha256"]) != WEIGHTS[dataset] or cd["checkpoint"] != path.name:
                raise ValueError(f"Unexpected weld B checkpoint selection in {root}")
    else:
        raise ValueError(f"Unknown dataset {dataset!r}")
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != WEIGHTS[dataset][1]:
        raise ValueError(f"Unexpected SHA-256 for frozen B weights at {path}")
    return path, sha.hexdigest()


def build_predictor(dataset: str, path: Path):
    """Load B once for the cache pass. The learned refinement is trained separately."""
    import torch

    if Path(path).resolve() != checkpoint(dataset)[0].resolve():
        raise ValueError(f"Unexpected {dataset} backbone path {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to generate frozen B predictions")
    sys.path.insert(0, str(ROOT / "our/PUCRN-Fluid"))
    from fluid10_direction import build_net
    from frame import merge_frame, patch_candidates
    from network import point_ops

    # Both original runs used the PyTorch reference backend and disabled TF32.
    point_ops._cuda_ops = None
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = dataset == "fluid"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["epoch"] != WEIGHTS[dataset][0]:
        raise ValueError(f"Wrong training epoch in {path}")
    model = build_net("B")
    model.load_state_dict(state["model"], strict=True)
    model.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def predict(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        y = merge_frame(x, patch_candidates(model, x), "anchored")
        if (y.shape != (8192, 3) or y.dtype != np.float32
                or not np.isfinite(y).all() or not np.array_equal(y[:2048], x)):
            raise ValueError("Invalid B output or lost input points")
        return y

    return predict
