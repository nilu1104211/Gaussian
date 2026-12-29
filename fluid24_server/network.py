"""Original B50/B75 + Refine23 and optional gated C3, from tracked sources.

Pass the directory compare/phys-liquid-runs as root. Only predict() is an
inference-only API. The returned PyTorch modules can be unfrozen explicitly
for training, and patch_features() preserves gradients.
"""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from fluid19.common import seed as seed_frame
from fluid20_cross.inference import selected_indices
from refine22.inference import apply
from refine23.head import B_SHA, load_head


PROJECT = Path(__file__).resolve().parents[1]


def _native_imports():
    # Both upstream PU-CRN and B import a top-level package called "network".
    # Isolate B's absolute imports, as in fluid22_pair.ounet._upstream.
    def local(name):
        return name.partition(".")[0] in {"network", "frame", "fluid9_direction", "fluid10_direction"}

    saved = {key: sys.modules.pop(key) for key in list(sys.modules) if local(key)}
    sys.path.insert(0, str(PROJECT / "our/PUCRN-Fluid"))
    try:
        from fluid10_direction import build_net
        from frame import anchored_fps, patch_candidates
        from network import point_ops
        return build_net, anchored_fps, patch_candidates, point_ops
    finally:
        sys.path.pop(0)
        for name in list(sys.modules):
            if local(name):
                del sys.modules[name]
        sys.modules.update(saved)


build_net, anchored_fps, patch_candidates, point_ops = _native_imports()


HEAD_SHA = {
    "fluid": "5ebef781a560a27c2a2b9e79db6bea6c819ebfde38bc4f2ceef77bd16671e5d1",
    "weld": "803a51d8e5d8960d7de359d3e21b47d2fe752a6f84c55cf0407069b89b69b10f",
}


def weight_paths(domain, root: Path):
    """Return the actual backbone and head files, including the B50 export fallback."""
    root = Path(root)
    if domain == "fluid":
        choices = (root / "fluid10-bcd/B/train/epoch_50.pth",
                   root / "fluid10-bcd/B/test/best.pth",
                   PROJECT / "fluid19/assets/epoch_50.pth")
    elif domain == "weld":
        choices = (root / "fluid19-v1/weld/B/best.pth",)
    else:
        raise ValueError(f"Unknown domain {domain!r}")
    backbone = next((p for p in choices if p.is_file()), None)
    if backbone is None:
        raise FileNotFoundError("Missing backbone. Checked " + ", ".join(map(str, choices)))
    head = root / "refine23-v1" / domain / "refine/best.pth"
    if not head.is_file():
        raise FileNotFoundError(head)
    return backbone, head


def _verify(path, expected):
    actual = sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Wrong checkpoint {path}, expected SHA-256 {expected}, found {actual}")


def _backend(domain):
    # Same reference FPS, gathering and precision as the two original B loaders.
    point_ops._cuda_ops = None
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = domain == "fluid"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_backbone(domain, root: Path, device=None):
    """Load the native patch model in eval mode without changing its parameter names."""
    path, _ = weight_paths(domain, root)
    _verify(path, B_SHA[domain])
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["epoch"] != (50 if domain == "fluid" else 75):
        raise ValueError(f"Unexpected B epoch in {path}")
    _backend(domain)
    model = build_net("B")
    model.load_state_dict(state["model"], strict=True)
    model._fluid24_domain = domain
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.eval().requires_grad_(False).to(device)


def load_refiner(domain, root: Path):
    """Load the original selected 6-face head and its embedded geometry prior on CPU."""
    _, path = weight_paths(domain, root)
    _verify(path, HEAD_SHA[domain])
    head = load_head(path, domain)
    head._fluid24_domain = domain
    return head


def gate(x):
    """Return spacing ratio, local plane thickness (% of observed radius), active."""
    p = x.astype(np.float64)
    radius = np.linalg.norm(p - p.mean(0), axis=1).max()
    dist, ids = cKDTree(p).query(p, k=16)
    low, median = np.quantile(dist[:, 1], [.01, .50])
    if median <= 0 or radius <= 0:
        raise ValueError("Degenerate input for the C3 gate")
    patch = p[ids]
    patch -= patch.mean(1, keepdims=True)
    eig = np.linalg.eigvalsh(patch.transpose(0, 2, 1) @ patch / 16)[:, 0]
    thickness = np.quantile(np.sqrt(eig.clip(min=0)), .25) / radius
    ratio = low / median
    return float(ratio), float(100 * thickness), bool(ratio < .65 and thickness >= .006)


def patch_features(stage, xyz):
    """Original refinement output and final 64-channel features, in local patch units."""
    features = stage.feature_extractor(xyz)
    up, duplicate = stage.up_unit(features, xyz)
    layers = stage.regressor.mlp
    hidden = layers[1](layers[0](up))
    return duplicate + torch.tanh(layers[2](hidden)), hidden


class _Adjusted(nn.Module):
    """Apply a residual to every generated patch point without mutating the backbone."""
    def __init__(self, backbone, residual):
        super().__init__()
        self.backbone = backbone
        self.residual = residual

    def forward(self, points):
        b = self.backbone
        p1 = b.upsampling_stage_1(points.float().contiguous())
        raw, aux = b.upsampling_stage_2.forward_with_aux(p1)
        base, hidden = patch_features(b.refinement_stage, b.consensus(raw, aux))
        return (base + self.residual(hidden)).transpose(1, 2).contiguous()


@torch.inference_mode()
def predict(backbone, refiner, x: np.ndarray, seed: int, corrector=None, residual=None):
    """Predict one ordered (8192, 3) float32 cloud and return the C3 activation flag.

    Omit both optional modules for the original network. Pass C3 modules in
    eval mode on the backbone device. The residual itself supplies its bound.
    """
    if x.shape != (2048, 3) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected a finite (2048, 3) float32 frame")
    if backbone._fluid24_domain != refiner._fluid24_domain:
        raise ValueError("Backbone and Refine23 have different domains")
    if backbone.training or refiner.training:
        raise ValueError("Use eval() on the backbone and refiner before whole-frame inference")
    _backend(backbone._fluid24_domain)
    active = (corrector is not None or residual is not None) and gate(x)[2]
    anchors = x
    if active and corrector is not None:
        obs = torch.as_tensor(x, device=next(backbone.parameters()).device)[None]
        anchors = (obs + corrector.correct(obs))[0].cpu().numpy()
    model = _Adjusted(backbone, residual) if active and residual is not None else backbone
    seed_frame(int(seed))
    cloud, center, radius = patch_candidates(model, anchors)
    xyz = cloud[0].T.contiguous().cpu().numpy() * radius + center
    # The tracked double-precision native sampler also works without a Windows DLL.
    raw = anchored_fps(anchors, xyz, 8192)
    ids = selected_indices(raw, xyz)
    result = apply(refiner, raw, xyz, ids)
    return result, active
