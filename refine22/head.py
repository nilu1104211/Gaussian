"""Learn signed corrections in a sparse boundary band of a frozen full-frame estimate."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from fluid19.common import read, digest
from fluid20.refine import N
from fluid21.head import FORMAT as PRIOR_FORMAT, GeometryHead, prepare
from .data import B_SHA, PREVIOUS

FORMAT = "refine22-boundary-v1"
PARENTS = {
    "fluid": (20, "2486350321d6331a745f2ccc9c848c31de66f40e122cf98af003eff0d47c0a5d"),
    "weld": (8, "e51bbf87e34cbc354d143905cf322517c14feb8c149a2c3b688f2962f70a2042"),
}
DESCRIPTORS = ("bias", "observation_gap", "prior_retraction", "axis_normal", "point_spacing",
               "distance_to_input", "roughness", "matched", "match_distance",
               "match_height", "radial_rank", "axis_support")


def previous_head(domain):
    folder = PREVIOUS[domain]/"refine"
    epoch, sha = PARENTS[domain]
    rec = read(folder/"selection.json")
    if (rec["best_epoch"] != epoch or rec["completed_epochs"] != 20 or
            digest(folder/"best.pth") != rec["sha256"] or rec["sha256"] != sha):
        raise ValueError(f"Expected the selected {domain} epoch {epoch} at {folder}")
    obj = torch.load(folder/"best.pth", map_location="cpu", weights_only=True)
    cfg = obj["config"]
    if (obj["format"] != PRIOR_FORMAT or cfg != read(folder/"config.json") or
            cfg["dataset"] != domain or cfg["smoke"] or cfg["backbone_sha256"] != B_SHA[domain]
            or obj["epoch"] != epoch or obj["metrics"] != rec["validation"]):
        raise ValueError("Wrong parent model")
    state = obj["head"]
    prior = GeometryHead((state["initial_w"], state["initial_b"]))
    prior.load_state_dict(state, strict=True)
    return prior.eval().requires_grad_(False)


def band(raw, previous, features, spacing):
    """Prepare a compact update per eligible generated coordinate, including interior ones."""
    y = previous.numpy()
    x, p = y[:N], y[N:]
    if not np.array_equal(x, raw[:N]) or not np.isfinite(y).all() or not 0 < spacing < np.inf:
        raise ValueError("Invalid source geometry")
    lo, hi = y.min(0), y.max(0)
    # One local spacing sets the geometric scale. Do not cross the mid-plane of thin axes.
    width = np.minimum(spacing, (hi-lo)*.5)
    low = p-lo
    high = hi-p
    distance = np.minimum(low, high)
    i, j = np.nonzero(distance < width)
    direction = np.where(high[i, j] < low[i, j], 1., -1.)
    radius = width[j]
    side = np.where(direction > 0, x.max(0)[j], x.min(0)[j])
    gap = direction * (p[i, j]-side) / radius
    undo = direction * (raw[N+i, j]-p[i, j]) / radius
    f = features.numpy()
    descriptors = np.column_stack((
        np.ones(len(i)), np.tanh(gap), np.tanh(undo), f[i, 3+j],
        np.tanh(f[i, 6]), np.tanh(f[i, 8]), f[i, 9], f[i, 10], f[i, 11],
        f[i, 12], f[i, 14], f[i, 15+j]))
    if descriptors.shape != (len(i),len(DESCRIPTORS)) or not np.isfinite(descriptors).all():
        raise ValueError("Bad boundary descriptors")
    # Quadratic taper gives zero displacement and slope at the inside edge.
    steps = direction * radius * (1.-distance[i, j]/radius)**2
    idx = ((N+i)*3+j).astype(np.int64)
    return (previous, torch.from_numpy(idx), torch.from_numpy(descriptors.astype("f4")),
            torch.from_numpy(steps.astype("f4")))


def limit_radius(prep, spacing):
    """Leave the farthest sample fixed and bound the joint XYZ step by its radial slack."""
    previous, idx, f, steps = prep
    p = previous.double()
    radii = torch.linalg.vector_norm(p - p.mean(0), dim=1)
    point = idx // 3
    count = torch.bincount(point, minlength=len(p))[point]
    room = (radii.max() - radii[point]) / count.double().sqrt()
    scale = (room / spacing).clamp(max=1.).to(steps.dtype)
    return previous, idx, f, steps * scale


class BoundaryHead(nn.Module):
    """Same model in both domains. The weights on opposite faces of each axis are tied."""
    def __init__(self, prior):
        super().__init__()
        self.prior = prior.eval().requires_grad_(False)
        self.coeff = nn.Parameter(torch.zeros(3, len(DESCRIPTORS)))

    @torch.no_grad()
    def prepare(self, raw, candidates, ids):
        geometry = prepare(raw, candidates, ids, self.prior.prior())
        previous = self.prior(geometry).contiguous()
        # Same robust spacing as the upstream 12-neighbour surface fit.
        r = cKDTree(raw).query(raw[N:], k=[13])[0]
        spacing = max(float(np.median(r))*np.sqrt(np.pi/12), 1.e-10)
        return limit_radius(band(raw, previous, geometry[1], spacing), spacing)

    def forward(self, prep):
        previous, idx, f, steps = prep
        logits = (self.coeff[idx % 3] * f).sum(1)
        delta = steps * logits.tanh()
        # Each index is unique. Inputs and every interior coordinate stay unchanged.
        return previous.flatten().index_add(0, idx, delta).view_as(previous)

    def train(self, mode=True):
        super().train(mode)
        self.prior.eval()
        return self


def load_head(path, domain):
    """Load a self-contained refinement checkpoint. Inference still needs the frozen B."""
    record = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = record["config"]
    if (record["format"] != FORMAT or cfg["protocol"] != FORMAT or cfg["dataset"] != domain
            or cfg["backbone_sha256"] != B_SHA[domain] or cfg["parent_sha256"] != PARENTS[domain][1]
            or record["epoch"] != record["metrics"]["epoch"]):
        raise ValueError("Incompatible refinement checkpoint")
    state = record["head"]
    prior = GeometryHead((state["prior.initial_w"], state["prior.initial_b"]))
    head = BoundaryHead(prior)
    head.load_state_dict(state, strict=True)
    if not all(torch.isfinite(t).all() for t in head.state_dict().values()):
        raise ValueError("Nonfinite refinement checkpoint")
    return head.eval().requires_grad_(False)
