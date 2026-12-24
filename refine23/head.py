"""One supervised decision per face. No targets or frame identifiers at inference."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from fluid20.refine import N
from fluid21.head import GeometryHead, prepare
from refine22.head import B_SHA, PARENTS, DESCRIPTORS, band, limit_radius

FORMAT = "refine23-direction-v1"
HOLD, RETRACT, EXPAND = range(3)
# Match the row layout of the training box: X-, Y-, Z-, X+, Y+, Z+.
FACES = ("X-", "Y-", "Z-", "X+", "Y+", "Z+")
FEATURES = (*DESCRIPTORS[1:], "observed_gap", "raw_gap", "front_spacing", "observation_spacing",
            "observed_density", "boundary_density", "mobility", "X", "Y", "Z", "positive")


def face_data(raw, previous, f, spacing):
    """Pool local descriptors by face, weighting points close to each predicted extremum."""
    prev, idx, local, signed = band(raw, previous, f, spacing)
    face = idx.remainder(3) + (signed > 0).long()*3
    steps = limit_radius((prev, idx, local, signed), spacing)[3]
    # Make all six maxima outward-positive, including the three minima.
    y = prev.numpy()
    def projections(v):
        return np.concatenate((-v, v), axis=1)
    a = projections(y)
    obs = a[:N]
    front = a.max(0)
    gap = (front - obs.max(0))/spacing
    raw_gap = (projections(raw).max(0) - front)/spacing
    def edge_distance(v):
        top = np.partition(v, -2, axis=0)[-2:]
        return (top[1]-top[0])/spacing
    count_obs = ((obs.max(0)-obs)<spacing).sum(0)
    w = signed.abs().numpy()/spacing
    side = face.numpy()
    pooled = np.zeros((6, local.shape[1]-1), dtype=np.float64)
    np.add.at(pooled, side, local.numpy()[:,1:]*w[:,None])
    pooled /= np.maximum(np.bincount(side,weights=w,minlength=6), 1.e-12)[:,None]
    mobility = np.zeros(6)
    np.maximum.at(mobility, side, np.abs(steps.numpy())/spacing)
    features = np.column_stack((
        pooled, np.arcsinh(gap), np.arcsinh(raw_gap), np.arcsinh(edge_distance(a)),
        np.arcsinh(edge_distance(obs)), np.log1p(count_obs),
        np.log1p(np.bincount(side,minlength=6)), mobility,
        np.tile(np.eye(3), (2,1)), np.arange(6)>=3))
    if features.shape != (6, len(FEATURES)) or not np.isfinite(features).all():
        raise ValueError("Invalid boundary support descriptors")
    return prev, idx, torch.from_numpy(features.astype("f4")), face, steps, torch.tensor(spacing)


class DirectionHead(nn.Module):
    def __init__(self, prior):
        super().__init__()
        self.prior = prior.eval().requires_grad_(False)
        self.register_buffer("center", torch.zeros(len(FEATURES)))
        self.register_buffer("scale", torch.ones(len(FEATURES)))
        self.classifier = nn.Linear(len(FEATURES), 3)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    @torch.no_grad()
    def prepare(self, raw, candidates, ids):
        geometry = prepare(raw, candidates, ids, self.prior.prior())
        previous = self.prior(geometry).contiguous()
        r = cKDTree(raw).query(raw[N:], k=[13])[0]
        spacing = max(float(np.median(r))*np.sqrt(np.pi/12), 1.e-10)
        return face_data(raw, previous, geometry[1], spacing)

    @torch.no_grad()
    def calibrate(self, train):
        x = torch.cat([row["prep"][2] for row in train], dim=0)
        self.center.copy_(x.mean(0))
        s = x.std(0, unbiased=False)
        self.scale.copy_(torch.where(s > 1.e-6, s, torch.ones_like(s)))

    def logits(self, prep):
        return self.classifier((prep[2]-self.center)/self.scale)

    @staticmethod
    def signed_gain(logits):
        # Winner margin gives an exact zero for a hold decision or an ambiguous tie.
        keep, inward, outward = logits.softmax(-1).unbind(-1)
        return (outward-torch.maximum(inward,keep)).relu() - (inward-torch.maximum(outward,keep)).relu()

    def actions(self, prep):
        gain = self.signed_gain(self.logits(prep))
        return (gain < 0).long()*RETRACT + (gain > 0).long()*EXPAND

    @staticmethod
    def move(prep, gain):
        previous, idx, _, side, steps, _ = prep
        return previous.flatten().index_add(0, idx, steps*gain[side]).view_as(previous)

    def forward(self, prep):
        return self.move(prep, self.signed_gain(self.logits(prep)))

    def train(self, mode=True):
        super().train(mode)
        self.prior.eval()
        return self


def load_head(path, domain):
    record = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = record["config"]
    if (record["format"] != FORMAT or cfg["protocol"] != FORMAT or cfg["dataset"] != domain
            or cfg["backbone_sha256"] != B_SHA[domain] or cfg["parent_sha256"] != PARENTS[domain][1]
            or record["epoch"] != record["metrics"]["epoch"]):
        raise ValueError("Incompatible direction checkpoint")
    state = record["head"]
    head = DirectionHead(GeometryHead((state["prior.initial_w"], state["prior.initial_b"])))
    head.load_state_dict(state, strict=True)
    if (head.scale <= 0).any() or not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Invalid direction weights or normalization")
    return head.eval().requires_grad_(False)
