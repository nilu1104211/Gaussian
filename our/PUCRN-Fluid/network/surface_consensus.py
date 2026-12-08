"""Use neighboring quadratic surface charts to correct Stage-2 child positions."""
import torch
from torch import nn


class SurfaceConsensus(nn.Module):
    """Read two rings of parent charts in their own tangent frames.

    The mean ablation has the same charts, rings and displacement bound.
    The full variant also rejects inconsistent surfaces and learns the blend.
    """

    def __init__(self, gated=True):
        super().__init__()
        self.gated = gated
        if gated:
            self.blend = nn.Sequential(nn.Linear(5, 12), nn.SiLU(), nn.Linear(12, 2))
            nn.init.zeros_(self.blend[-1].weight)
            nn.init.zeros_(self.blend[-1].bias)

    def forward(self, points, charts):
        centers = charts["mu"]
        batch, parents, _ = centers.shape
        children = points.transpose(1, 2).reshape(batch, parents, 2, 3)
        # Exclude the source parent itself, even when two centers coincide.
        with torch.no_grad():
            distances = torch.cdist(centers, centers)
            distances.diagonal(dim1=1, dim2=2).fill_(float("inf"))
            neighbors = distances.topk(min(12, parents - 1), largest=False).indices
        rows = torch.arange(batch, device=points.device)[:, None, None]

        def neighbor(key):
            return charts[key][rows, neighbors].unsqueeze(2)

        delta = children.unsqueeze(3) - neighbor("mu")
        scale = neighbor("local_scale").squeeze(-1).clamp_min(1e-6)
        u = (delta * neighbor("t1")).sum(-1) / scale
        v = (delta * neighbor("t2")).sum(-1) / scale
        a, b, c = neighbor("abc").unbind(-1)
        height = a * u.square() + b * u * v + c * v.square()
        other_normal = neighbor("n_pred")
        source_normal = charts["n_pred"][:, :, None, None, :]
        alignment = (source_normal * other_normal).sum(-1)
        residual = height - (delta * other_normal).sum(-1) / scale
        parent_scale = charts["local_scale"].clamp_min(1e-6)
        # Project the neighbor's normal correction onto the source normal.
        shift = residual * scale * alignment / parent_scale.unsqueeze(2)
        valid = neighbor("frame_valid").squeeze(-1)
        if self.gated:
            # Symmetric height support and normal agreement distinguish nearby
            # parallel sheets even when PCA chooses opposite normal signs.
            parent_delta = -delta
            axial = (parent_delta * source_normal).sum(-1) / parent_scale.unsqueeze(2)
            support = torch.exp(-0.5 * (u.square() + v.square()))
            support = support * alignment.pow(4) * torch.exp(-8 * (residual.square() + axial.square()))
            weights = valid * support
        else:
            weights = valid.expand_as(shift)

        near = min(4, (neighbors.shape[-1] + 1) // 2)
        def estimate(start, end):
            w = weights[..., start:end]
            mass = w.sum(-1)
            correction = (w * shift[..., start:end]).sum(-1) / mass.clamp_min(1e-8)
            confidence = mass / (end - start)
            return correction, confidence

        inner, inner_support = estimate(0, near)
        outer, outer_support = estimate(near, neighbors.shape[-1])
        if self.gated:
            descriptors = torch.stack((inner, outer, inner_support, outer_support,
                                       (inner - outer).abs()), dim=-1)
            inner_gate, outer_gate = self.blend(descriptors).sigmoid().unbind(-1)
            # Keep the source chart as an explicit fallback when support is low.
            correction = inner_gate * inner_support * inner + outer_gate * outer_support * outer
        else:
            correction = (inner + outer) * 0.5
        correction = 0.25 * torch.tanh(correction / 0.25)
        correction = correction * parent_scale * charts["frame_valid"]
        updated = children + correction[..., None] * source_normal.squeeze(3)
        return updated.flatten(1, 2).transpose(1, 2).contiguous()
