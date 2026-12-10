"""Shared v1 backbone and observation lookup for the three fluid ablations."""
import torch
from torch import nn

from network.PUCRN import SubNetwork, Transformer_extractor
from network.gaussian_surface_stage import GaussianSurfaceStage
from network.surface_consensus import SurfaceConsensus


@torch.no_grad()
def nearest_observations(query, observed, count=16):
    """Both tensors are B x N x 3 in the same input-patch coordinates."""
    ids = torch.cdist(query, observed).topk(min(count, observed.size(1)), largest=False).indices
    return observed[torch.arange(len(query), device=query.device)[:, None, None], ids]


class ChartNetwork(nn.Module):
    gaussian_stage = GaussianSurfaceStage

    def __init__(self):
        super().__init__()
        # Keep the parameter initialization order of the v1 consensus model.
        self.upsampling_stage_1 = SubNetwork(up_ratio=2)
        self.upsampling_stage_2 = self.gaussian_stage(Transformer_extractor(128, 64))
        self.refinement_stage = SubNetwork(up_ratio=1)
        self.consensus = SurfaceConsensus(gated=True)

    def correct_landing(self, landed, charts, observed, coarse):
        return landed

    def forward(self, points):
        points = points.float().contiguous()
        observed = points.transpose(1, 2).contiguous()
        p1 = self.upsampling_stage_1(points)
        children, charts = self.upsampling_stage_2.forward_with_aux(p1, observed)
        p2 = self.consensus(children, charts)
        p3 = self.correct_landing(self.refinement_stage(p2), charts, observed, p2)
        if self.training:
            return [p.transpose(1, 2).contiguous() for p in (p1, p2, p3)]
        return p3.transpose(1, 2).contiguous()
