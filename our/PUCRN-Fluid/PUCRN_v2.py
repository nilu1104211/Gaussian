"""PUCRN-Fluid with a support-limited tangent footprint for sparse parents."""
import torch
from torch import nn

from network.PUCRN import CRNet as OriginalCRNet, SubNetwork, Transformer_extractor
from network.gaussian_surface_stage import GaussianSurfaceStage
from network.geometry_utils import local_pca_frame
from network.surface_consensus import SurfaceConsensus


class SupportedGaussianStage(GaussianSurfaceStage):
    """Keep the native chart and cap its sampling radius when local support is low."""

    def compute_frame(self, xyz):
        frame = local_pca_frame(xyz, self.k, return_neighbors=True)
        scale = frame["scale"]                         # [batch, parents, 1], RMS KNN distance
        reference = scale.median(dim=1, keepdim=True).values
        relative = frame.pop("relative_neighbors")
        distance = relative.norm(dim=-1) * scale
        support_count = (distance <= 2.0 * reference).sum(dim=-1, keepdim=True)
        cap = (3.0 * reference / scale).clamp(max=1.0)
        frame["tangent_factor"] = torch.where(support_count < 4, cap, 1.0)
        return frame

    def adjust_children(self, uv, feature, frame, extra):
        return uv * frame["tangent_factor"].unsqueeze(-2)

    def finish_children(self, feature, uv, frame, extra):
        return dict(extra, tangent_factor=frame["tangent_factor"])


class CRNet(OriginalCRNet):
    """Copy of the consensus constructor; keep module names and initialization order."""

    def __init__(self, variant="consensus"):
        if variant != "consensus":
            raise ValueError("PUCRN-Fluid v2 uses the consensus architecture")
        nn.Module.__init__(self)
        self.variant = variant
        self.upsampling_stage_1 = SubNetwork(up_ratio=2)
        self.upsampling_stage_2 = SupportedGaussianStage(Transformer_extractor(128, 64))
        self.refinement_stage = SubNetwork(up_ratio=1)
        self.consensus = SurfaceConsensus(gated=True)
