"""Stage 2 ablation: estimate tangent axes and child spread from same-sheet observations."""
import torch
import torch.nn.functional as F

from fluid6_model import ChartNetwork, nearest_observations
from network.gaussian_surface_stage import GaussianSurfaceStage
from network.geometry_utils import tangent_basis


def ring_plane(uv, height, weight):
    """Weighted plane z = slope dot uv + intercept, in local-spacing units."""
    mass = weight.sum(-1, keepdim=True)
    w = weight / mass.clamp_min(1e-8)
    center = (w[..., None] * uv).sum(-2)
    mean_z = (w * height).sum(-1, keepdim=True)
    u, v = (uv - center.unsqueeze(-2)).unbind(-1)
    z = height - mean_z
    uu, vv, uv_cov = ((w * t).sum(-1) for t in (u*u, v*v, u*v))
    uz, vz = ((w * t * z).sum(-1) for t in (u, v))
    det = (uu * vv - uv_cov.square()).clamp_min(0)
    slope = torch.stack((vv*uz - uv_cov*vz, uu*vz - uv_cov*uz), -1) / det.clamp_min(1e-6)[..., None]
    intercept = mean_z - (slope * center).sum(-1, keepdim=True)
    valid = (mass >= 1.5) & (det[..., None] > 0.02 * (uu + vv).square()[..., None] + 1e-6)
    return slope, intercept, valid


class ObservedGaussian(GaussianSurfaceStage):
    def compute_frame(self, xyz):
        frame = super().compute_frame(xyz)
        frame["parent"] = xyz
        return frame

    @torch.no_grad()
    def prepare_features(self, feature, frame, observed):
        parent = frame["parent"]
        nearby = nearest_observations(parent, observed)
        if nearby.size(-2) < 8:
            return feature, {"axis_ratio": torch.ones_like(parent[..., :2])}
        delta = (nearby - parent.unsqueeze(-2)) / frame["scale"].unsqueeze(-2)
        n, t, b = (frame[key].unsqueeze(-2) for key in ("normal", "tangent", "bitangent"))
        uv = torch.stack(((delta*t).sum(-1), (delta*b).sum(-1)), -1)
        height = (delta*n).sum(-1)
        radius2 = uv.square().sum(-1)
        # A wider normal band away from the parent tolerates real surface bending.
        band = 0.30 + 0.08 * radius2
        weight = torch.exp(-0.5 * (radius2 + (height / band).square()))
        mid = weight.size(-1) // 2
        s1, z1, ok1 = ring_plane(uv[..., :mid, :], height[..., :mid], weight[..., :mid])
        s2, z2, ok2 = ring_plane(uv[..., mid:, :], height[..., mid:], weight[..., mid:])
        agreement = torch.exp(-2 * (s1-s2).square().sum(-1, keepdim=True) - 8 * (z1-z2).square())
        gate = 0.5 * frame["valid"] * ok1 * ok2 * agreement
        slope = 0.5 * (s1+s2)
        fitted = F.normalize(frame["normal"] - slope[..., :1]*frame["tangent"] - slope[..., 1:]*frame["bitangent"], dim=-1)
        normal = F.normalize(torch.lerp(frame["normal"], fitted, gate), dim=-1)
        tangent, bitangent = tangent_basis(normal, frame["tangent"])
        frame.update(normal=normal, tangent=tangent, bitangent=bitangent)
        uv = torch.stack(((delta*tangent.unsqueeze(-2)).sum(-1), (delta*bitangent.unsqueeze(-2)).sum(-1)), -1)
        w = weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)
        centered = uv - (w[..., None]*uv).sum(-2, keepdim=True)
        spread = (w[..., None]*centered.square()).sum(-2).clamp_min(1e-8).sqrt()
        # Change the aspect ratio, preserving the learned geometric mean bandwidth.
        ratio = (spread / spread.prod(-1, keepdim=True).sqrt()).clamp(2/3, 1.5)
        return feature, {"axis_ratio": (gate * ratio.log()).exp()}

    def adjust_children(self, uv, feature, frame, extra):
        return uv * extra["axis_ratio"].unsqueeze(-2)


class CRNet(ChartNetwork):
    gaussian_stage = ObservedGaussian
