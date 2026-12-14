"""L3 scratch direction ablations. No changes to archived L3 code or state dictionaries."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from network.PUCRN import CRNet
from network.geometry_utils import local_pca_frame, tangent_basis


DIRECTIONS = {"G1": "linear_pi", "G2": "double_angle"}
DESCRIPTION = {k: dict(direction_head=v, head_channels=12 if k == "G1" else 13)
               for k, v in DIRECTIONS.items()}


def decode_angle(raw, direction):
    if direction == "G1":
        return math.pi * raw[..., 8:9]
    if direction != "G2":
        raise ValueError(f"Unknown direction: {direction}")
    # atan2 is invariant to positive scaling. Guard both inputs before atan2,
    # since selecting a fallback afterwards still backpropagates through (0,0).
    c, s = raw[..., 8:9], raw[..., 12:13]
    valid = c.square() + s.square() >= 1e-12
    c = torch.where(valid, c, torch.zeros_like(c))
    s = torch.where(valid, s, torch.ones_like(s))
    return .5 * torch.atan2(s, c)


class DirectionStage(nn.Module):
    """The default L3 quadratic chart. Only change the angle of the paired samples."""

    def __init__(self, base, direction):
        super().__init__()
        if base.mode != "quadratic" or base.sampling != "deterministic" or base.rho != 1.0:
            raise ValueError("Expected the L3 quadratic deterministic stage")
        self.direction = direction
        self.feature_extractor = base.feature_extractor
        self.param_head = base.param_head
        self.k = base.k
        self.center_bound, self.normal_bound = base.center_bound, base.normal_bound
        self.sigma_min, self.sigma_max, self.height_bound = base.sigma_min, base.sigma_max, base.height_bound
        old = self.param_head[-1]
        with torch.no_grad():
            if direction == "G1":
                old.bias[8] = .25  # pi / 4 at zero features, same initial angle as L3
            elif direction == "G2":
                # Keep the original a,b,c in channels 9:12. Build the extra channel
                # after initializing all shared layers so their draws match L3.
                with torch.random.fork_rng(devices=[]):
                    new = nn.Conv1d(old.in_channels, 13, 1)
                    new.weight[:12].copy_(old.weight)
                    new.bias[:12].copy_(old.bias)
                    nn.init.normal_(new.weight[12:], std=1e-3)
                    new.bias[8], new.bias[12] = 0., 1.  # cos(2*theta), sin(2*theta)
                self.param_head[-1] = new
            else:
                raise ValueError(f"Unknown direction: {direction}")

    def forward_with_aux(self, points, parent_features=None):
        feature = self.feature_extractor(points)
        xyz = points.transpose(1, 2)
        frame = local_pca_frame(xyz, self.k)
        scale = frame["scale"]
        geometry = torch.cat((frame["ratios"], scale), dim=-1)
        raw = self.param_head(torch.cat((feature, geometry.transpose(1, 2)), dim=1)).transpose(1, 2)
        mu = xyz + self.center_bound * scale * raw[..., :3].tanh()
        sigma = scale * (self.sigma_min + (self.sigma_max - self.sigma_min) * raw[..., 3:5].sigmoid())
        normal = F.normalize(frame["normal"] + self.normal_bound * raw[..., 5:8].tanh(), dim=-1)
        tangent, bitangent = tangent_basis(normal, frame["tangent"])
        theta = decode_angle(raw, self.direction)
        axis = torch.cat((theta.cos(), theta.sin()), dim=-1)
        uv = sigma.unsqueeze(-2) * torch.stack((axis, -axis), dim=-2)
        u, v = uv.unbind(-1)
        abc = self.height_bound * raw[..., 9:12].tanh()
        a, b, c = abc.split(1, dim=-1)
        height = scale * (a * (u / scale).square() + b * (u / scale) * (v / scale) + c * (v / scale).square())
        generated = (mu.unsqueeze(-2) + u[..., None] * tangent.unsqueeze(-2)
                     + v[..., None] * bitangent.unsqueeze(-2) + height[..., None] * normal.unsqueeze(-2))
        count = xyz.shape[1]
        aux = dict(mu=mu, n_pred=normal, t1=tangent, t2=bitangent, sigma=sigma,
                   abc=abc, local_scale=scale, height=height, frame_valid=frame["valid"],
                   pca_ratios=frame["ratios"],
                   parent_idx=torch.arange(count, device=points.device).repeat_interleave(2)[None].expand(points.shape[0], -1),
                   child_idx=torch.arange(2, device=points.device).repeat(count)[None].expand(points.shape[0], -1))
        return generated.flatten(1, 2).transpose(1, 2).contiguous(), aux

    def forward(self, points):
        return self.forward_with_aux(points)[0]


def build_net(direction):
    net = CRNet("consensus")
    net.upsampling_stage_2 = DirectionStage(net.upsampling_stage_2, direction)
    return net
