"""Fluid10: deterministic G2 pairs, optional learned spacing and source-component loss."""
import torch
from torch import nn
from torch.nn import functional as F

from fluid9_direction import DirectionStage, decode_angle
from network.PUCRN import CRNet
from network.geometry_utils import local_pca_frame, tangent_basis

RISK_RATIO = 3.0
LOG_UPPER = 0.1
MARGIN_H = 0.1
DESCRIPTION = {
    key: dict(direction_head="double_angle", head_channels=13, spacing_head=key in ("B", "D"),
              pair_supervision=key in ("C", "D"), risk_ratio=RISK_RATIO,
              log_spacing_upper=LOG_UPPER, pair_margin_h=MARGIN_H)
    for key in ("B", "C", "D")
}


def spacing_factor(scale, hidden, head):
    """One scalar per parent. Ignore gradients through the detached kNN scale and mask."""
    scale = scale.detach()
    ratio = scale / scale.quantile(.5, dim=1, keepdim=True).clamp_min(1e-12)
    risk = ratio > RISK_RATIO
    if head is None:
        return risk, torch.ones_like(scale)
    log_ratio = ratio.clamp_min(1e-12).log()
    delta = head(torch.cat((hidden, log_ratio.transpose(1, 2)), dim=1)).transpose(1, 2)
    limited = torch.maximum(delta.clamp_max(LOG_UPPER), -log_ratio.clamp_min(0))
    return risk, torch.where(risk, limited.exp(), torch.ones_like(scale))


class PairStage(DirectionStage):
    def __init__(self, base, learned):
        super().__init__(base, "G2")
        self.spacing_head = None
        if learned:
            # Keep all shared parameters and the random stream identical to scratch G2.
            with torch.random.fork_rng(devices=[]):
                self.spacing_head = nn.Conv1d(self.param_head[-1].in_channels + 1, 1, 1)
                nn.init.zeros_(self.spacing_head.weight)
                nn.init.zeros_(self.spacing_head.bias)

    def forward_with_aux(self, points, parent_features=None):
        feature = self.feature_extractor(points)
        xyz = points.transpose(1, 2)
        frame = local_pca_frame(xyz, self.k)
        scale = frame["scale"]
        geometry = torch.cat((frame["ratios"], scale), dim=-1)
        hidden = torch.cat((feature, geometry.transpose(1, 2)), dim=1)
        for i in range(len(self.param_head) - 1):
            hidden = self.param_head[i](hidden)
        raw = self.param_head[-1](hidden).transpose(1, 2)
        risk, g = spacing_factor(scale, hidden, self.spacing_head)
        mu = xyz + self.center_bound * scale * raw[..., :3].tanh()
        sigma = scale * (self.sigma_min + (self.sigma_max - self.sigma_min) * raw[..., 3:5].sigmoid())
        normal = F.normalize(frame["normal"] + self.normal_bound * raw[..., 5:8].tanh(), dim=-1)
        tangent, bitangent = tangent_basis(normal, frame["tangent"])
        theta = decode_angle(raw, "G2")
        axis = torch.cat((theta.cos(), theta.sin()), dim=-1)
        # Re-evaluating the chart at the new UV scales the height by g^2.
        sigma = sigma * g
        uv = sigma.unsqueeze(-2) * torch.stack((axis, -axis), dim=-2)
        u, v = uv.unbind(-1)
        abc = self.height_bound * raw[..., 9:12].tanh()
        a, b, c = abc.split(1, dim=-1)
        height = scale * (a * (u / scale).square() + b * (u / scale) * (v / scale) + c * (v / scale).square())
        generated = (mu.unsqueeze(-2) + u[..., None] * tangent.unsqueeze(-2)
                     + v[..., None] * bitangent.unsqueeze(-2) + height[..., None] * normal.unsqueeze(-2))
        count = xyz.shape[1]
        aux = dict(mu=mu, n_pred=normal, t1=tangent, t2=bitangent, sigma=sigma, abc=abc,
                   local_scale=scale, height=height, frame_valid=frame["valid"], pca_ratios=frame["ratios"],
                   parent_idx=torch.arange(count, device=points.device).repeat_interleave(2)[None].expand(points.shape[0], -1),
                   child_idx=torch.arange(2, device=points.device).repeat(count)[None].expand(points.shape[0], -1),
                   pair=generated, risk=risk.squeeze(-1), spacing=g.squeeze(-1))
        return generated.flatten(1, 2).transpose(1, 2).contiguous(), aux


class PairNet(CRNet):
    def __init__(self, group):
        super().__init__("consensus")
        self.upsampling_stage_2 = PairStage(self.upsampling_stage_2, DESCRIPTION[group]["spacing_head"])

    def forward(self, points, return_aux=False):
        p1 = self.upsampling_stage_1(points.float().contiguous())
        raw, aux = self.upsampling_stage_2.forward_with_aux(p1)
        p2 = self.consensus(raw, aux)
        p3 = self.refinement_stage(p2)
        if not self.training and not return_aux:
            return p3.transpose(1, 2).contiguous()
        stages = [p.transpose(1, 2).contiguous() for p in (p1, p2, p3)]
        return (stages, aux) if return_aux else stages


def build_net(direction):
    return PairNet(direction)


def pair_support(pair, center, radius, h, active):
    """Mean over eligible parents, including in-bound pairs. Inputs are in patch units."""
    if (pair.shape[-2:] != (2, 3) or center.shape != pair.shape[:-2]+(3,) or
            not (radius.shape == h.shape == active.shape == pair.shape[:-2])):
        raise ValueError("Pair geometry dimensions differ from pre-consensus output")
    # A missing label must never introduce a NaN even when it is masked out.
    center = torch.where(active[..., None], center.detach(), 0.)
    radius = torch.where(active, radius.detach(), 0.)
    h = torch.where(active, h.detach(), 1.)
    outside = (pair - center.unsqueeze(-2)).norm(dim=-1) - radius.unsqueeze(-1)
    over = (outside / h.unsqueeze(-1) - MARGIN_H).relu()
    e = F.smooth_l1_loss(over, torch.zeros_like(over), beta=1., reduction="none")
    penalty = .5 * (e.mean(-1) + e.amax(-1))
    return (penalty * active).sum() / active.sum().clamp_min(1), (active & (penalty > 0)).sum()
