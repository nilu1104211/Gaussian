"""Stage 3 ablation: correct a final landing using the source chart and observed heights."""
import torch
from fluid6_model import ChartNetwork, nearest_observations


class HalfNormalControl(ChartNetwork):
    """Frozen comparison: keep the tangential step and halve the normal step."""
    def correct_landing(self, landed, charts, observed, coarse):
        rows = torch.arange(landed.size(0), device=landed.device)[:, None]
        normal = charts["n_pred"][rows, charts["parent_idx"]].transpose(1, 2)
        return landed - 0.5 * ((landed-coarse)*normal).sum(1, keepdim=True)*normal


class CRNet(ChartNetwork):
    def correct_landing(self, landed, charts, observed, coarse):
        xyz = landed.transpose(1, 2)
        # The v1 generator supplies the source index of every child.
        rows = torch.arange(xyz.size(0), device=xyz.device)[:, None]
        source = charts["parent_idx"]
        center, scale, normal, t1, t2, abc, valid = (
            charts[k][rows, source] for k in ("mu", "local_scale", "n_pred", "t1", "t2", "abc", "frame_valid"))
        local_scale = scale.clamp_min(1e-6).unsqueeze(-2)
        def coordinates(points):
            d = (points - center.unsqueeze(-2)) / local_scale
            u, v, z = [(d * axis.unsqueeze(-2)).sum(-1) for axis in (t1, t2, normal)]
            a, b, c = abc.split(1, dim=-1)
            return u, v, z - (a*u.square() + b*u*v + c*v.square())

        u, v, error = coordinates(xyz.unsqueeze(-2))
        neighbors = nearest_observations(xyz, observed)
        if neighbors.size(-2) < 8:
            return landed
        with torch.no_grad():
            ou, ov, oe = coordinates(neighbors)
            offset2 = (ou-u).square() + (ov-v).square()
            weight = torch.exp(-0.5*offset2 - 8*oe.square())
            mid = weight.size(-1) // 2
            def estimate(w, e):
                mass = w.sum(-1, keepdim=True)
                shift = (w*e).sum(-1, keepdim=True) / mass.clamp_min(1e-8)
                return shift, mass
            near, mass1 = estimate(weight[..., :mid], oe[..., :mid])
            far, mass2 = estimate(weight[..., mid:], oe[..., mid:])
            reliable = valid * (mass1 >= 1.5) * (mass2 >= 1.5)
            agreement = torch.exp(-((near-far)/0.15).square())
            target = 0.5*(near+far)
        # Preserve the native tangential displacement. Correct at most 0.05 local spacings.
        shift = 0.05 * scale * reliable * agreement * torch.tanh((target-error)/0.2)
        return (xyz + shift * normal).transpose(1, 2).contiguous()
