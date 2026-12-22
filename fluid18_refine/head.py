"""55 trainable parameters on a frozen B point cloud. Geometry proposals are detached."""
import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree

from weld5c_tune.post import adjust
from weld5c_tune.surface_post import _project


class FullFrameRefine(nn.Module):
    """One anchored [8192, 3] frame in, same observed points out. Zero logits reproduce the baseline."""
    def __init__(self):
        super().__init__()
        self.gates = nn.Linear(10, 5)
        nn.init.zeros_(self.gates.weight)
        nn.init.zeros_(self.gates.bias)

    def forward(self, cloud):
        if cloud.shape != (8192, 3) or cloud.dtype != torch.float32 or not torch.isfinite(cloud).all():
            raise ValueError("Expected an anchored, finite 8192 x 3 float32 frame")
        obs, p = cloud[:2048], cloud[2048:]
        lower, upper = obs.amin(0), obs.amax(0)
        clipped = p.clamp(min=lower, max=upper)
        # Auxiliary descriptors use only XYZ of this frame, never a target.
        q = cloud.detach().cpu().numpy().astype(np.float64)
        ds, ids = cKDTree(q).query(q[2048:], k=13)
        h = max(np.median(ds[:, -1])*np.sqrt(np.pi/12), 1.e-10)
        offsets = q[ids[:, 1:]]-q[2048:, None, :]
        offsets -= offsets.mean(1, keepdims=True)
        ev, axes = np.linalg.eigh(offsets.transpose(0, 2, 1) @ offsets)
        support = cKDTree(q[:2048]).query(q[2048:])[0]
        geom = np.c_[np.abs(axes[:, :, 0]), ds[:, 1]/h, ds[:, -1]/h,
                     support/h, ev[:, 0]/np.maximum(ev[:, 1], 1.e-10)]
        feats = torch.cat([((p-clipped).abs()/h).detach(), cloud.new_tensor(geom)], 1)
        logit = self.gates(feats)
        alpha = 0.5*torch.sigmoid(logit[:, :3]-np.log(3.0))
        r = clipped+(1-alpha)*(p-clipped)
        # Compute proposals once. No differentiation through discrete neighborhoods or solvers.
        raw = torch.cat((obs, r), 0).detach().cpu().numpy()
        t = adjust(raw)
        u = _project(raw, t)
        dt = torch.as_tensor(t[2048:].astype('f8')-raw[2048:], device=p.device)
        dn = torch.as_tensor(u[2048:].astype('f8')-t[2048:], device=p.device)
        gain = 1.0+0.5*logit[:, 3:].tanh()
        proposal = (r.double()+gain[:, :1]*dt+gain[:, 1:]*dn).float()
        lo = torch.minimum(lower, r.amin(0))
        hi = torch.maximum(upper, r.amax(0))
        locked = ((r==lo)|(r==hi)|(proposal<lo)|(proposal>hi)).any(1)
        # Preserve the original solver's rejection of out-of-box moves.
        locked = locked | torch.as_tensor((u[2048:]==raw[2048:]).all(1), device=p.device)
        out = torch.cat((obs, torch.where(locked[:, None], r, proposal)), 0)
        if not torch.equal(out.amin(0), lo) or not torch.equal(out.amax(0), hi):
            raise RuntimeError("Invalid correction or changed retracted spans")
        return out
