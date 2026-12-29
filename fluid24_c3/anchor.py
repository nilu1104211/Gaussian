"""Invariant multiscale descriptors and learned per-point vector mixing."""
import torch
from torch import nn


@torch.no_grad()
def describe(obs, index=None):
    # obs: complete 2048-point frames. Limit training queries, never the support points.
    b = len(obs)
    center = obs.mean(1,keepdim=True)
    scale = (obs-center).norm(dim=2).amax(1)[:,None,None].clamp_min(1e-7)
    x = (obs-center)/scale
    batch = torch.arange(b,device=x.device)
    p = x if index is None else x[batch[:,None],index]
    d, idx = torch.cdist(p,x,compute_mode='donot_use_mm_for_euclid_dist').topk(48,largest=False,sorted=True)
    rel = x[batch[:,None,None],idx]-p[:,:,None,:]
    steps,features,normals = [],[],[]
    for k in (12,24,48):
        radius = d[:,:,k-1:k].clamp_min(1e-5)
        delta = rel[:,:,:k]/radius.unsqueeze(2)
        w = torch.exp(-1.4*delta.square().sum(-1,keepdim=True))
        w = w / w.sum(2,keepdim=True)
        mid = (w*delta).sum(2,keepdim=True)
        centered = delta-mid
        cov = centered.transpose(-2,-1) @ (centered*w)
        vals,vecs = torch.linalg.eigh(cov)
        vals = vals.clamp_min(0.)
        n = vecs[...,0]
        normals.append(n)
        z,u,v = (delta@vecs).unbind(-1)
        # A local plane and a regularized quadratic patch share the same normal.
        design = torch.stack((torch.ones_like(z),u,v,u*u,u*v,v*v),-1)
        gram = design.transpose(-2,-1) @ (w*design)
        rhs = design.transpose(-2,-1) @ (w*z.unsqueeze(-1))
        eye = torch.eye(6,device=x.device,dtype=x.dtype)
        reg = eye * x.new_tensor([1e-6,.0005,.0005,.0008,.0008,.0008])
        fit = torch.linalg.solve_ex(gram+reg,rhs)[0]
        plane = (z*w.squeeze(-1)).sum(-1,keepdim=True)
        quad = fit[...,0,:]
        res = z.unsqueeze(-1)-design@fit
        rms = (res.square()*w).sum(2).clamp_min(1e-12).sqrt()
        nd = (vals[...,:1]/vals[...,1:2].clamp_min(1e-7)).sqrt()
        flat = vals[...,1:2]/vals[...,2:3].clamp_min(1e-7)
        steps.extend([plane*radius*n,quad*radius*n])
        features.extend([radius*5.,rms*5., nd,flat,mid.squeeze(2).norm(dim=-1,keepdim=True),
                         plane.abs()*5.,quad.abs()*5.,(plane-quad).abs()*5.,
                         ((plane-quad)*quad)*25.,vals[...,:1].sqrt()*radius*100])
        if k==12:
            # Local density regularization is learned from the displacement of the short-neighborhood center.
            short = (rel[:,:,1:7]).mean(2)
            tangent = short - n*(short*n).sum(-1,keepdim=True)
            thickness = vals[...,:1].sqrt()*radius
    # Information about the entire observed cloud, with the same statistic on the training queries.
    q01,med = d[:,:,1].quantile(x.new_tensor([.01,.5]),dim=1)
    rough = thickness.squeeze(-1).quantile(.25,dim=1)
    globals_ = torch.stack((q01/med.clamp_min(1e-6),100*rough,med*20),-1)
    features.extend([globals_[:,None].expand(-1,p.size(1),-1), d[:,:,1:2]/med[:,None,None].clamp_min(1e-6),
                     d[:,:,5:6]*15,(normals[0]*normals[-1]).sum(-1,keepdim=True).abs(),
                     (normals[0]*normals[1]).sum(-1,keepdim=True).abs(),
                     tangent.norm(dim=-1,keepdim=True)*40])
    return torch.cat(features,-1).clamp(-6,6), torch.stack(steps,2), tangent, scale


class Corrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.gates = nn.Sequential(nn.Linear(38,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),
                                   nn.Linear(48,32),nn.SiLU(),nn.Linear(32,9))

    def forward(self, features, proposals, tangent, scale):
        logits = self.gates(features)
        weights = logits[...,:7].softmax(-1)
        # Seventh option is no movement. Bound the tangent contribution separately.
        delta = (proposals*weights[...,:6,None]).sum(2) * (1+.55*logits[...,7:8].tanh())
        delta = delta + .55*logits[...,8:9].tanh()*tangent
        delta = delta / (delta.norm(dim=-1,keepdim=True)/.065).clamp_min(1.)
        return delta*scale

    def correct(self,x,index=None):
        return self(*describe(x,index))
