"""Train the two C3 branches without updating the original frame network."""
from __future__ import annotations

import hashlib
import math
import time
import numpy as np
import torch

from fluid24_c3.anchor import Corrector
from .common import (Frames, SEED, batches, crop, digest, guard, json_read, noisy,
                     normalize, save, seed, write)
from .network import load_backbone, load_refiner, patch_features, weight_paths


class Residual(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=torch.nn.Conv1d(64,3,1)
        torch.nn.init.zeros_(self.layer.weight)
        torch.nn.init.zeros_(self.layer.bias)

    def forward(self,feature):
        return .04*torch.tanh(self.layer(feature))


@torch.no_grad()
def normal(x,idx):
    row=torch.arange(len(x),device=x.device)
    centers=x[row[:,None],idx]
    k=torch.cdist(centers,x).topk(16,largest=False).indices
    near=x[row[:,None,None],k]
    near=near-near.mean(-2,keepdim=True)
    return torch.linalg.eigh(near.transpose(-1,-2)@near)[1][...,0]


def validation_rows(domain, val, smoke):
    if smoke:
        return np.arange(2)
    if domain == "weld":
        return np.arange(0,len(val),8)
    return np.array([np.flatnonzero(np.asarray(val.groups)==group)[4]
                     for group in sorted(set(val.groups))])


@torch.no_grad()
def anchor_sample(domain, val, idx):
    c = val.x[idx]
    rows = []
    for i,x in zip(idx,c.cpu().numpy()):
        token = f"fluid24-val-v1/{domain}/{val.names[i]}/6"
        z = np.random.default_rng(int(hashlib.sha256(token.encode()).hexdigest()[:16],16)).standard_normal(x.shape)
        r = np.linalg.norm(x.astype("f8")-x.mean(0,dtype="f8"),axis=1).max()
        rows.append([x,x+.01*r*z,x+.02*r*z])
    stack = torch.as_tensor(np.asarray(rows,dtype="f4"),device=c.device)
    return None,stack,normal(c,torch.arange(2048,device=c.device)[None].expand(len(c),-1))


@torch.no_grad()
def anchor_score(model,val):
    _,x,n=val
    values=[]
    for k in range(3):
        shift=torch.cat([model.correct(z) for z in x[:,k].split(3)])
        err=shift+x[:,k]-x[:,0]
        nrm=(err*n).sum(-1)
        values.append([(err.square().sum(-1).mean().sqrt()*100).item(),
                       (nrm.square().mean().sqrt()*100).item()])
    assert np.isfinite(values).all()
    # Coordinate and normal RMS on equally represented frame sets, using relative noise units.
    metric=sum((values[j][0]+2*values[j][1])/j for j in (1,2)) + .5*sum(values[0])
    return metric,values


def anchor_loss(model,data,ids,sigma,gen):
    clean = data.x[ids]
    row = torch.arange(len(ids),device=clean.device)[:,None]
    obs = noisy(clean,sigma,gen)
    q = torch.rand(clean.shape[:2],device=clean.device,generator=gen).topk(256).indices
    gt = clean[row,q]
    w = data.w[ids].gather(1,q)
    nv = normal(clean,q)
    err = (obs[row,q]+model.correct(obs,q)-gt)*100
    per = err.square().sum(-1)+2*(err*nv).sum(-1).square()
    dist = torch.minimum(obs.amax(1)[:,None]-obs[row,q],obs[row,q]-obs.amin(1)[:,None])
    per = per+.6*(err.square()*(dist<.018)).sum(-1)
    return ((w*per).sum(1)/w.sum(1).clamp_min(1.)).mean()


@torch.no_grad()
def features(model,anchor,data,ii,sigma,rng,check=False):
    n=len(ii)
    obs,q,target=crop(data,ii,sigma,rng)
    levels=torch.as_tensor(sigma,device=obs.device)
    row=torch.arange(n,device=obs.device)
    corrected=obs[row[:,None],q]+anchor.correct(obs,q)
    local,center,radius=normalize(corrected)
    gt=(target-center)/radius
    p1=model.upsampling_stage_1(local.transpose(1,2).contiguous())
    raw,aux=model.upsampling_stage_2.forward_with_aux(p1)
    mid=model.consensus(raw,aux)
    base,h=patch_features(model.refinement_stage,mid)
    if check:
        assert torch.equal(base,model.refinement_stage(mid))
    # Reference normals supervise the surface component without sacrificing coverage.
    k=torch.cdist(gt,gt).topk(16,largest=False).indices
    near=gt[row[:,None,None],k]
    near-=near.mean(2,keepdim=True)
    normals=torch.linalg.eigh(near.transpose(-1,-2)@near)[1][...,0]
    return base,h,gt,normals,levels


def costs(branch,pack):
    base,h,gt,normal,levels=pack
    move=branch(h)
    pred=(base+move).transpose(1,2)
    row=torch.arange(len(gt),device=gt.device)[:,None]
    with torch.no_grad():
        d=torch.cdist(pred,gt)
        j=d.argmin(2)
        k=d.argmin(1)
    forward=pred-gt[row,j]
    reverse=pred[row,k]-gt
    surface=(forward*normal[row,j]).sum(2).square().mean(1)
    cd=forward.square().sum(2).mean(1)+reverse.square().sum(2).mean(1)
    stability=move.square().sum(1).mean(1)
    value=cd+.75*surface+torch.where(levels==0.,2.,.15)*stability
    return value,cd,surface,stability


@torch.no_grad()
def assess(branch,samples):
    stats=torch.stack([torch.stack(costs(branch,s),1).mean(0) for s in samples])
    stats=stats.reshape(-1,3,4).mean(0).cpu().numpy()*1000
    return stats


def fit_stage(name, domain, data, val, val_idx, folder, total, backbone=None, anchor=None):
    first = name=="anchor"
    init = SEED+int(not first)
    seed(init)
    gen = torch.Generator(device="cuda").manual_seed(init)
    if first:
        module = Corrector().cuda()
        sample = anchor_sample(domain,val,val_idx)
        def evaluate():
            return anchor_score(module,sample)
        def objective(ids,sigma):
            return anchor_loss(module,data,ids,sigma,gen)
    else:
        module = Residual().cuda()
        rng = torch.Generator(device="cuda").manual_seed(SEED+8)
        sample = [features(backbone,anchor,val,val_idx,np.full(len(val_idx),s,"f4"),rng,check=(k==0))
                  for k in range(3) for s in (0.,.01,.02)]
        zero = assess(module,sample)
        def evaluate():
            stats = assess(module,sample)
            return float(np.array([.8,.1,.1])@(stats[:,0]/zero[:,0])), stats.tolist()
        def objective(ids,sigma):
            pack = features(backbone,anchor,data,ids,sigma,gen)
            return costs(module,pack)[0].mean()*1000

    opt = torch.optim.AdamW(module.parameters(),lr=.003,weight_decay=1e-5)
    last = folder/(name+"_last.pth")
    best,selected,done,history = float("inf"),None,0,[]
    if last.exists():
        state = torch.load(last,map_location="cpu",weights_only=True)
        module.load_state_dict(state["current"])
        opt.load_state_dict(state["optim"])
        gen.set_state(state["generator"])
        done,best,selected,history = (state[k] for k in ("step","score","best","history"))
        if done>total or not selected:
            raise ValueError(f"Bad checkpoint: {last}")
        print("Resume",domain,name,done,"/",total,flush=True)
    start=time.monotonic()
    for step,(ids,sigma) in enumerate(batches(len(data),total,init),1):
        if step<=done:
            continue
        opt.zero_grad(set_to_none=True)
        loss = objective(ids,sigma)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(),5. if first else 1.,error_if_nonfinite=True)
        floor = .12 if first else .08
        opt.param_groups[0]["lr"] = .003*(floor+(1-floor)*.5*(1+math.cos(math.pi*step/total)))
        opt.step()
        if step in (1,25,total) or step%(200 if first else 100)==0:
            score,stats = evaluate()
            if not math.isfinite(score) or not float(norm)>0 or not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite or stalled C3 training: {name}/{step}")
            record = dict(step=step, val_score=score, metrics=stats, loss=loss.item(),
                          counts=[8*step,step,step], norm=float(norm))
            history.append(record)
            if score<best:
                best = score
                selected = dict(step=step, state={k:v.detach().cpu().clone() for k,v in module.state_dict().items()})
            save(last,dict(step=step, current=module.state_dict(), optim=opt.state_dict(),
                           generator=gen.get_state(), score=best, best=selected, history=history))
            write(folder/(name+"_history.json"),history)
            print(domain,name,step,"/",total,"val",score,"best",selected["step"],
                  "elapsed",round(time.monotonic()-start,1),flush=True)
    module.load_state_dict(selected["state"])
    summary = dict(step=selected["step"],score=best,counts=[8*total,total,total],
                   selected_counts=[selected["step"]*k for k in (8,1,1)],
                   params=sum(p.numel() for p in module.parameters()))
    return module.eval().requires_grad_(False),summary


def train(domain,train_path,val_path,folder,root,*,smoke):
    folder.mkdir(exist_ok=True,parents=True)
    data,val = Frames(train_path),Frames(val_path)
    if set(data.names).intersection(val.names):
        raise ValueError("Overlapping training and validation frames")
    chosen = validation_rows(domain,val,smoke)
    steps = [2,2] if smoke else [1600,800]
    hashes = [digest(p) for p in weight_paths(domain,root)]
    config = dict(domain=domain,steps=steps,seed=SEED,smoke=smoke,
                  frames=len(data),val_frames=[val.names[i] for i in chosen],
                  sha=[digest(train_path),digest(val_path)],frozen=hashes,mix=[8,1,1])
    guard(folder/"config.json",config)
    if (folder/"selection.json").exists():
        if json_read(folder/"selection.json")["sha256"]!=digest(folder/"best.pth"):
            raise ValueError("C3 checkpoint checksum mismatch")
        print("Already selected",domain,"C3",flush=True)
        return
    net = load_backbone(domain,root).eval().requires_grad_(False)
    original = {k:v.clone() for k,v in net.state_dict().items()}
    anchor,a = fit_stage("anchor",domain,data,val,chosen,folder,steps[0])
    branch,b = fit_stage("residual",domain,data,val,chosen,folder,steps[1],net,anchor)
    if not all(torch.equal(original[k],v) for k,v in net.state_dict().items()):
        raise RuntimeError("Backbone changed")
    if [a["params"],b["params"]]!=[7481,195]:
        raise RuntimeError("Unexpected C3 branch dimensions")
    save(folder/"best.pth",dict(domain=domain,anchor=anchor.state_dict(),residual=branch.state_dict(),
                                 anchor_step=a["step"],step=b["step"],frozen=hashes))
    write(folder/"selection.json",dict(sha256=digest(folder/"best.pth"),frozen_verified=True,
                                       anchor=a,residual=b))


def load(domain,folder,root):
    if digest(folder/"best.pth")!=json_read(folder/"selection.json")["sha256"]:
        raise ValueError("C3 weight mismatch")
    checkpoint=torch.load(folder/"best.pth",map_location="cpu",weights_only=True)
    if domain!=checkpoint["domain"] or checkpoint["frozen"]!=[digest(p) for p in weight_paths(domain,root)]:
        raise ValueError("C3 model and original model do not match")
    anchor,branch=Corrector().cuda(),Residual().cuda()
    anchor.load_state_dict(checkpoint["anchor"])
    branch.load_state_dict(checkpoint["residual"])
    return (load_backbone(domain,root),load_refiner(domain,root),anchor.eval(),branch.eval())
