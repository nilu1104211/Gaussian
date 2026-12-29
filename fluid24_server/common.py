"""Shared 80/10/10 sampler. Intensities always use the clean full-frame radius."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "compare/phys-liquid-runs"
LEVELS = (0.,)*8 + (.01,.02)
SEED = 241231


def seed(value):
    value = int(value)
    random.seed(value)
    np.random.seed(value % 2**32)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(2**21),b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic(path, producer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.part")
    with tmp.open("wb") as f:
        producer(f)
    tmp.replace(path)


def save(path, obj):
    _atomic(path,lambda f:torch.save(obj, f))


def write(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    _atomic(path,lambda f:f.write((text+"\n").encode("utf-8")))


def read(path):
    return Path(path).read_text(encoding="utf-8-sig")


def json_read(path):
    return json.loads(read(path))


def guard(path, obj):
    if path.exists():
        if json_read(path) != obj:
            raise ValueError(f"Protocol changed at {path}. Choose a fresh OUT_DIR.")
    else:
        write(path, obj)


class Frames:
    def __init__(self, path, device="cuda"):
        with np.load(path, allow_pickle=False) as z:
            self.names = z["frame"].tolist()
            self.groups = z["group"].tolist()
            for key in ("x","y","idx","w"):
                v = torch.from_numpy(z[key]).to(device=device)
                setattr(self, key, v.long() if key=="idx" else v.float())
        n = len(self)
        if not (len(set(self.names))==len(self.groups)==n and self.x.shape==(n,2048,3)
                and self.y.shape==(n,8192,3) and self.idx.shape==self.w.shape==(n,2048)):
            raise ValueError(f"Unexpected frame pairs: {path}")
        for i in range(0,n,128):
            part = slice(i,i+128)
            x, y = self.x[part],self.y[part]
            r = (x-x.mean(1,keepdim=True)).norm(dim=-1).amax(1)
            if not (torch.isfinite(y).all() and torch.isfinite(self.w[part]).all()
                    and torch.allclose(r,torch.ones_like(r),atol=2e-5)
                    and torch.equal(x,y.gather(1,self.idx[part,:,None].expand(-1,-1,3)))):
                raise ValueError(f"Invalid scale or correspondences in {path}, starting at {i}")

    def __len__(self):
        return len(self.names)


def batches(n,steps,seed):
    """Shuffle frame order and level assignment independently in each 10-draw batch."""
    if n<1 or steps<1:
        raise ValueError((n,steps))
    rng = np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(n) for _ in range((steps*10+n-1)//n)])
    for i in range(steps):
        yield order[i*10:i*10+10],rng.permutation(LEVELS).astype("f4")


def normalize(x):
    center = x.mean(1,keepdim=True)
    radius = (x-center).norm(dim=2).amax(1)[:,None,None].clamp_min(1e-8)
    return (x-center)/radius,center,radius


def noisy(x,sigma,rng):
    sigma = torch.as_tensor(sigma,dtype=x.dtype,device=x.device).reshape(len(x),1,1)
    z = torch.randn(x.shape,generator=rng,device=x.device,dtype=x.dtype)
    return x + sigma*z


@torch.no_grad()
def crop(data,ids,sigma,rng):
    """Select a noisy neighborhood and pair its clean parents with 768 other GT points."""
    dev = data.x.device
    ids = torch.as_tensor(ids,device=dev,dtype=torch.long)
    x,y = data.x[ids],data.y[ids]
    obs = noisy(x,sigma,rng)
    row = torch.arange(len(ids),device=dev)
    pivot = torch.randint(2048,(len(ids),),device=dev,generator=rng)
    q = (obs-obs[row,pivot,None]).square().sum(2).topk(256,largest=False).indices
    parent = data.idx[ids].gather(1,q)
    dist = (y-x[row,pivot,None]).square().sum(2)
    extra = dist.scatter_(1,parent,float("inf")).topk(768,largest=False).indices
    gt = y[row[:,None],torch.cat((parent,extra),1)]
    return obs,q,gt


@torch.no_grad()
def patch(data,ids,sigma,rng):
    obs,q,gt = crop(data,ids,sigma,rng)
    points = obs.gather(1,q[...,None].expand(-1,-1,3))
    points,c,r = normalize(points)
    return points,(gt-c)/r
