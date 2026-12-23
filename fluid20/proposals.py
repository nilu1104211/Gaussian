"""Generate validation proposals from the frozen Fluid20 candidate cache (no labels)."""
import os
for thread_env in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[thread_env] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import time
import numpy as np

from .refine import (ROOT, DEFAULT, N, adjust, _project, conserve, cross, describe,
                     gain_weights, retract, surface, validate)

CACHE = ROOT / "tmp/fluid20/val810"
OUT = ROOT / "tmp/fluid20/manual810"
HEAD_SHA = "af6c5fe58b171b55dfb03fdaf59edd8db6619eebab3675eb5cda6c3e19ad10a9"
B_SHA = "b7f7db1ac7cdc1832ff5befaba618b4f359574cc60b415073de9d316f9545d22"
NEW = ("manual", "manual_safe", "head_safe", "head_cross_safe", "half_local",
       "half_cross", "adaptive_local", "adaptive_cross")


def version():
    src = Path(__file__).with_name("refine.py")
    return sha256(src.read_bytes()+Path(__file__).read_bytes()).hexdigest()


def make(job):
    key, weights, stamp = job
    dest = OUT / "proposals" / (key+".npz")
    source = CACHE / "outputs" / dest.name
    other = CACHE / "candidates" / dest.name
    uid = sha256((stamp + sha256(source.read_bytes()).hexdigest() +
                  sha256(other.read_bytes()).hexdigest()).encode()).hexdigest()
    if dest.exists():
        with np.load(dest) as saved:
            if str(saved["uid"]) != uid or str(saved["frame"]) != key:
                raise ValueError("Proposal cache mismatch: "+key)
        return
    with np.load(source) as z, np.load(other) as cand:
        assert str(z['frame']) == str(cand['frame']) == key and str(cand['sha']) == B_SHA
        raw = z["B"]
        assert np.array_equal(raw[:N], cand["observed"])
        g, step, adaptive = describe(raw, weights, cand["xyz"], z["ids"])
        old, old_cross = z["head20"], z["head20_free"]
    assert np.array_equal(cross(old, step), old_cross)
    half = retract(raw, .5)
    t = adjust(half)
    manual = _project(half, t)
    local = surface(half, g, t)
    auto = surface(adaptive, g)
    proposals = dict(manual=manual, manual_safe=conserve(raw,manual),
                     head_safe=conserve(raw, old), head_cross_safe=conserve(raw,old_cross),
                     half_local=conserve(raw,local), half_cross=conserve(raw,cross(local,step)),
                     adaptive_local=conserve(raw,auto), adaptive_cross=conserve(raw,cross(auto,step)))
    assert tuple(proposals) == NEW
    c = raw.mean(axis=0,dtype=np.float64)
    radius = np.linalg.norm(raw-c,axis=1).max()
    drift = []
    for name,y in proposals.items():
        validate(y)
        assert np.array_equal(raw[:N],y[:N])
        if name != "manual":
            assert np.linalg.norm(y-c,axis=1).max() == radius
            drift.append(np.linalg.norm(y.mean(0,dtype=np.float64)-c))
    assert max(drift)<1e-6
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(f,frame=key,uid=uid,center_drift=drift,**proposals)
    tmp.replace(dest)


def main(workers):
    assert sha256(DEFAULT.read_bytes()).hexdigest() == HEAD_SHA
    weights = gain_weights()
    keys = sorted(p.stem for p in (CACHE / "outputs").glob("*.npz"))
    if len(keys) != 810:
        raise ValueError("Expected full 810-frame B50 validation cache")
    (OUT/"proposals").mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    stamp = version()
    with ProcessPoolExecutor(workers) as pool:
        for i,_ in enumerate(pool.map(make, ((k,weights,stamp) for k in keys)),1):
            if i==1 or i%81==0:
                print("refined",i,round(time.monotonic()-start,1),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=7)
    main(parser.parse_args().workers)
