"""Supplementary 2x2 control of the two gain channels and single-operator removals."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import argparse
import time

from .validate import (CACHE, OUT, VAL, METHODS, np, read_obj, cKDTree,
                       curves, sample_seed, point_scores, records)
from .refine import gain_weights, describe, surface, conserve, adjust, _project, retract, DEFAULT
from .proposals import HEAD_SHA, version

ABLATION = ("tangent_gain","normal_gain","no_half","no_quad")


def ablate(raw, weights):
    g,_,_ = describe(raw, weights)
    half = retract(raw, .5)
    t = adjust(half)
    gt,gn = g.copy(),g.copy()
    gt[:,1] = 1
    gn[:,0] = 1
    lo,hi = half.min(0),half.max(0)
    lock = ((half==lo)|(half==hi)|(t<lo)|(t>hi)).any(1)
    return {"tangent_gain":conserve(raw,surface(half,gt,t)),
            "normal_gain":conserve(raw,surface(half,gn,t)),
            "no_half":conserve(raw,_project(raw,adjust(raw))),
            "no_quad":conserve(raw,np.where(lock[:,None],half,t))}


def evaluate_ablation(job):
    (key,_,row,cal),weights,stamp = job
    fn = key+".npz"
    dest = OUT/"ablation"/fn
    with np.load(CACHE/"outputs"/fn) as z:
        assert str(z["frame"])==key
        raw=z["B"]
    uid = sha256(raw.tobytes()+stamp.encode()).hexdigest()
    if dest.is_file():
        with np.load(dest) as z:
            if str(z["uid"])!=uid:
                raise ValueError("Stale ablation: "+key)
        return
    outputs = ablate(raw,weights)
    with np.load(VAL/row["bundle_path"]) as z:
        x,gt,sr,scale,center=z["input"],z["gt"],z["scr_reference"],float(z["scale"]),z["center"]
        assert np.array_equal(x,gt[z["input_indices"]])
    length,origin,radii=cal
    vertices,faces=read_obj(VAL/row["reference_mesh_path"])
    target=np.ptp(vertices[np.unique(faces)],axis=0)/length
    offset=(center-origin)/length
    reference=(sr.astype("f8")*scale+center-origin)/length
    rng=np.random.default_rng(sample_seed(row["sequence_id"],int(row["frame_id"])))
    sites=reference[np.sort(rng.choice(8192,1024,replace=False))]
    truth=curves(reference,sites,radii)
    cd,ext,errors=[],[],[]
    c=raw.mean(0,dtype="f8")
    for method in ABLATION:
        y=outputs[method]
        assert np.array_equal(y[:2048],x) and np.isfinite(y).all()
        assert np.linalg.norm(y-c,axis=1).max()==np.linalg.norm(raw-c,axis=1).max()
        assert np.linalg.norm(y.mean(0,dtype="f8")-c)<1e-6
        cd.append(point_scores(y,gt)["CD"]*1000)
        cloud=y.astype("f8")*(scale/length)+offset
        ext.append(np.sqrt(np.mean((np.ptp(cloud,axis=0)-target)**2))*100)
        pts=cloud[cKDTree(cloud).query(sites)[1]]
        errors.append(np.abs(curves(cloud,pts,radii)-truth))
    assert np.isfinite(cd).all() and np.isfinite(ext).all()
    tmp=dest.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream,frame=key,uid=uid,methods=ABLATION,cd=cd,extent=ext,errors=errors)
    tmp.replace(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=7)
    args=parser.parse_args()
    assert sha256(DEFAULT.read_bytes()).hexdigest()==HEAD_SHA
    weights=gain_weights()
    (OUT/"ablation").mkdir(parents=True,exist_ok=True)
    stamp=version()+sha256(Path(__file__).read_bytes()).hexdigest()
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(evaluate_ablation,((r,weights,stamp) for r in records())),1):
            if j==1 or j%81==0:
                print("ablated",j,round(time.monotonic()-start,1),flush=True)
