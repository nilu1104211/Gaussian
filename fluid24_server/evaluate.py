"""Paired full-frame test. No test file is read when choosing a checkpoint."""
from __future__ import annotations

import csv
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .common import _atomic, digest, json_read, write

LEVELS = {"clean": 0., "n005": .005, "n010": .01, "n020": .02}
MODELS = ("c3","pucrn")
METRICS = ("CD_x1000","MCFE","extent_RMSE_percent")


def reference_rows(domain,root,smoke=False):
    if smoke:
        from fluid18_refine.datasets import load_split
        yield load_split(domain,"val",root,limit=1)[0]
    elif domain=="fluid":
        from fluid19.fluid_test import load_test
        yield from load_test(root)
    else:
        from fluid19.refinement import weld_rows
        yield from weld_rows(root,"test")


def inputs(row,domain):
    # Precisely the previous Phys23-Noise-v1 frame noise, including weld's ID prefix.
    frame = ("new_" if domain=="weld" else "")+row["id"]
    token = ("Phys23-Noise-v1/"+domain+"/"+frame).encode()
    x = row["x"]
    r = np.linalg.norm(x.astype("f8")-x.mean(0,dtype="f8"),axis=-1).max()
    z = np.random.default_rng(int(sha256(token).hexdigest()[:16],16)).standard_normal(x.shape)
    return np.stack([(x+s*r*z).astype("f4") for s in LEVELS.values()])


def _pred_file(folder,i):
    return folder/"pred"/f"{i:05d}.npz"


def _existing(path,frame,sha,checkpoint):
    with np.load(path,allow_pickle=False) as f:
        if (str(f["frame"])!=frame or str(f["input"])!=sha or str(f["model"])!=checkpoint):
            raise ValueError(f"Stale predictions at {path}")
        y,flags,exact = f["pred"],f["active"],bool(f["exact"])
        if y.shape!=(4,8192,3) or y.dtype!=np.float32 or not np.isfinite(y).all() or flags.shape!=(4,):
            raise ValueError(f"Invalid predictions at {path}")
        return y,flags,exact


def infer(domain,model,folder,root,runs,smoke):
    if model=="c3":
        from .c3 import load
        from .network import predict
        backbone,head,anchor,delta=load(domain,folder,runs)
    else:
        from .pucrn import load,predict
        net=load(domain,folder)
    checkpoint = digest(folder/"best.pth")
    if checkpoint!=json_read(folder/"selection.json")["sha256"]:
        raise ValueError("Unknown checkpoint")
    count=0
    for i,row in enumerate(reference_rows(domain,root,smoke)):
        obs=inputs(row,domain)
        sha=sha256(obs.tobytes()).hexdigest()
        path=_pred_file(folder,i)
        count+=1
        if path.is_file():
            _existing(path,row["id"],sha,checkpoint)
            continue
        outputs,active,exact=[],[],False
        for j,x in enumerate(obs):
            seed=int(row["seed"])
            if model=="c3":
                y,triggered=predict(backbone,head,x,seed,anchor,delta)
                if j==0:
                    original,_=predict(backbone,head,x,seed)
                    exact=np.array_equal(y,original)
                    if not triggered and not exact:
                        raise RuntimeError(f"Clean bypass changed an output at {row['id']}")
            else:
                y,triggered=predict(net,x,seed),False
            if y.shape!=(8192,3) or y.dtype!=np.float32 or not np.isfinite(y).all():
                raise ValueError(f"Invalid prediction {model}/{row['id']}")
            outputs.append(y.copy())
            active.append(triggered)
        if sha!=sha256(obs.tobytes()).hexdigest():
            raise ValueError("Model modified a shared input")
        _atomic(path,lambda f:np.savez(f,pred=outputs,active=active,exact=exact,model=checkpoint,
                                       frame=row["id"],input=sha))
        if count==1 or count%20==0:
            print("infer",domain,model,count,"x 4",flush=True)
    expected=1 if smoke else {"fluid":732,"weld":82}[domain]
    if count!=expected:
        raise ValueError(f"Missing references: {count} of {expected}")
    print("inference complete",domain,model,count,flush=True)


def measure(row,outputs):
    from fluid18_refine.metrics import curves,point_scores
    ids=np.sort(np.random.default_rng(row["seed"]).choice(8192,1024,replace=False))
    sites=row["sr"][ids]
    truth=curves(row["sr"],sites,row["radii"])
    common=np.isfinite(truth).all(0)
    if "mask" in row:
        common &= row["mask"]
    scores,errors={},{}
    for key,cloud in outputs.items():
        cd=1000*point_scores(cloud,row["gt"])["CD"]
        xyz=cloud.astype("f8")*row["factor"]+row["offset"]
        extent=float(np.sqrt(np.mean(((np.ptp(xyz,axis=0)-row["span"])*100)**2)))
        near=xyz[cKDTree(xyz).query(sites)[1]]
        errors[key]=np.abs(curves(xyz,near,row["radii"])-truth)
        common &= np.isfinite(errors[key]).all(0)
        if not np.isfinite([cd,extent]).all():
            raise ValueError(row["id"])
        scores[key]=dict(CD_x1000=cd,extent_RMSE_percent=extent)
    for key in outputs:
        scores[key]["MCFE"]=float(errors[key][:,common].mean()) if common.sum()>=717 else None
    return scores,int(common.sum())


def table(path,rows):
    out=io.StringIO(newline="")
    writer=csv.DictWriter(out,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _atomic(path,lambda f:f.write(out.getvalue().encode("utf-8-sig")))


def compare(domain,folder,root,smoke):
    weights={m:digest(folder/m/"best.pth") for m in MODELS}
    for m in MODELS:
        if weights[m]!=json_read(folder/m/"selection.json")["sha256"]:
            raise ValueError(f"Bad {m} checkpoint")
    rows=[]
    for i,row in enumerate(reference_rows(domain,root,smoke)):
        sha=sha256(inputs(row,domain).tobytes()).hexdigest()
        clouds={}
        for m in MODELS:
            path=_pred_file(folder/m,i)
            clouds[m]=_existing(path,row["id"],sha,weights[m])
        cache=folder/"scores"/f"{i:05d}.json"
        source={m:digest(_pred_file(folder/m,i)) for m in MODELS}
        for key in ("x","gt","sr","span","factor","offset","mask","radii","seed"):
            if key in row:
                source[key]=sha256(np.asarray(row[key]).tobytes()).hexdigest()
        data=json_read(cache) if cache.is_file() else {}
        if data.get("source")!=source:
            outputs={(m,l):clouds[m][0][j] for m in MODELS for j,l in enumerate(LEVELS)}
            s,sites=measure(row,outputs)
            line=[]
            for j,level in enumerate(LEVELS):
                for m in MODELS:
                    line.append(dict(domain=domain,model=m,frame=row["id"],group=row["group"],
                                     level=level,sites=sites,gate=int(clouds[m][1][j]) if m=="c3" else "",
                                     clean_exact=int(clouds[m][2]) if m=="c3" and j==0 else "",
                                     **s[m,level]))
            data=dict(source=source,rows=line)
            write(cache,data)
        rows.extend(data["rows"])
        if i%25==0:
            print("score",domain,i+1,flush=True)
    n=1 if smoke else {"fluid":732,"weld":82}[domain]
    if len(rows)!=n*8 or len({r["frame"] for r in rows})!=n:
        raise ValueError("Incomplete result set")
    groups=sorted({r["group"] for r in rows})
    summary=[]
    for level in LEVELS:
        for metric in METRICS:
            stats={}
            for model in MODELS:
                use=[r for r in rows if r["model"]==model and r["level"]==level and r[metric] is not None]
                if not use or (domain=="fluid" and {r["group"] for r in use}!=set(groups)):
                    raise ValueError(f"Insufficient joint {metric} coverage, {domain}/{level}")
                if domain=="fluid":
                    value=np.mean([np.mean([r[metric] for r in use if r["group"]==g]) for g in groups])
                else:
                    value=np.mean([r[metric] for r in use])
                stats[model]=float(value)
            summary.append(dict(domain=domain,level=level,metric=metric,n=len(use),**stats,
                                c3_vs_pucrn_pct=100*(1-stats["c3"]/stats["pucrn"]) if stats["pucrn"] else None))
    gate={l:sum(r["gate"] for r in rows if r["level"]==l and r["model"]=="c3") for l in LEVELS}
    same=sum(r["clean_exact"] for r in rows if r["level"]=="clean" and r["model"]=="c3")
    table(folder/"frames.csv",rows)
    table(folder/"compare.csv",summary)
    write(folder/"audit.json",dict(split="val_probe" if smoke else "test",levels=LEVELS,weights=weights,
                                  clean_exact=same,n=n,gate=gate,mcfe_n=summary[1]["n"],
                                  files={p:digest(folder/p) for p in ("frames.csv","compare.csv")}))
    print(domain,"C3 clean exact",same,"/",n,"gate",gate,folder/"compare.csv",flush=True)
