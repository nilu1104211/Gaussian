"""After selection only: evaluate all configurations in one domain on common sites."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
import torch

from .common import (MODELS, PROTOCOL, atomic, save_array, save_json, save_rows, digest,
                     read, selected_model, guard_config)
from .refinement import parent, selected_head, cache, weld_rows
from .fluid_test import load_test
from fluid18_refine.metrics import curves, point_scores

REFINED = "B_refine20"
FIELDS = ("CD_x1000","MCFE","extent_RMSE_percent")


def score(row, predictions):
    ids = np.sort(np.random.default_rng(row["seed"]).choice(8192,1024,replace=False))
    sites = row["sr"][ids]
    truth = curves(row["sr"],sites,row["radii"])
    mask = np.isfinite(truth).all(0)
    if "mask" in row:
        mask &= row["mask"]
    errors, result = {}, []
    for name, cloud in predictions.items():
        if cloud.shape != (8192,3) or cloud.dtype != np.float32 or not np.isfinite(cloud).all():
            raise ValueError(f"Invalid points: {name}/{row['id']}")
        if name in ("B",REFINED) and not np.array_equal(cloud[:2048],row["x"]):
            raise ValueError("B must keep the observed points")
        cd = point_scores(cloud,row["gt"])["CD"] * 1000
        xyz = cloud.astype("f8")*row["factor"]+row["offset"]
        delta = (np.ptp(xyz,axis=0)-row["span"])*100
        nearest = xyz[cKDTree(xyz).query(sites)[1]]
        errors[name] = np.abs(curves(xyz,nearest,row["radii"])-truth)
        mask &= np.isfinite(errors[name]).all(0)
        result.append(dict(model=name,group=row["group"],frame=row["id"],
                           CD_x1000=cd,extent_RMSE_percent=float(np.sqrt(np.mean(delta**2)))))
    if mask.sum() < 717:
        raise ValueError(f"Fewer than 717 joint curvature sites at {row['id']}, no silent row removal")
    for item in result:
        item.update(sites=int(mask.sum()),MCFE=float(errors[item["model"]][:,mask].mean()))
    return result,mask,errors


def weld_predictions(base,root,frames):
    surface = digest(root/"test/eval_4x.h5")
    arrays = {}
    for name in MODELS:
        out=base/name
        obj,sha = selected_model(out,name)
        rec = read(out/"test.json")
        p=out/"test.npy"
        if (rec["checkpoint"] != sha or rec["epoch"] != obj["epoch"] or rec["frames"] != frames
                or rec["dataset"] != "weld" or rec["surface"] != surface or digest(p) != rec["prediction"]):
            raise ValueError(f"Unverified predictions for {name}")
        arrays[name] = np.load(p,mmap_mode="r")
        if arrays[name].shape != (82,8192,3):
            raise ValueError(f"Incomplete predictions for {name}")
    return arrays


def run(domain,root,base,workers):
    obj,sha = parent(domain,base)
    head = selected_head(domain,base,sha)
    target=base/"test"
    target.mkdir(exist_ok=True)
    meta=dict(protocol=PROTOCOL,dataset=domain,backbone_sha256=sha,
              head_sha256=digest(base/"refine/best.pth"),
              head_epoch=read(base/"refine/selection.json")["best_epoch"])
    if domain == "weld":
        rows=weld_rows(root,"test")
        arrays=weld_predictions(base,root,[r["id"] for r in rows])
        meta["model_checksums"]={k:read(base/k/"test.json")["checkpoint"] for k in arrays}
    else:
        samples=list(load_test(root))
        folder=base/"evaluation_cache"
        guard_config(folder,dict(dataset=domain,backbone=sha,protocol=PROTOCOL,
                     manifest=digest(root/"test_full_boundary_2048_8192_v1/sample_manifest.csv")))
        rows,=cache(domain,obj,{"test":samples},folder)
        arrays={"B":np.stack([r["raw"] for r in rows])}
        save_array(target/"B.npy",arrays["B"])
    if len(rows) != (82 if domain=="weld" else 732):
        raise ValueError("Incomplete test set")
    print(domain,"test frames",len(rows),flush=True)

    @torch.inference_mode()
    def one(i):
        preds={k:y[i] for k,y in arrays.items()}
        refined=head(torch.from_numpy(preds["B"].copy())).numpy()
        preds[REFINED]=refined
        result,mask,errors=score(rows[i],preds)
        return result,mask,errors,refined

    names=[*arrays,REFINED]
    refined,detail,masks=[],[],[]
    errors={k:[] for k in names}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(results,mask,deltas,p) in enumerate(pool.map(one,range(len(rows)))):
            detail.extend(results)
            masks.append(mask)
            refined.append(p)
            for k in names:
                errors[k].append(deltas[k])
            if (i+1)%25==0 or i+1==len(rows):
                print(domain,"scored",i+1,"/",len(rows),flush=True)
    save_array(target/(REFINED+".npy"),np.stack(refined))
    frames=[r["id"] for r in rows]
    def store_errors(path):
        with path.open("wb") as f:
            np.savez_compressed(f,frame=frames,mask=masks,**errors)
    atomic(target/"errors.npz",store_errors)
    summary=[]
    for name in names:
        group=[r for r in detail if r["model"]==name]
        values=np.array([[r[k] for k in FIELDS] for r in group])
        if domain=="fluid":
            seq=np.array([r["group"] for r in group])
            values=np.stack([values[seq==s].mean(0) for s in np.unique(seq)])
        summary.append(dict(model=name,frames=len(rows),min_sites=min(r["sites"] for r in group),
                            **dict(zip(FIELDS,values.mean(0)))))
        print(domain,summary[-1])
    save_rows(target/"per_frame.csv",detail)
    save_rows(target/"summary.csv",summary)
    meta.update(frames=len(rows),common_sites=int(np.sum(masks)),
                prediction_sha256=digest(target/(REFINED+".npy")),
                tables={name:digest(target/name) for name in ("errors.npz","summary.csv","per_frame.csv")})
    save_json(target/"protocol.json",meta)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("domain",choices=["weld","fluid"])
    p.add_argument("root",type=Path)
    p.add_argument("base",type=Path)
    p.add_argument("workers",type=int)
    args=p.parse_args()
    sys.argv=sys.argv[:1]
    torch.set_num_threads(1)
    run(args.domain,args.root,args.base,args.workers)
