"""Evaluate all proposals on complete Phys-Liquid validation with a common curvature mask."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import time

from .proposals import NEW, ROOT, CACHE, OUT, np
from scipy.spatial import cKDTree

sys.path.insert(0, str(ROOT/"compare"))
from evaluate_pugaussian_protocol import point_scores
from phys_liquid.geometry_metrics import read_obj, curvature
from phys_liquid.fluid_test_common import sample_seed

VAL = ROOT/"tmp/fluid6_sampling_val810/val_full_boundary_2048_8192_v1"
METHODS = ("B","head20","head20_free","head20_radius")+NEW


def records():
    with (VAL/"sample_manifest.csv").open(encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda r:(r["sequence_id"],int(r["frame_id"])))
    assert len(rows)==810 and all(r["split"]=="val" and r["status"]=="success" for r in rows)
    groups = sorted(set(r["sequence_id"] for r in rows))
    assert len(groups)==10
    for group in groups:
        sub = [r for r in rows if r["sequence_id"]==group]
        assert len(sub)==81
        v,f = read_obj(VAL/sub[0]["reference_mesh_path"])
        length = float(np.linalg.norm(np.ptp(v,axis=0)))
        area = np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1).sum()/2
        cal = length,v.mean(0),np.array([3,5,8])*np.sqrt(area/8192)/length
        for j,r in enumerate(sub):
            yield f"{group}_{int(r['frame_id']):04d}",j,r,cal


def curves(cloud,sites,radii):
    return np.stack([curvature(cloud,sites,r)[0] for r in radii])


def evaluate(job):
    key, pos, item, cal = job
    name = key+".npz"
    dest = OUT/"scores"/name
    src = OUT/"proposals"/name
    for _ in range(300):
        if src.is_file():
            break
        time.sleep(1)
    with np.load(src) as z:
        uid = str(z["uid"])+sha256(Path(__file__).read_bytes()).hexdigest()
        assert str(z["frame"])==key
        if dest.exists():
            with np.load(dest) as prior:
                if str(prior["uid"]) != uid or str(prior["frame"])!=key:
                    raise ValueError("Score cache mismatch: "+key)
            return
        variants = [z[m] for m in NEW]
        drift = z["center_drift"]
    with np.load(VAL/item["bundle_path"]) as z:
        x,gt,sr,scale,center = z["input"],z["gt"],z["scr_reference"],float(z["scale"]),z["center"]
        assert np.array_equal(x,gt[z["input_indices"]])
    v,f = read_obj(VAL/item["reference_mesh_path"])
    length,origin,radii = cal
    target = np.ptp(v[np.unique(f)],axis=0)/length
    offset = (center-origin)/length
    gt_cloud = (sr.astype("f8")*scale+center-origin)/length
    rng = np.random.default_rng(sample_seed(item["sequence_id"],int(item["frame_id"])))
    sites = gt_cloud[np.sort(rng.choice(8192,1024,replace=False))]
    truth = curves(gt_cloud,sites,radii)
    # Reuse per-site errors, never averages from another mask.
    with np.load(CACHE/"scores"/name) as base, np.load(CACHE/"radius"/name) as extra:
        assert str(base["frame"])==str(extra["frame"])==key
        assert tuple(base["methods"][[0,2,4]]) == METHODS[:3]
        assert extra["methods"][-1] == METHODS[3]
        cd = list(base["cd"][[0,2,4]])+[extra["cd"][-1]]
        ext = list(base["extent"][[0,2,4]])+[extra["extent"][-1]]
        err = list(base["errors"][[0,2,4]])+[extra["extra_errors"][-1]]
    for y in variants:
        assert np.array_equal(y[:2048],x) and np.isfinite(y).all()
        cd.append(point_scores(y,gt)["CD"]*1000)
        cloud = y.astype("f8")*(scale/length)+offset
        ext.append(np.sqrt(np.mean((np.ptp(cloud,axis=0)-target)**2))*100)
        queries = cloud[cKDTree(cloud).query(sites)[1]]
        err.append(np.abs(curves(cloud,queries,radii)-truth))
    err = np.stack(err)
    mask = np.isfinite(err).all((0,1))
    assert mask.sum() >= 717 and np.isfinite(cd).all() and np.isfinite(ext).all()
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(stream,frame=key,methods=METHODS,uid=uid,mask=mask,cd=cd,extent=ext,
                 mcfe=err[:,:,mask].mean((1,2)),center_drift=drift,errors=err[4:])
    tmp.replace(dest)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    (OUT/"scores").mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for j,_ in enumerate(pool.map(evaluate,records()),1):
            if j==1 or j%81==0:
                print("scores",j,round(time.monotonic()-start,1),flush=True)
