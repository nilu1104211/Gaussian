"""Freeze a B checkpoint from the same domain and fit only the 55-parameter head."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from scipy.spatial import cKDTree
import torch

from fluid18_refine import backbone
from fluid18_refine.datasets import WELD_L, _validation, load_split
from fluid18_refine.head import FullFrameRefine
from fluid18_refine.metrics import compare, prepare_validation
from fluid18_refine.train import cache_row, validate, publish
from compare.phys_liquid.fluid_test_common import sample_seed
from weld5c.weldset import normalize

from .common import (ROOT, PROTOCOL, HEAD_EPOCHS, digest, read, code_id, guard_config, seed,
                     save_checkpoint, selected_model, save_json, fluid_checkpoint)
from .data19 import read_frames


def weld_rows(root, split, limit=None):
    x, gt, frames = read_frames(root, split)
    if split == "train":
        x, gt, radius = normalize(x, gt)
        return [dict(id=key, x=x[i], gt=gt[i], factor=float(radius[i]/WELD_L),
                     span=np.ptp(gt[i].astype("f8"), axis=0)*radius[i]/WELD_L)
                for i, key in enumerate(frames[:limit])]
    rows = []
    with h5py.File(root / split / "eval_4x.h5") as h:
        length, origin = h.attrs["L"], h.attrs["origin"]
        if not np.isclose(length, WELD_L):
            raise ValueError("Weld coordinate scale changed")
        for i,key in enumerate(frames[:limit]):
            h0 = np.sqrt(json.loads(h["row"][i])["area"]/8192)/length
            row = _validation(key, h["split_group"].asstr()[i], x[i], gt[i],
                              h["scr_reference"][i], h["scale"][i], h["center"][i],
                              origin, length, h["span"][i]/length, h0*np.array([4,5,8]),
                              sample_seed("weld_new", int(key)))
            row["mask"] = h["original_common_mask"][i].astype(bool)
            rows.append(row)
    return rows


def parent(domain, base, smoke=False):
    if domain == "weld":
        return selected_model(base/"B", "B", smoke)
    if domain != "fluid":
        raise ValueError(domain)
    # The native fluid checkpoint is pinned by the original validation selection.
    return fluid_checkpoint()


def predictor(domain, obj):
    if domain == "fluid":
        if obj != fluid_checkpoint()[0]:
            raise ValueError("Mismatched fluid backbone")
        obj = torch.load(obj, map_location="cpu", weights_only=True)
        if obj["epoch"] != backbone.WEIGHTS["fluid"][0]:
            raise ValueError("Wrong fluid B epoch")
    elif domain != "weld" or obj["config"]["dataset"] != domain or obj["config"]["model"] != "B":
        raise ValueError("Mismatched weld backbone")
    sys.path.insert(0, str(ROOT/"our/PUCRN-Fluid"))
    from fluid10_direction import build_net
    from frame import merge_frame, patch_candidates
    from network import point_ops
    point_ops._cuda_ops = None
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = domain == "fluid"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = build_net("B")
    net.load_state_dict(obj["model"], strict=True)
    net.eval().requires_grad_(False).cuda()

    @torch.inference_mode()
    def predict(x):
        return merge_frame(x, patch_candidates(net, x), "anchored")
    return predict


def cache(domain, obj, splits, dest):
    fn = None
    result = []
    for split, samples in splits.items():
        directory = dest/"cache"/split
        directory.mkdir(exist_ok=True,parents=True)
        rows = []
        for i in range(len(samples)):
            path = directory/f"{i:05d}.npz"
            sample = samples[i]
            if not path.is_file() and fn is None:
                fn = predictor(domain, obj)
            if not path.is_file():
                seed(sample_seed("weld_new",int(sample["id"])) if domain == "weld" else
                     sample_seed(sample["group"],int(sample["id"].rsplit("_",1)[1])))
            rows.append(cache_row(path, sample, fn))
            if (i+1)%100 == 0 or i == 0 or i+1 == len(samples):
                print(domain, "cache", split, i+1, "/", len(samples), flush=True)
        result.append(rows)
    return result


def loss(head, row):
    p = head(torch.from_numpy(row["raw"]))
    y = torch.from_numpy(row["gt"])
    q = p.detach().numpy()
    # Uniform two-way squared CD. No confidence, strong/weak labels or masks.
    i = cKDTree(row["gt"]).query(q)[1]
    j = cKDTree(q).query(row["gt"])[1]
    cd = (p-y[i]).square().sum(1).mean() + (y-p[j]).square().sum(1).mean()
    span = p.new_tensor(row["span"])/row["factor"]
    ext = (p.amax(0)-p.amin(0)-span).square().mean()
    return torch.stack((cd,ext))


def fit(domain, out, cfg, train, val, pool, state=None):
    head = FullFrameRefine()
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg["lr"])
    if sum(p.numel() for p in head.parameters()) != 55:
        raise ValueError("Unexpected refinement model")
    for _ in pool.map(prepare_validation, val):
        pass
    compare(head, val[0], check_init=True)
    if state is None:
        fixed, _ = validate(None, val, 0, domain, pool, (None,None))
        state = dict(config=cfg, history=[fixed], best=None)
    else:
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["adam"])
    for epoch in range(len(state["history"]), cfg["epochs"]+1):
        start = time.monotonic()
        head.train()
        order = np.random.default_rng(cfg["seed"]+epoch).permutation(len(train))
        sums = np.zeros(2)
        for pos in range(0, len(order), cfg["batch"]):
            ids = order[pos:pos+cfg["batch"]]
            optimizer.zero_grad(set_to_none=True)
            terms = torch.stack(list(pool.map(lambda i: loss(head,train[i]),ids))).mean(0)
            if not torch.isfinite(terms).all():
                raise FloatingPointError("Invalid refinement objective")
            terms.sum().backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            sums += terms.detach().numpy()*len(ids)
            if (pos+len(ids))%800 == 0:
                print(domain, epoch, "train", pos+len(ids), "/", len(order), flush=True)
        if epoch == 1 and not any(torch.count_nonzero(p).item() for p in head.parameters()):
            raise RuntimeError("Refinement head did not learn")
        metrics, rows = validate(head, val, epoch, domain, pool, (sums/len(order)).tolist())
        state["history"].append(metrics)
        if state["best"] is None or metrics["CD_x1000"] < state["best"]["metrics"]["CD_x1000"]:
            state["best"] = dict(config=cfg, epoch=epoch, metrics=metrics,
                                 head={k:v.clone() for k,v in head.state_dict().items()})
            state["best_rows"] = rows
        state.update(head=head.state_dict(),adam=optimizer.state_dict())
        save_checkpoint(out/"last.pth",state)
        publish(out,state)
        print(domain, "refine", epoch, "/", cfg["epochs"], "best",state["best"]["epoch"],
              "seconds",round(time.monotonic()-start,1), flush=True)
    return state


def selected_head(domain, base, sha, smoke=False):
    dest = base/"refine"
    cfg, rec = read(dest/"config.json"), read(dest/"selection.json")
    if rec.get("sha256") != digest(dest/"best.pth"):
        raise ValueError(f"Incomplete or damaged refinement selection: {dest}")
    state = torch.load(dest/"best.pth", map_location="cpu", weights_only=True)
    if (cfg["protocol"] != PROTOCOL or cfg["dataset"] != domain or cfg["smoke"] != smoke
            or cfg["backbone_sha256"] != sha or rec["backbone_sha256"] != sha
            or cfg["code"] != code_id("refine") or state["config"] != cfg
            or rec["completed_epochs"] != (1 if smoke else HEAD_EPOCHS)
            or rec["best_epoch"] != state["epoch"] or state["metrics"] != rec["validation"]):
        raise ValueError(f"Invalid or cross-domain refinement weights: {dest}")
    h = FullFrameRefine()
    h.load_state_dict(state["head"], strict=True)
    return h.eval().requires_grad_(False)


def run(domain, root, base, workers, smoke=False):
    obj, sha = parent(domain,base,smoke)
    dest = base/"refine"
    seed(42)
    splits, fingerprints = {}, {}
    for split, n in (("train",8),("val",2)):
        limit = n if smoke else None
        if domain == "fluid":
            rows = load_split("fluid", split, root, limit)
            fingerprints[split] = rows.fingerprint
        else:
            rows = weld_rows(root, split, limit)
            fingerprints[split] = digest(root/split/("whole_4x.h5" if split=="train" else "eval_4x.h5"))
        splits[split] = rows
    if domain == "fluid" and set(splits["train"].calibration) & set(splits["val"].calibration):
        raise ValueError("Fluid sequences overlap")
    cfg = dict(protocol=PROTOCOL,dataset=domain,backbone_sha256=sha,seed=42,batch=8,
               epochs=1 if smoke else HEAD_EPOCHS,lr=.001,smoke=smoke,code=code_id("refine"),
               splits=fingerprints,validation_mask="paired valid sites",loss="uniform bidirectional CD + span MSE")
    guard_config(dest,cfg)
    last = dest/"last.pth"
    state = torch.load(last,map_location="cpu",weights_only=True) if last.exists() else None
    if state and (state["config"]!=cfg or len(state["history"]) > cfg["epochs"]+1):
        raise ValueError("Refinement resume state mismatch")
    if not state and (dest/"best.pth").exists():
        raise ValueError("Missing last.pth for previously trained head")
    if not state or len(state["history"]) <= cfg["epochs"]:
        train,val = cache(domain,obj,splits,dest)
        if {r["id"] for r in train} & {r["id"] for r in val}:
            raise ValueError("Training and validation overlap")
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        with ThreadPoolExecutor(workers) as pool:
            state = fit(domain,dest,cfg,train,val,pool,state)
    publish(dest,state)
    save_checkpoint(dest/"final.pth",dict(config=cfg,epoch=cfg["epochs"],
                    metrics=state["history"][-1],head=state["head"]))
    rec = read(dest/"selection.json")
    rec.update(sha256=digest(dest/"best.pth"),final_sha256=digest(dest/"final.pth"))
    save_json(dest/"selection.json",rec)
    selected_head(domain,base,sha,smoke)
    print("SMOKE OK" if smoke else "TRAINED",domain,"refine",dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain",choices=["fluid","weld"])
    parser.add_argument("root",type=Path)
    parser.add_argument("base",type=Path)
    parser.add_argument("workers",type=int)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    sys.argv=sys.argv[:1]
    torch.set_num_threads(1)
    run(args.domain,args.root,args.base,args.workers,args.smoke)
