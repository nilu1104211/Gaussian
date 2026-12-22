"""Serial launcher for one GPU. No model packages shared between Python workers."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

from .common import (ROOT, OUTPUT, MODELS, EPOCHS, HEAD_EPOCHS, exclusive, read, save_json,
                     digest, selected_model, contour_root, fluid_checkpoint)
from .data19 import prepare, read_frames


def plan(which):
    rows=[]
    if which in ("both","weld"):
        rows += [("weld",k,EPOCHS) for k in MODELS]
        rows += [("weld","refine",HEAD_EPOCHS)]
    if which in ("both","fluid"):
        rows += [("fluid","refine",HEAD_EPOCHS)]
    return rows


def locate(path, candidates, marker):
    if path:
        return path.resolve()
    return next((p for p in candidates if (p/marker).is_file()), candidates[0])


def verify_weld(data,out,need_test):
    from weld5c_proj.contours import _read, _training
    from .common import code_id
    _read(contour_root(data),*_training(data))
    for name in MODELS:
        code_id(name)
    patch=prepare(data,out/"prepared")
    read_frames(data,"val")
    if need_test:
        checks={k:v for v,k in (s.split() for s in (ROOT/"weld5c/checksums.txt").read_text().splitlines())}
        for f in ("test.txt","test/eval_4x.h5"):
            if digest(data/f) != checks[f]:
                raise ValueError(f"Wrong test input {data/f}")
    print("Verified weld repairs, contours, split and 5200 new patches:",patch,flush=True)
    return patch


def verify_fluid(root,need_test):
    import csv
    from .fluid_test import _MANIFEST
    print("Frozen fluid B:",fluid_checkpoint()[0])
    groups=set()
    for split,n,count in [("train",6247,80),("val",810,10),("test",732,10)]:
        if split=="test" and not need_test:
            continue
        directory=root/(split+"_full_boundary_2048_8192_v1")
        manifest=directory/"sample_manifest.csv"
        if split=="test" and digest(manifest)!=_MANIFEST:
            raise ValueError(f"Wrong Phys-Liquid test manifest at {manifest}")
        with manifest.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        seq={r["sequence_id"] for r in rows}
        if (len(rows)!=n or len(seq)!=count or groups & seq
                or len({(r["sequence_id"],int(r["frame_id"])) for r in rows})!=n
                or any(r["split"]!=split or r["status"]!="success" for r in rows)):
            raise ValueError(f"Incorrect or overlapping Phys-Liquid data: {manifest}")
        if split!="test":
            summary=read(directory/"generation_summary.json")
            if (not summary["full_split_complete"] or summary["failed"] or not summary["complete"]
                    or read(directory/"sampling_config.json")["split"]!=split):
                raise ValueError(f"Incomplete data {directory}")
        groups.update(seq)
        for row in rows:
            for field in ("bundle_path","reference_mesh_path"):
                path=directory/row[field]
                if not path.is_file():
                    raise FileNotFoundError(path)
        print("Verified fluid",split,len(rows),"frames",len(seq),"sequences",flush=True)


def child(module,*args):
    cmd=[sys.executable,"-B","-u","-m","fluid19."+module,*map(str,args)]
    print("RUN",*cmd,flush=True)
    subprocess.run(cmd,check=True,cwd=ROOT)


def run(args):
    tasks=plan(args.only)
    domains=list(dict.fromkeys(d for d,_,_ in tasks))
    roots=dict(weld=args.weld_root,fluid=args.fluid_root)
    for i,(domain,name,epochs) in enumerate(tasks,1):
        print(f"{i:02d} {domain:5s} {name:12s} {epochs} epochs")
    print("Roots:",{k:str(roots[k]) for k in domains},"Output:",args.out,flush=True)
    if args.plan:
        return
    print("Free disk GiB",round(shutil.disk_usage(args.out).free/2**30,2),flush=True)
    failed=[]
    def attempt(label,func,*params):
        try:
            func(*params)
            print("OK",label,flush=True)
            return True
        except Exception:
            traceback.print_exc()
            print("FAILED",label,flush=True)
            failed.append(label)
            return False
    need_test=not (args.train_only or args.check_only)
    patch=args.out/"prepared/train.h5"
    ready={}
    if "weld" in domains:
        ready["weld"]=attempt("weld/data",verify_weld,roots["weld"],args.out,need_test)
    if "fluid" in domains:
        ready["fluid"]=attempt("fluid/data",verify_fluid,roots["fluid"],need_test)
    if args.verify_only:
        if failed:
            raise SystemExit("INCOMPLETE "+", ".join(failed))
        print("VERIFIED",flush=True)
        return
    status=args.out/"queue_status.json"
    def progress(phase):
        save_json(status,dict(phase=phase,failed=failed,domains=domains))
    progress("checking")
    if not args.eval_only:
        with TemporaryDirectory(dir=args.out,prefix="probe-") as tmp:
            ok={}
            for domain,name,_ in tasks:
                if not ready[domain]:
                    continue
                probe=Path(tmp)/domain
                label=domain+"/"+name
                progress("smoke/"+label)
                if name=="refine":
                    if domain=="weld" and not ok["weld/B"]:
                        ok[label]=False
                        continue
                    ok[label]=attempt("smoke/"+label,child,"refinement",domain,roots[domain],
                                      probe,args.workers,"--smoke")
                else:
                    ok[label]=attempt("smoke/"+label,child,"worker","smoke",name,
                                      roots[domain],patch,probe/name)
        if not args.check_only:
            for domain,name,_ in tasks:
                label=domain+"/"+name
                if not ready[domain] or not ok.get(label):
                    continue
                progress("train/"+label)
                base=args.out/domain
                if name=="refine":
                    if domain=="weld" and not ok["weld/B"]:
                        continue
                    ok[label]=attempt(label,child,"refinement",domain,roots[domain],base,args.workers)
                else:
                    ok[label]=attempt(label,child,"worker","train",name,roots[domain],patch,base/name)
    if need_test:
        for domain in domains:
            if not ready[domain] or any(f.startswith((domain+"/","smoke/"+domain+"/")) for f in failed):
                print("Skipping incomplete domain",domain,flush=True)
                continue
            progress("test/"+domain)
            base=args.out/domain
            def evaluate():
                from .refinement import selected_head,parent
                _,sha=parent(domain,base)
                selected_head(domain,base,sha)
                if domain=="weld":
                    for name in MODELS:
                        selected_model(base/name,name)
                    for name in MODELS:
                        child("worker","test",name,roots[domain],patch,base/name)
                child("evaluate",domain,roots[domain],base,args.workers)
            attempt("test/"+domain,evaluate)
    progress("INCOMPLETE" if failed else "DONE")
    if failed:
        raise SystemExit("INCOMPLETE "+", ".join(failed))
    print("DONE", "check" if args.check_only else "training" if args.train_only else "queue",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only",choices=["both","weld","fluid"],default="both")
    for key in ("weld-root","fluid-root"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--out",type=Path,default=OUTPUT)
    p.add_argument("--workers",type=int,default=8)
    modes=p.add_mutually_exclusive_group()
    for key in ("plan","verify-only","check-only","train-only","eval-only"):
        modes.add_argument("--"+key,action="store_true")
    a=p.parse_args()
    if a.workers<1:
        p.error("workers must be positive")
    a.out=a.out.resolve()
    a.weld_root=locate(a.weld_root,[d/"weld5c_v1" for d in (ROOT.parent,ROOT/"data",ROOT,ROOT.parent/"data")],
                       "train/whole_4x.h5")
    a.fluid_root=locate(a.fluid_root,[d/"fluid_resampling/processed" for d in (ROOT.parent,ROOT)],
                        "train_full_boundary_2048_8192_v1/sample_manifest.csv")
    if a.plan:
        run(a)
    else:
        with exclusive(a.out):
            run(a)


if __name__=="__main__":
    main()
