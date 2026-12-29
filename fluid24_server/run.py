"""Serial server queue. Each upstream model gets a fresh Python interpreter."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from .common import ROOT, RUNS, digest, guard, json_read, torch, write
from .data import FLUID_ROOT, WELD_ROOT, prepare


def fingerprint():
    folder = Path(__file__).resolve().parent
    sources = [p for p in folder.glob("*.py") if not p.name.startswith("test_")]
    sources.extend([ROOT/"fluid24_c3/anchor.py",ROOT/"fluid23_pair/ops.py",ROOT/"fluid22_pair/data.py"])
    for sub in ("baseline/3DVision-main/PointUpsampling/PUCRN","our/PUCRN-Fluid"):
        base=ROOT/sub
        sources.extend((base/"network").glob("*.py"))
    base=ROOT/"baseline/3DVision-main/PointUpsampling/PUCRN"
    sources.extend([base/key for key in ("main.py","model.py","utils/pc_utils.py")])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(sources)}


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only",choices=("weld","fluid","both"),default="both")
    parser.add_argument("--check-only",action="store_true",help="two training steps per stage and one full validation frame")
    parser.add_argument("--local-cache",action="store_true",help="local smoke only, never for full training")
    parser.add_argument("--pucrn-epochs",type=int,default=100)
    parser.add_argument("--out",type=Path,default=Path(os.environ.get("OUT_DIR",RUNS/"fluid24-noise-v1")))
    parser.add_argument("--runs",type=Path,default=Path(os.environ.get("RUNS_ROOT",RUNS)))
    parser.add_argument("--fluid-root",type=Path,default=FLUID_ROOT)
    parser.add_argument("--weld-root",type=Path,default=WELD_ROOT)
    parser.add_argument("--task",choices=("prepare","c3","pucrn","compare"),help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.local_cache and not args.check_only:
        parser.error("Local archives are only allowed with --check-only")
    if args.pucrn_epochs<1 or (args.task and args.only=="both"):
        parser.error("Invalid epochs or task/selection")
    if args.local_cache:
        args.fluid_root = ROOT/"tmp/fluid6_sampling_val810"
        args.weld_root = ROOT/"data/weld5c_v1"
    return args


def worker(args):
    torch.set_num_threads(1)
    domain = args.only
    folder = args.out/domain
    paths = [args.out/"data"/domain/p for p in ("train.npz","val.npz")]
    root = args.weld_root if domain=="weld" else args.fluid_root
    if args.task=="prepare":
        from .network import load_backbone,load_refiner
        load_backbone(domain,args.runs)
        load_refiner(domain,args.runs)
        if not args.check_only:
            from fluid22_pair.data import Frames as TestRoster
            counts={"fluid":732,"weld":82}
            if len(TestRoster(domain,"test",root))!=counts[domain]:
                raise ValueError("Incomplete test roster")
        actual=prepare(domain,args.out/"data",args.fluid_root,args.weld_root,args.local_cache)
        guard(folder/"data.json",dict(sha=[digest(p) for p in actual],root=str(root.resolve())))
        return
    if [digest(p) for p in paths]!=json_read(folder/"data.json")["sha"]:
        raise ValueError(f"Stale data archive: {domain}")
    from .evaluate import infer,compare
    if args.task=="compare":
        compare(domain,folder,root,args.check_only)
        return
    target=folder/args.task
    target.mkdir(exist_ok=True,parents=True)
    if args.task=="c3":
        from .c3 import train
        train(domain,*paths,target,args.runs,smoke=args.check_only)
    else:
        from .pucrn import train
        train(domain,*paths,target,smoke=args.check_only,epochs=args.pucrn_epochs)
    torch.cuda.empty_cache()
    infer(domain,args.task,target,root,args.runs,args.check_only)


def queue(args,out):
    domains = ("weld","fluid") if args.only=="both" else (args.only,)
    code=fingerprint()
    status=dict(pid=os.getpid(),started=time.time(),tasks=[],smoke=args.check_only)
    report=args.out/("check.json" if args.check_only else "status.json")
    guard(out/"protocol.json",dict(code=code,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                                  epochs=args.pucrn_epochs,local_cache=args.local_cache,smoke=args.check_only,
                                  noise=[8,1,1],seed=241231))
    if shutil.disk_usage(out).free<3*2**30:
        raise RuntimeError("Insufficient free space for cache, models and predictions (need 3 GiB)")
    cmd=[sys.executable,"-B","-u","-m","fluid24_server.run","--out",str(out),
         "--runs",str(args.runs),"--fluid-root",str(args.fluid_root),"--weld-root",str(args.weld_root),
         "--pucrn-epochs",str(args.pucrn_epochs)]
    if args.check_only:
        cmd.append("--check-only")
    if args.local_cache:
        cmd.append("--local-cache")
    plan=[(d,"prepare") for d in domains]+[(d,k) for d in domains for k in ("c3","pucrn","compare")]
    for domain,task in plan:
        phase=dict(domain=domain,task=task,state="running",start=time.time())
        status["tasks"].append(phase)
        write(report,status)
        print(time.ctime(),"START",domain,task,flush=True)
        try:
            if fingerprint()!=code:
                raise RuntimeError("Source changed mid-queue")
            subprocess.run([*cmd,"--only",domain,"--task",task],cwd=ROOT,check=True)
            if task=="compare":
                phase["audit"]=json_read(out/domain/"audit.json")
        except BaseException as error:
            phase.update(state="failed",error=str(error),end=time.time())
            write(report,status)
            raise
        phase.update(state="complete",end=time.time())
        write(report,status)
    status["done"]=True
    write(report,status)
    print("CHECK OK fluid24_server" if args.check_only else "DONE fluid24_server",domains,flush=True)


def main():
    args=parse()
    sys.argv=sys.argv[:1]
    args.out,args.runs,args.fluid_root,args.weld_root=[
        p.resolve() for p in (args.out,args.runs,args.fluid_root,args.weld_root)]
    if not torch.cuda.is_available():
        raise RuntimeError("C3 and PU-CRN training need a CUDA-enabled PyTorch environment")
    if args.task:
        return worker(args)
    args.out.mkdir(parents=True,exist_ok=True)
    print("Output",args.out,"CUDA",torch.cuda.get_device_name(),torch.__version__,flush=True)
    if args.check_only:
        with tempfile.TemporaryDirectory(prefix="check_",dir=args.out) as temp:
            queue(args,Path(temp))
    else:
        queue(args,args.out)


if __name__=="__main__":
    main()
