"""One GPU, isolated processes. Only summarize a pair of successful jobs."""
from __future__ import annotations

import argparse
from itertools import combinations
import os
import shutil
import subprocess
import sys

from fluid19.common import ROOT, save_json
from .worker import MODELS, ROOTS, OUT, Frames, space


def check_split(domain):
    datasets = [Frames(domain, split, ROOTS[domain]) for split in ("train","val","test")]
    sizes = [len(ds) for ds in datasets]
    if sizes != {"weld": [650, 81, 82], "fluid": [6247, 810, 732]}[domain]:
        raise ValueError(f"Incomplete {domain} roster: {sizes}")
    for a, b in combinations(datasets, 2):
        if (set(a.ids) & set(b.ids) or
                (domain == "fluid" and set(a.groups) & set(b.groups))):
            raise ValueError(f"Overlapping {domain} frames or sequences")
    if domain == "fluid" and len(set(datasets[2].groups)) != 10:
        raise ValueError("Expected the original ten test sequences")
    print(domain, ROOTS[domain], "train/val/test frames", sizes, flush=True)


def child(module, *args):
    cmd = [sys.executable, "-B", "-u", "-m", "fluid23_pair."+module, *args]
    locked = os.environ.get("FLUID23_LOCK") == "8"
    opts = {"pass_fds": (8, 9)} if locked else {}
    print("RUN", module, *args, flush=True)
    return subprocess.run(cmd, cwd=ROOT, **opts).returncode


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=ROOTS)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    domains = [args.only] if args.only else list(ROOTS)
    OUT.mkdir(parents=True, exist_ok=True)
    status = OUT/("check.json" if args.check_only else "status.json")
    jobs = {}
    def update(job, state):
        jobs[job] = state
        save_json(status, dict(jobs=jobs, free_GiB=round(shutil.disk_usage(OUT).free/2**30, 3)))
        print(state, job, flush=True)

    def run_one(job, module, *args2):
        try:
            space(OUT, 250)
        except OSError:
            update(job, "low disk")
            raise
        update(job, "running")
        code = child(module, *args2)
        update(job, "failed" if code else ("checked" if args.check_only else "completed"))
        return code == 0

    print("Output", OUT, "Python", sys.executable, flush=True)
    for domain in domains:
        update(domain+"/data", "checking")
        try:
            check_split(domain)
        except Exception:
            update(domain+"/data", "failed")
            raise
        update(domain+"/data", "verified")
    for domain in domains:
        extra = ["--check-only"] if args.check_only else []
        succeeded = [run_one(domain+"/"+m, "worker", domain, m, *extra) for m in MODELS]
        if not args.check_only:
            if all(succeeded):
                run_one(domain+"/report", "report", domain)
            else:
                update(domain+"/report", "blocked")
    if "failed" in jobs.values():
        raise SystemExit("INCOMPLETE. See "+str(status))
    print("CHECK COMPLETE" if args.check_only else "DONE fluid23_pair")


if __name__ == "__main__":
    main()
