"""Serial queue; a failed job cannot contribute a stale result to the summary."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from itertools import combinations

from fluid19.common import ROOT, save_json
from .worker import MODELS, OUT, ROOTS, Frames, space


def check_split(domain):
    splits = [Frames(domain, s, ROOTS[domain]) for s in ("train", "val", "test")]
    for a, b in combinations(splits, 2):
        if set(a.ids) & set(b.ids) or (domain == "fluid" and set(a.groups) & set(b.groups)):
            raise ValueError(f"Overlapping {domain} splits {a.split}/{b.split}")
    print(domain, ROOTS[domain], "frames", [len(d) for d in splits], flush=True)


def child(module, *args):
    cmd = [sys.executable, "-B", "-u", "-m", "fluid22_pair."+module, *args]
    opts = {"pass_fds": (8,)} if os.environ.get("FLUID22_LOCK") == "8" else {}
    print("RUN", module, *args, flush=True)
    return subprocess.run(cmd, cwd=ROOT, **opts).returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--only", choices=ROOTS, help="Run both networks for one domain")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    domains = [args.only] if args.only else list(ROOTS)
    status = OUT/("check.json" if args.check_only else "status.json")
    jobs = {}
    def update(key, state):
        jobs[key] = state
        save_json(status, dict(jobs=jobs, free_GiB=round(shutil.disk_usage(OUT).free/2**30, 3)))
        print(state, key, flush=True)
    print("Output:", OUT, "Python:", sys.executable)
    for domain in domains:
        update(domain+"/data", "checking")
        try:
            check_split(domain)
        except Exception:
            update(domain+"/data", "failed")
            raise
        update(domain+"/data", "verified")
    for domain in domains:
        ok = True
        for model in MODELS:
            task = domain+"/"+model
            try:
                space(OUT, 600)
            except OSError:
                update(task, "low disk")
                raise
            update(task, "running")
            args2 = ["--check-only"] if args.check_only else []
            code = child("worker", domain, model, *args2)
            if code:
                update(task, "failed")
                ok = False
            else:
                update(task, "checked" if args.check_only else "completed")
        if not args.check_only and ok:
            update(domain+"/report", "running")
            update(domain+"/report", "failed" if child("report", domain) else "completed")
    if "failed" in jobs.values():
        raise SystemExit("INCOMPLETE. See "+str(status))
    print("CHECK COMPLETE" if args.check_only else "DONE fluid22_pair")


if __name__ == "__main__":
    main()
