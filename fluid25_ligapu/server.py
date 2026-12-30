"""Run 4x LiGAPU on each selected domain in a separate process."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

from fluid19.common import ROOT, save_json, exclusive
from fluid23_pair.run import check_split
from fluid23_pair.worker import ROOTS, space
from . import BATCH_SIZES, DEFAULT_BATCH

DEFAULT_OUT = ROOT / "compare/phys-liquid-runs/fluid25-ligapu-4x-v1"


def launch(out, options, pass_fds):
    status = out / ("check.json" if options.check_only else "status.json")
    jobs = {}
    def update(job, state):
        jobs[job] = state
        save_json(status, dict(jobs=jobs, batch=options.batch, free_GiB=round(shutil.disk_usage(out).free/2**30, 3)))
        print(state, job, flush=True)

    def run(job, module, domain, *extra):
        space(out, 160)
        update(job, "running")
        cmd = [sys.executable, "-B", "-u", "-m", "fluid25_ligapu."+module, domain, "--out", str(out), *extra]
        result = subprocess.run(cmd, cwd=ROOT, pass_fds=pass_fds)
        update(job, "failed" if result.returncode else ("checked" if options.check_only else "completed"))
        return result.returncode == 0

    print("LiGAPU 4x", out, sys.executable, "batch", options.batch, flush=True)
    domains = [options.only] if options.only else ["weld", "fluid"]
    for domain in domains:
        update(domain+"/data", "checking")
        try:
            check_split(domain)
        except Exception:
            traceback.print_exc()
            update(domain+"/data", "failed")
        else:
            update(domain+"/data", "verified")
    for domain in domains:
        if jobs[domain+"/data"] != "verified":
            continue
        extra = ["--check-only"] if options.check_only else []
        ok = run(domain+"/LiGAPU", "worker", domain, "--batch", str(options.batch), *extra)
        if ok and not options.check_only:
            run(domain+"/report", "report", domain)
    if "failed" in jobs.values():
        raise SystemExit(f"INCOMPLETE. Check {status}")
    print("CHECK COMPLETE" if options.check_only else "DONE LiGAPU 4x", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=ROOTS)
    parser.add_argument("--batch", type=int, choices=BATCH_SIZES, default=DEFAULT_BATCH,
                        help=f"Training patches per step (default {DEFAULT_BATCH})")
    parser.add_argument("--check-only", action="store_true")
    options = parser.parse_args()
    out = Path(os.environ.get("OUT_DIR", DEFAULT_OUT)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    fds = ()
    if os.environ.get("LIGAPU_QUEUE_LOCK") == "8":
        if not os.path.samefile(8, out/".queue.lock"):
            raise RuntimeError("Wrong output directory lock")
        fds = (8,)
    with exclusive(out):
        launch(out, options, fds)


if __name__ == "__main__":
    main()
