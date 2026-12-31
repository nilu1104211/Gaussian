"""Dispatch the two-domain 4x comparison with isolated model imports."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

from fluid24_server import common as io
from fluid24_server.data import prepare
from fluid24_server.evaluate import table
from .protocol import MODELS, DOMAINS, settings


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--only", choices=(*DOMAINS, "both"), default="both")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    modes = parser.add_mutually_exclusive_group()
    for mode in ("plan", "check-only", "train-only", "eval-only", "display-only"):
        modes.add_argument("--"+mode, action="store_true")
    parser.add_argument("--local-cache", action="store_true", help="Only with --check-only")
    args = parser.parse_args(argv)
    if args.display_only:
        if args.only == "fluid":
            parser.error("The post-hoc display set applies only to weld")
        args.only = "weld"
    if args.local_cache and not args.check_only:
        parser.error("--local-cache may only be used with --check-only")
    if len(set(args.models)) != len(args.models):
        parser.error("Duplicate model")
    return args


def runtime(name):
    env = dict(os.environ)
    py = sys.executable
    if name == "LiGAPU" and "LIGAPU_ORIG_PYTHONPATH" in env:
        # Avoid shadowing the scdata-v3 PyG/PointOps from the original LiGAPU job.
        env["PYTHONPATH"] = env["LIGAPU_ORIG_PYTHONPATH"]
    if name == "SPU-IMR":
        root = Path(env.get("SPU_RUNTIME", io.ROOT/"compare/.physliquid-runtime/new_two_networks"))
        py = env.get("SPU_PYTHON", str(root/"venv/bin/python"))
        pattern = "_emd*.pyd" if os.name == "nt" else "_emd*.so"
        if not Path(py).is_file() or not any((root/"_emd_ext").glob(pattern)):
            raise FileNotFoundError(f"SPU-IMR requires {py} and {root}/_emd_ext/{pattern}")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
    return py, env


def dispatch(action, domain, name, out, data, local):
    py, env = runtime(name)
    cmd = [py, "-B", "-u", "-m", __package__ + ".worker", action, domain, name,
           "--out", str(out), "--data", str(data)]
    if local:
        cmd.append("--local-cache")
    options = {}
    if os.name == "posix" and env.get("FLUID26_LOCK") == "8":
        if not os.path.samefile(8, out/".queue.lock"):
            raise RuntimeError("Wrong output lock")
        options["pass_fds"] = (8,)
    subprocess.run(cmd, cwd=io.ROOT, env=env, check=True, **options)


def main():
    args = cli()
    domains = list(DOMAINS) if args.only == "both" else [args.only]
    tasks = [(d, m) for d in domains for m in args.models]
    if args.plan:
        for d, m in tasks:
            cfg = settings(d, m)
            print(d, m, "2048->8192", "batch", cfg["batch"], "epochs", cfg["epochs"],
                  "draws", cfg["draws"], "counts", [cfg["draws"]//10*k for k in cfg["mix"]])
        print(len(tasks), "training jobs")
        return
    out = Path(os.environ.get("OUT_DIR", io.RUNS/"fluid26-noise9-v1")).resolve()
    out.mkdir(parents=True, exist_ok=True)
    phases = ["check"] if args.check_only else ["test"] if args.eval_only else ["check", "train"]
    if args.display_only:
        phases = ["display"]
    elif not (args.check_only or args.train_only or args.eval_only):
        phases.append("test")
    state = dict(tasks=tasks, phases=phases, local_cache=args.local_cache, done=[], failed=[], active=None)
    summary = []

    def status(active):
        state.update(active=active, updated=datetime.now().astimezone().isoformat())
        io.write(out/"queue_status.json", state)
        print(state["updated"], active, flush=True)

    def failed(task, exc):
        traceback.print_exc()
        state["failed"].append(dict(task=task, error=str(exc)))
        print("FAILED", task, flush=True)

    with TemporaryDirectory(dir=out, prefix="data-") as tmp:
        ready = []
        for d in domains:
            if not (args.eval_only or args.display_only):
                status("prepare " + d)
                try:
                    prepare(d, Path(tmp), local_cache=args.local_cache)
                except Exception as exc:
                    failed("prepare "+d, exc)
                    continue
            ready.extend((d, name) for name in args.models)
        for phase in phases:
            passed = []
            for d, name in ready:
                task = f"{phase} {d} {name}"
                status(task)
                try:
                    dispatch(phase, d, name, out, tmp, args.local_cache)
                    if phase in ("test", "display"):
                        folder = out/"runs"/d/name
                        if phase == "display":
                            folder = folder/"display82"
                        result = io.json_read(folder/"test.json")
                        summary.extend(result["summary"])
                    state["done"].append(task)
                    passed.append((d, name))
                except Exception as exc:
                    failed(task, exc)
            ready = passed
    if summary and len(ready) == len(tasks):
        filename = "summary.csv" if len(tasks) == 2*len(MODELS) else "selected_summary.csv"
        if args.display_only:
            filename = "display82_summary.csv" if len(tasks) == len(MODELS) else "display82_selected.csv"
        table(out/filename, summary)
        state["summary"] = filename
    status("INCOMPLETE" if state["failed"] else "DONE")
    if state["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
