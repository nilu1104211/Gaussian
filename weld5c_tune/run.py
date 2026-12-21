"""Scheme-C B-only training, guarded validation selection and paired frozen testing."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from settings import ARMS, HERE, OUT, PRIMARY, REFERENCES, ROOT, plan, reference, read, config
from weldset import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument(
        "--compare", action="store_true", help="Also run half L3 alone and quarter L3 plus coverage"
    )
    parser.add_argument("--workers", type=int, default=4, help="CPU scoring workers")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    if args.small and not args.check_only:
        parser.error("--small requires --check-only")
    if args.workers < 1:
        parser.error("--workers must be positive")
    dirs = [args.data] if args.data else [Path.home() / "weld5c_v1", ROOT / "data/weld5c_v1"]
    data = next(
        (p.expanduser().resolve() for p in dirs if (p.expanduser() / "train/local_4x.h5").is_file()),
        None,
    )
    if not data:
        raise FileNotFoundError("Specify --data /home/zk/weld5c_v1")
    verify(data)
    for name in REFERENCES:
        reference(name)
    arms = list(ARMS) if args.compare else [PRIMARY]
    print(
        "Data",
        data,
        "verified B60 and PU25. Training",
        arms,
        "source",
        config(PRIMARY)["source"],
        flush=True,
    )
    if args.verify_only:
        return
    from assess import select, compare

    OUT.mkdir(parents=True, exist_ok=True)
    print("Output", OUT, "Free GiB", round(shutil.disk_usage(OUT).free / 2**30, 2), flush=True)
    with (OUT / "queue.lock").open("a+b") as lock:
        opts = {}
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            opts["pass_fds"] = (lock.fileno(),)

        def run(action, name):
            print("===", action, name, "===", flush=True)
            entry = (
                [str(HERE / "picks.py")]
                if action == "evaluate" and name in ARMS
                else [str(HERE / "fit.py"), action]
            )
            cmd = [sys.executable, "-B", "-u", *entry, name, str(data)]
            if args.small:
                cmd.append("--small")
            subprocess.run(cmd, cwd=ROOT, check=True, **opts)

        for arm in arms:
            if args.check_only or not (OUT / arm / "last.pth").exists():
                run("smoke", arm)
        if args.check_only:
            print("All two-step checks passed")
            return
        for name in REFERENCES:
            run("reference", name)
        for arm in arms:
            run("train", arm)
            select(data, arm, args.workers)
        # No test predictions are generated until all candidate epochs are fixed.
        for name in [*REFERENCES, *arms]:
            run("evaluate", name)
        for split in plan.SPLITS:
            compare(data, arms, split, args.workers)
        for arm in arms:
            pick = read(OUT / arm / "selection.json")
            print(
                arm,
                "CD epoch",
                pick["cd"]["epoch"],
                "joint epoch",
                pick["joint"]["epoch"],
                "joint recommendation",
                pick["recommendation"],
            )
        print("DONE", OUT / ("comparison_grid" if args.compare else "comparison") / "summary.csv")


if __name__ == "__main__":
    main()
