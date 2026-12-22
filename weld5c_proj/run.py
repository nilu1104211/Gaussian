"""Run the two new B trials and select on the same 81 validation frames."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from experiment import ARMS, HERE, OUT, ROOT
from weldset import verify


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--workers", type=int, default=4, help="CPU validation processes")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Check the dataset and both auxiliary files")
    mode.add_argument("--check-only", action="store_true", help="Two updates and one validation frame per arm")
    mode.add_argument("--train-only", action="store_true", help="Defer both selection rules to --select-only")
    mode.add_argument("--select-only", action="store_true", help="Re-score completed trials, no GPU needed")
    parser.add_argument("--small", action="store_true", help="Use batch 2 in --check-only mode")
    args = parser.parse_args(argv)
    if args.small and not args.check_only:
        parser.error("--small requires --check-only")
    if args.workers < 1:
        parser.error("--workers must be positive")
    default = Path.home() / "weld5c_v1"
    if not (default / "train/local_4x.h5").exists():
        default = ROOT / "data/weld5c_v1"
    args.data = (args.data or default).expanduser().resolve()
    return args


def preflight(args):
    from contours import FILE, verify_contours

    data = args.data
    verify(data)
    required = []
    if not args.select_only:
        required.append(FILE)
    if not (args.train_only or args.check_only):
        required.append(Path("val/weld18_refs.npz"))
    missing = [str(data / p) for p in required if not (data / p).is_file()]
    if missing:
        raise FileNotFoundError("Copy the missing weld5c_proj auxiliary files before starting: " +
                                ", ".join(missing))
    if not args.select_only:
        verify_contours(data)
    if not (args.train_only or args.check_only):
        from selection import verify_refs
        verify_refs(data)
    print("Data", data, "trials", ARMS, "output", OUT, flush=True)


def execute(args, run):
    if not args.select_only:
        for name in ARMS:
            if args.check_only or not (OUT / name / "last.pth").exists():
                run("smoke", name)
        if args.check_only:
            print("Both two-step checks passed. No formal checkpoint was written.")
            return
        for name in ARMS:
            run("train", name)
        if args.train_only:
            print("TRAINING DONE. Run --select-only to save both validation choices and epoch 100.")
            return
    from selection import select

    results = select(args.data, args.workers)
    for name in ARMS:
        item = results[name]
        print(name, "best_cd epoch", item["cd"]["epoch"], "best_joint epoch", item["joint"]["epoch"],
              "joint passes", item["passes"], "final epoch", item["final"]["epoch"], flush=True)
    print("DONE", OUT / "validation/summary.csv", flush=True)


def main(argv=None):
    args = parse_args(argv)
    preflight(args)
    if args.verify_only:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    print("Free GiB", round(shutil.disk_usage(OUT).free / 2**30, 2), flush=True)
    with (OUT / "queue.lock").open("a+b") as lock:
        opts = {}
        if sys.platform != "win32":
            import fcntl
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("Another weld5c_proj queue is still running.")
            opts["pass_fds"] = (lock.fileno(),)

        def run(action, name):
            print("===", action, name, "===", flush=True)
            cmd = [sys.executable, "-B", "-u", str(HERE / "train_arm.py"), action, name, str(args.data)]
            if args.small:
                cmd.append("--small")
            subprocess.run(cmd, cwd=ROOT, check=True, **opts)

        execute(args, run)


if __name__ == "__main__":
    main()
