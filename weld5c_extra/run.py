"""Sequential, resumable queue for the missing weld comparisons."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys

from extra_plan import HERE, ROOT, OUT, add_models, selected, config, data_root
from weldset import verify


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    add_models(p)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Verify scheme C files without CUDA")
    mode.add_argument("--check-only", action="store_true", help="Two updates, restore, one validation frame")
    mode.add_argument("--train-only", action="store_true", help="Train and lock validation winners, defer test")
    mode.add_argument("--eval-only", action="store_true", help="Export and score locked winners only")
    p.add_argument("--small", action="store_true", help="Use diagnostic batch 2 with --check-only")
    args = p.parse_args(argv)
    if args.small and not args.check_only:
        p.error("--small is only available with --check-only")
    args.data = data_root(args.data)
    return args


def execute(args, run, output):
    names = selected(args)
    failed = {}
    actions = ["smoke", "train", "test"]
    if args.eval_only:
        actions = ["test"]
    elif args.train_only:
        actions = ["smoke", "train"]
    elif args.check_only:
        actions = ["smoke"]
    for action in actions:
        for name in names:
            if name in failed:
                continue
            if action == "smoke" and not args.check_only and (output / name / "last.pth").is_file():
                continue
            print(f"\n=== {action} {name} ===", flush=True)
            try:
                run(action, name)
            except subprocess.CalledProcessError as error:
                failed[name] = f"{action} (exit {error.returncode})"
                print(f"FAILED {name} {failed[name]}. Continuing other models.", flush=True)
    return failed


def main():
    args = parse_args()
    names = selected(args)
    verify(args.data)
    for name in names:
        print(config(name, args.small), flush=True)
    if args.verify_only:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "queue.lock").open("a+b") as lock:
        options = {}
        if sys.platform != "win32":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            options["pass_fds"] = (lock.fileno(),)
        print("Data", args.data, "output", OUT, "free GiB", round(shutil.disk_usage(OUT).free / 2**30, 2),
              flush=True)

        def run(action, name):
            command = [sys.executable, "-B", "-u", str(HERE / "extra_worker.py"), action, name, str(args.data)]
            if args.small:
                command.append("--small")
            subprocess.run(command, cwd=ROOT, check=True, **options)

        failed = execute(args, run, OUT)
        if failed:
            raise SystemExit(f"INCOMPLETE {failed}. Fix failing models and re-run the same command.")
        if args.check_only:
            print("CHECKS PASSED", names, "no formal checkpoints written.")
        elif args.train_only:
            print("TRAINING DONE", names, "use --eval-only to export and score.")
        else:
            from compare_extra import report

            for split in ("test", "test_v2"):
                report(args.data, names, split)
            print("DONE", names, flush=True)


if __name__ == "__main__":
    main()
