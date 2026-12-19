"""Run all workers sequentially. The child processes have isolated Python and CUDA contexts."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import shutil

from weldset import ROOT, BATCH, verify

HERE = Path(__file__).resolve().parent
NAME = "weld_split_811_v2"


def dataset(location=None):
    bases = (Path.home(), ROOT, ROOT / "data", Path.home() / "data")
    paths = [location.expanduser().resolve()] if location else [base / NAME for base in bases]
    if not location:
        for base in bases:
            if (base / "train/local_4x.h5").is_file() and (base / "split.json").is_file():
                paths.append(base)
    for candidate in paths:
        if (candidate / "train/local_4x.h5").is_file():
            verify(candidate)
            return candidate
    for candidate in paths:
        archive = candidate.with_suffix(".zip")
        if not archive.is_file():
            continue
        target = archive.with_suffix("")
        if target.exists():
            raise FileExistsError(f"Not replacing an existing incomplete folder: {target}")
        print("Extracting", archive, flush=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp, zipfile.ZipFile(archive) as z:
            stage = Path(tmp) / NAME
            stage.mkdir()
            # Extract only the fixed data and manifest files. Never execute package code.
            for line in (HERE / "checksums.txt").read_text().splitlines():
                _, rel = line.split()
                key = f"{NAME}/{rel}" if f"{NAME}/{rel}" in z.namelist() else rel
                dest = stage / rel
                dest.parent.mkdir(exist_ok=True)
                with z.open(key) as src, dest.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            verify(stage)
            stage.rename(target)
        return target
    raise FileNotFoundError(f"Put {NAME}/ or {NAME}.zip in $HOME, or specify --data PATH")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "compare/phys-liquid-runs/weld5-v2")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    out = args.output.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "queue.lock").open("a+b") as lock:
        if sys.platform != "win32":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = dataset(args.data)
        print("Data:", data, "Output:", out, "Free GiB:", round(shutil.disk_usage(out).free/2**30,2), flush=True)
        for action in ("smoke", "train", "test"):
            for name in BATCH:
                if action == "smoke" and (out / name / "last.pth").exists() and not args.check_only:
                    continue
                print(f"\n=== {action} {name} ===", flush=True)
                command = [sys.executable, "-B", "-u", str(HERE/"worker.py"), action, name, str(data), str(out)]
                # Keep the exclusive lock alive if the parent dies mid-epoch on Linux.
                options = dict(pass_fds=(lock.fileno(),)) if sys.platform != "win32" else {}
                subprocess.run(command, cwd=ROOT, check=True, **options)
            if args.check_only:
                return
        print("Scoring all five models on common test anchors", flush=True)
        from score import report
        report(data, out)
        print("DONE", out / "summary.csv", flush=True)


if __name__ == "__main__":
    main()
