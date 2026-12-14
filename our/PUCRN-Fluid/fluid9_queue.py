"""Run G1 training, validation and test to completion, then do the same for G2."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from project import HERE, ROOT, COMPARE
from sample_train_val import output_lock

RUNS = COMPARE / "phys-liquid-runs"
STAGES = ("train", "validate", "evaluate")


def log(message):
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def complete(path, stage, direction, smoke):
    marker = path / "status.json"
    if not marker.is_file():
        return False
    state = read(marker)
    if state.get("state") != "completed" or state.get("diagnostic") != smoke:
        return False
    if stage == "train":
        n = 2 if smoke else 100
        return (state.get("epoch") == n and read(path/"config.json").get("direction") == direction
                and (path/"last.pth").is_file() and all((path/f"epoch_{i:02d}.pth").is_file()
                    for i in ([2] if smoke else range(10, 101, 10))))
    if stage == "validate":
        return (state.get("frames") == (1 if smoke else 810) and (path/"diagnostics.json").is_file()
                and (path/"half_comparison.csv").is_file() and (smoke or (path/"selection.json").is_file()))
    name = state.get("selection", {}).get("model", "")
    metrics = path/"metrics"
    return (name.startswith(direction+"-scratch-") and state.get("split") == ("val" if smoke else "test")
            and state["metrics"][name]["n_frames"] == (1 if smoke else 732)
            and (metrics/"summary.csv").is_file() and (metrics/"status.json").is_file()
            and read(metrics/"status.json").get("all_prediction_and_input_hashes_verified") is True)


def run_stage(cmd, logfile):
    with logfile.open("ab") as f, subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE,
                                                    stderr=subprocess.STDOUT) as proc:
        for line in proc.stdout:
            f.write(line)
            f.flush()
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def process(args, base):
    val_name = "validation-2" if args.smoke else "validation-"+"-".join(map(str, range(10, 101, 10)))
    val_workers = int(os.getenv("VAL_WORKERS", "2"))
    test_workers = int(os.getenv("METRIC_WORKERS", "4"))
    if min(val_workers, test_workers) < 1:
        raise ValueError("Worker counts must be positive")
    for direction in ("G1", "G2"):
        folder = base / direction
        folder.mkdir(exist_ok=True)
        test = folder / ("val_preview" if args.smoke else "test")
        for stage, dest, workers in zip(STAGES, (folder/"train", folder/val_name, test),
                                        (None, val_workers, test_workers)):
            if complete(dest, stage, direction, args.smoke):
                log(f"{direction} {stage} already complete")
                continue
            cmd = [sys.executable, "-B", "-u", str(HERE/f"fluid9_{stage}.py"),
                   "--direction", direction, "--processed", str(args.processed), "--output", str(args.output)]
            if workers:
                cmd.extend(["--workers", str(workers)])
            if args.smoke:
                cmd.append("--smoke")
            logfile = folder / ("test.log" if stage == "evaluate" else stage+".log")
            log(f"Starting {direction} {stage}, log={logfile}, free={shutil.disk_usage(base).free / 2**30:.2f} GiB")
            run_stage(cmd, logfile)
            if not complete(dest, stage, direction, args.smoke):
                raise RuntimeError(f"Missing completion records for {direction} {stage} in {dest}")
            log(f"Completed {direction} {stage}")
        summary = test/"metrics/summary.csv"
        log(f"{direction} results: {summary}")
        print(summary.read_text(encoding="utf-8-sig"), flush=True)
    log("Both direction runs completed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.processed, args.output = args.processed.resolve(), args.output.resolve()
    base = args.output / "smoke" if args.smoke else args.output
    base.mkdir(parents=True, exist_ok=True)
    files = [args.processed/"training_patches_256_1024_v1"/x for x in ("manifest.json","train.h5","val.h5")]
    splits = ("train","val") if args.smoke else ("train","val","test")
    files += [args.processed/f"{s}_full_boundary_2048_8192_v1/sample_manifest.csv" for s in splits]
    files += [HERE/f"fluid9_{n}.py" for n in (*STAGES,"direction")]
    for p in files:
        if not p.is_file():
            raise FileNotFoundError(p)
    with output_lock(base/"queue.lock"):
        log(f"G1 then G2 | scratch | output={base} | smoke={args.smoke}")
        process(args, base)


if __name__ == "__main__":
    main()
