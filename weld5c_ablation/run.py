"""Sequential scheme-C ablation with automatic epoch resume."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

from plan import GROUPS, HERE, PANELS, PINNED, ROOT, SPLITS, config, output, verify_archive
from weldset import verify


def pack_results(out, training):
    """Include the tables and provenance, without point clouds, weights or training data."""
    files = [out / "experiment.json"]
    for name in training:
        files.extend(out / "training" / name / f for f in ("config.json", "epochs.csv", "status.json"))
    for panel in PANELS:
        for subdir in SPLITS.values():
            folder = out / panel / subdir
            files.extend(
                folder / f for f in ("summary.csv", "effects.csv", "per_frame.csv", "test_masks.npz")
            )
            files.extend(folder / name / "test.json" for name in GROUPS)
    tmp = out / "results.tmp"
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(out).as_posix())
    tmp.replace(out / "results.zip")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, help="Existing weld5c_v1 folder, no unpacking")
    p.add_argument("--fresh", action="store_true", help="Train all four with anchored validation")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--small", action="store_true", help="Use batch 2 for --check-only")
    args = p.parse_args()
    if args.small and not args.check_only:
        p.error("--small requires --check-only")
    candidates = (
        [args.data]
        if args.data
        else [Path.home() / "weld5c_v1", ROOT / "data/weld5c_v1", ROOT / "weld5c_v1"]
    )
    data = next(
        (
            d.expanduser().resolve()
            for d in candidates
            if (d.expanduser() / "train/local_4x.h5").is_file()
        ),
        None,
    )
    if data is None:
        raise FileNotFoundError("Specify the existing scheme C data directory with --data PATH")
    verify(data)
    if not args.fresh:
        verify_archive()
    out = output(args.fresh)
    training = [n for n in GROUPS if args.fresh or n not in PINNED]
    print("Data:", data, "Output:", out, "Train:", training, flush=True)
    print("Source:", config(training[0], args.fresh)["source"], flush=True)
    if args.verify_only:
        return
    from report import report
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA environment from the scheme C run")
    out.mkdir(parents=True, exist_ok=True)
    print("Free GiB:", round(shutil.disk_usage(out).free / 2**30, 2), flush=True)
    with (out / "queue.lock").open("a+b") as lock:
        options = {}
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            options["pass_fds"] = (lock.fileno(),)
        if not args.check_only:
            from worker import record

            protocol = dict(
                data=str(data),
                fresh=args.fresh,
                training=training,
                archive={} if args.fresh else PINNED,
                test_merge="anchored",
                half=False,
                final="fixed epoch 100",
                best="minimum mean validation CD every 5 epochs",
                validation={n: config(n, args.fresh)["val_merge"] for n in GROUPS},
                source=config(training[0], args.fresh)["source"],
            )
            record(protocol, out / "experiment.json")
        for action in ("smoke", "train", "test"):
            for name in GROUPS if action == "test" else training:
                if (
                    action == "smoke"
                    and not args.check_only
                    and (out / "training" / name / "last.pth").exists()
                ):
                    continue
                print(f"\n=== {action} {name} ===", flush=True)
                cmd = [sys.executable, "-B", "-u", str(HERE / "trial.py"), action, name, str(data)]
                if args.fresh:
                    cmd.append("--fresh")
                if args.small:
                    cmd.append("--small")
                subprocess.run(cmd, cwd=ROOT, check=True, **options)
            if args.check_only:
                print("All two-step validation checks passed", flush=True)
                return
        for panel in PANELS:
            for split in SPLITS:
                report(data, out, args.fresh, panel, split)
        pack_results(out, training)
        print("DONE", out / "results.zip", flush=True)


if __name__ == "__main__":
    main()
