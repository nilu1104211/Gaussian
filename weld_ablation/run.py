"""One new weld backbone. Frozen comparisons. No changes to previous runs."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory

import torch

from fluid19.common import OUTPUT, ROOT, atomic, digest, exclusive, save_json
from .inference import TABLES, evaluate_split, references
from .training import patches, train

OUT = OUTPUT.parent/"weld-ablation-v1"


def pack():
    target = OUT/"weld_ablation_results.tar.gz"
    files = [OUT/"B_CD"/name for name in ("config.json", "epochs.csv", "selection.json", "best.pth", "final.pth")]
    files.extend(OUT/split/name for split in ("val", "test") for name in (*TABLES, "config.json", "protocol.json"))

    def write(tmp):
        with tarfile.open(tmp, "w:gz", compresslevel=3) as archive:
            for f in files:
                archive.add(f, arcname=f.relative_to(ROOT).as_posix(), recursive=False)
        with tarfile.open(tmp, "r:gz") as archive:
            if archive.getnames() != [f.relative_to(ROOT).as_posix() for f in files]:
                raise ValueError("Unexpected result package contents")
            for f in files:
                if archive.extractfile(f.relative_to(ROOT).as_posix()).read() != f.read_bytes():
                    raise ValueError(f"Bad archive member: {f.name}")

    atomic(target, write)
    return dict(archive=str(target), sha256=digest(target))


def preflight(args):
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment needs the server CUDA environment")
    root = args.data.resolve()
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = torch.backends.cudnn.deterministic = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    print("CUDA:", torch.cuda.get_device_name(), "PyTorch:", torch.__version__, "Data:", root, flush=True)
    free = shutil.disk_usage(OUT).free
    needs_patch = not any((p/"prepared/train.h5").is_file() for p in (OUTPUT, OUT))
    print("Free MiB:", round(free / 2**20), "need new patch file:", needs_patch, flush=True)
    if free < ((24 if args.check_only else 80) + (128 if needs_patch else 0))*2**20:
        raise RuntimeError("Insufficient space for patches, atomic checkpoints and the result package")
    return root


def run(args):
    status = OUT/("check_status.json" if args.check_only else "status.json")
    def progress(stage, **kwargs):
        save_json(status, dict(stage=stage, **kwargs))
        print(stage, kwargs, flush=True)

    progress("checking")
    try:
        root = preflight(args)
        refs = references()
        patch = patches(root, OUT)
        # Probe the actual optimizer, serialization, validation, and all four inference paths.
        # No test data can enter the probe. Fresh seeding in train() isolates the formal run.
        with TemporaryDirectory(dir=OUT, prefix="check-") as tmp:
            probe = Path(tmp)
            model, rec = train(root, patch, probe/"B_CD", check=True)
            evaluate_split(root, probe/"val", "val", refs, model, rec, args.workers, check=True)
            del model, rec
        print("CHECK OK. No test frames used for this check.", flush=True)
        if args.check_only:
            progress("check_completed")
            return

        progress("training")
        model, rec = train(root, patch, OUT/"B_CD")
        progress("validation", best_epoch=rec["best_epoch"])
        evaluate_split(root, OUT/"val", "val", refs, model, rec, args.workers)
        progress("test", best_epoch=rec["best_epoch"])
        evaluate_split(root, OUT/"test", "test", refs, model, rec, args.workers)
        progress("packaging")
        info = pack()
        progress("completed", best_epoch=rec["best_epoch"], **info)
        print("DONE", info["archive"], flush=True)
    except BaseException as exc:
        progress("failed", error=repr(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/home/zk/weld5c_v1"))
    parser.add_argument("--workers", type=int, default=4, help="CPU scoring threads")
    parser.add_argument("--check-only", action="store_true", help="Run the temporary two-batch validation probe only")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one CPU scoring thread")
    sys.argv = sys.argv[:1]
    with exclusive(OUT):
        run(args)


if __name__ == "__main__":
    main()
