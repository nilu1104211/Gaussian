"""Phys-Liquid only. No training on test data and no checkpoint changes after evaluation."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory

import torch

from fluid18_refine.datasets import load_split
from fluid19.common import ROOT, atomic, digest, exclusive, save_json
from fluid19.fluid_test import load_test
from refine23.head import load_head
from .references import PROCESSED, RUNS, verified
from .training import END, check_inputs, train
from .evaluate import evaluate, load_model

OUT = RUNS/"fluid-ablation-v1"
VAL_SHA = "667aa2037c9ea77a35c6e44c9dae5a3adb5e11c45408c6137d70708991117834"


def pack(result, paths):
    """Return light tables and new weights. Test error blocks stay available on the server."""
    target = result/"fluid_ablation_results.tar.gz"
    def write(tmp):
        with tarfile.open(tmp, "w:gz") as f:
            for path in paths:
                for item in (path, *(path.parent/n for n in ("config.json", "epochs.csv", "selection.json"))):
                    f.add(item, arcname=item.relative_to(ROOT).as_posix())
            for split in ("val", "test"):
                for name in ("config.json", "protocol.json", "summary.csv", "changes.csv",
                             "per_frame.csv", "per_sequence.csv"):
                    item = result/split/name
                    f.add(item, arcname=item.relative_to(ROOT).as_posix())
    atomic(target, write)
    return dict(archive=str(target), sha256=digest(target))


def run(args, out, progress):
    check = args.check_only
    if not torch.cuda.is_available():
        raise RuntimeError("Use the CUDA server environment, e.g. scdata-v3")
    torch.set_num_threads(2)
    print("CUDA", torch.cuda.get_device_name(), "PyTorch", torch.__version__, flush=True)
    free = shutil.disk_usage(out).free // 2**20
    print("Free MiB:", free, flush=True)
    if free < (32 if check else 120):
        raise RuntimeError("Insufficient space for fluid checkpoints, score blocks and result package")
    refs = {name: verified(name) for name in ("B", "Refine23")}
    if not args.matched_pu:
        refs["PU95"] = verified("PU95")
    patches = args.processed/"training_patches_256_1024_v1"
    cfg = torch.load(refs["B"], map_location="cpu", weights_only=True)["config"]
    manifest = check_inputs(patches, cfg)
    validation = load_split("fluid", "val", args.processed)
    if validation.fingerprint != VAL_SHA or len(validation) != 810:
        raise ValueError("Expected the 810 original Refine23 validation frames")
    train_groups, val_groups = [{r["sequence_id"] for r in manifest[s]["frames"]} for s in ("train", "val")]
    if set(validation.calibration) != val_groups:
        raise ValueError("Validation and patch sequence lists disagree")
    head = load_head(refs["Refine23"], "fluid")
    print("Data and frozen references verified", flush=True)
    progress("training")
    arms = ["B_noL3"] + (["PU50"] if args.matched_pu else [])
    paths = {name: train(name, out/"train"/name, patches, manifest, check) for name in arms}
    # Do not let evaluation settings change the historical training kernels.
    torch.cuda.empty_cache()
    end = 1 if check else END
    pu = "PU50" if args.matched_pu else "PU95"
    weights = {"PU-CRN": paths["PU50"] if args.matched_pu else refs["PU95"],
               "B_CD": paths["B_noL3"], "B": refs["B"], "Refine23": refs["Refine23"]}
    epochs = {"PU-CRN": end if args.matched_pu else 95, "B_CD": end, "B": 50, "Refine23": 1}
    models = {label: load_model(key, weights[label], epochs[label])
              for label, key in (("PU-CRN", pu), ("B_CD", "B_noL3"), ("B", "B"))}
    hashes = {name: digest(path) for name, path in weights.items()}
    result = out/"matched-four" if args.matched_pu else out
    progress("validation", epochs=epochs)
    rows = [validation[i] for i in range(2)] if check else validation
    evaluate("val", rows, result/"val", models, head, hashes, epochs, args.workers, check)
    if check:
        print("CHECK PASSED. Temporary weights and two validation rows only. No test access.", flush=True)
        return
    def test_rows():
        for row in load_test(args.processed):
            if row["group"] in train_groups or row["group"] in val_groups:
                raise ValueError("Test sequence overlaps train or validation")
            yield row
    progress("test", epochs=epochs)
    evaluate("test", test_rows(), result/"test", models, head, hashes, epochs, args.workers, False)
    progress("packaging")
    info = pack(result, paths.values())
    progress("completed", epochs=epochs, **info)
    print("DONE", info["archive"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--matched-pu", action="store_true", help="Replace the frozen PU95 with a new PU50")
    parser.add_argument("--check-only", action="store_true", help="Two full-size batches per new arm, two val frames")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    sys.argv = sys.argv[:1]
    with exclusive(OUT):
        result = OUT/"matched-four" if args.matched_pu else OUT
        result.mkdir(exist_ok=True)
        status = result/("check_status.json" if args.check_only else "status.json")
        def progress(stage, **kwargs):
            save_json(status, dict(stage=stage, matched_pu=args.matched_pu,
                                   processed=str(args.processed), **kwargs))
            print(stage, kwargs, flush=True)

        progress("checking")
        try:
            if args.check_only:
                with TemporaryDirectory(dir=OUT, prefix="check-") as folder:
                    run(args, Path(folder), progress)
                progress("check_completed")
            else:
                run(args, OUT, progress)
        except BaseException as exc:
            progress("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
