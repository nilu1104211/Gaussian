"""B -> C -> D. Finish the requested stages of one group before starting the next."""
import argparse
import os
import shutil
import sys
from pathlib import Path

from project import ROOT, HERE
from fluid9_queue import log, read, run_stage, STAGES
from retrain_common import sha256
from sample_train_val import output_lock, require

GROUPS = ("B", "C", "D")
PLANS = {"all": STAGES, "train": STAGES[:1], "train-val": STAGES[:2],
         "validate": STAGES[1:2], "test": STAGES[2:]}


def destinations(folder, budget, smoke):
    epochs = [2] if smoke else list(range(10, budget + 1, 10))
    val = "validation-" + "-".join(map(str, epochs))
    test = "val_preview" if smoke else ("test" if budget == 100 else f"test-e{budget}")
    return epochs, dict(train=folder/"train", validate=folder/val, evaluate=folder/test)


def complete(stage, paths, group, smoke, epochs, processed):
    """Only skip intact artifacts for the same split, arm, budget and source version."""
    path = paths[stage]
    marker = path/"status.json"
    if not marker.is_file():
        return False
    state = read(marker)
    if state.get("state") != "completed" or state.get("diagnostic") != smoke:
        return False
    if stage == "train":
        cfg = read(path/"config.json")
        require(cfg["direction"] == group and cfg["diagnostic"] == smoke and cfg["initialization"] == "random"
                and cfg["initial_model_sha256"] == state["initial_model_sha256"]
                and cfg["patch_manifest_sha256"] == sha256(processed/"training_patches_256_1024_v1/manifest.json"),
                f"Incompatible training directory: {path}")
        for name, digest in cfg["sources"].items():
            require(sha256(ROOT/name) == digest, f"Training code changed: {name}")
        return (state["epoch"] >= epochs[-1] and (path/"last.pth").is_file()
                and all((path/f"epoch_{i:02d}.pth").is_file() for i in epochs))
    if stage == "validate":
        protocol = read(path/"protocol.json")
        require(state["direction"] == group and state["budget"] == epochs[-1]
                and state["frames"] == (1 if smoke else 810)
                and state["protocol_sha256"] == sha256(path/"protocol.json")
                and state["diagnostics_sha256"] == sha256(path/"diagnostics.json")
                and protocol["manifest_sha256"] == sha256(processed/"val_full_boundary_2048_8192_v1/sample_manifest.csv"),
                f"Validation metadata mismatch: {path}")
        for name, digest in protocol["metric_source"].items():
            require(sha256(ROOT/name) == digest, f"Validation code changed: {name}")
        for e in epochs:
            require(sha256(paths["train"]/f"epoch_{e:02d}.pth") == protocol["checkpoints"][f"{group}-scratch-e{e:02d}-half"],
                    f"Candidate epoch {e} changed after validation")
        return (path/"half_comparison.csv").is_file() and (smoke or (path/"selection.json").is_file())
    plan = state["selection"]
    name = plan["model"]
    metrics = path/"metrics"
    require(plan["direction"] == group and plan["budget"] == epochs[-1] and plan["epoch"] in epochs
            and state["split"] == ("val" if smoke else "test") and name.startswith(group+"-scratch-")
            and plan["validation_protocol_sha256"] == sha256(paths["validate"]/"protocol.json")
            and plan["checkpoint_sha256"] == sha256(path/"best.pth") and read(path/"selection.json") == plan
            and read(path/name/"provenance.json")["manifest_sha256"] ==
                sha256(processed/f"{state['split']}_full_boundary_2048_8192_v1/sample_manifest.csv"),
            f"Test record does not match validation: {path}")
    return (state["metrics"][name]["n_frames"] == (1 if smoke else 732)
            and (metrics/"summary.csv").is_file() and (metrics/"status.json").is_file()
            and read(metrics/"status.json").get("all_prediction_and_input_hashes_verified") is True)


def process(args, base):
    workers = dict(train=0, validate=int(os.getenv("VAL_WORKERS", "2")),
                   evaluate=int(os.getenv("METRIC_WORKERS", "4")))
    if min(workers["validate"], workers["evaluate"]) < 1:
        raise ValueError("Worker counts must be positive")
    groups = GROUPS if args.group == "all" else [args.group]
    for group in groups:
        folder = base / group
        folder.mkdir(exist_ok=True)
        epochs, paths = destinations(folder, args.epochs, args.smoke)
        for stage in STAGES:
            if stage not in PLANS[args.stage]:
                if STAGES.index(stage) > STAGES.index(PLANS[args.stage][-1]):
                    break
                require(complete(stage, paths, group, args.smoke, epochs, args.processed),
                        f"Run {group} {stage} through epoch {epochs[-1]} first")
                continue
            if complete(stage, paths, group, args.smoke, epochs, args.processed):
                log(f"{group} {stage} already complete for budget {epochs[-1]}")
                continue
            if stage == "train" and (paths["train"]/"config.json").is_file():
                old = read(paths["train"]/"config.json")
                require(old["deterministic"] == (os.getenv("FLUID10_DETERMINISTIC", "0") == "1"),
                        "Resume with the same FLUID10_DETERMINISTIC setting as the original training")
            cmd = [sys.executable, "-B", "-u", str(HERE/f"fluid10_{stage}.py"), "--direction", group,
                   "--epochs", str(args.epochs), "--processed", str(args.processed), "--output", str(args.output)]
            if workers[stage]:
                cmd.extend(["--workers", str(workers[stage])])
            if args.smoke:
                cmd.append("--smoke")
            logfile = folder / ("test.log" if stage == "evaluate" else stage+".log")
            log(f"Starting {group} {stage}, budget={epochs[-1]}, log={logfile}, free={shutil.disk_usage(base).free / 2**30:.2f} GiB")
            run_stage(cmd, logfile)
            require(complete(stage, paths, group, args.smoke, epochs, args.processed),
                    f"Missing completion records for {group} {stage} in {paths[stage]}")
            log(f"Completed {group} {stage}")
        if "evaluate" in PLANS[args.stage]:
            summary = paths["evaluate"]/"metrics/summary.csv"
            log(f"{group} results: {summary}")
            print(summary.read_text(encoding="utf-8-sig"), flush=True)
    log(f"Completed {' '.join(groups)} | stages={args.stage} | budget={epochs[-1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--group", choices=("all", *GROUPS), default="all")
    parser.add_argument("--stage", choices=tuple(PLANS), default="all")
    parser.add_argument("--epochs", type=int, default=100, choices=range(10, 101, 10))
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.processed, args.output = args.processed.resolve(), args.output.resolve()
    base = args.output / "smoke" if args.smoke else args.output
    base.mkdir(parents=True, exist_ok=True)
    files = [args.processed/"training_patches_256_1024_v1"/x for x in ("manifest.json", "train.h5", "val.h5")]
    splits = ["train", "val"]
    if not args.smoke and "evaluate" in PLANS[args.stage]:
        splits.append("test")
    files += [args.processed/f"{s}_full_boundary_2048_8192_v1/sample_manifest.csv" for s in splits]
    files += [HERE/f"fluid10_{n}.py" for n in (*STAGES, "direction", "geometry", "objective")]
    for p in files:
        if not p.is_file():
            raise FileNotFoundError(p)
    with output_lock(base/"queue.lock"):
        log(f"Fluid10 scratch | output={base} | {args.group} | {args.stage} | smoke={args.smoke}")
        process(args, base)


if __name__ == "__main__":
    main()
