"""Run PUFM on Phys-Liquid 4X from the Gaussian project root."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COMMON = ROOT / "compare/phys_liquid"
PROCESSED = ROOT.parent / "fluid_resampling/processed"
RUNS = ROOT / "compare/phys-liquid-runs/fluid12-pufm"
B_NAME = "B-scratch-e50-half"
B_DIR = ROOT / "compare/phys-liquid-runs/fluid10-bcd/B/test" / B_NAME
RUNTIMES = [ROOT / "compare" / name / "python" for name in
            (".physliquid-runtime/added_networks", ".pugaussian-runtime", ".physliquid-runtime")]
sys.path[:0] = [str(HERE), str(COMMON)] + [str(p) for p in RUNTIMES if p.is_dir()]
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["PATH"] = str(RUNTIMES[0] / "bin") + os.pathsep + os.environ["PATH"]
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
from fluid_test_common import dump, sample_seed, sha
from sample_train_val import output_lock


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "train", "test", "metrics", "all"])
    parser.add_argument("--model", choices=["pufm_w_attn", "pufm"], default="pufm_w_attn")
    parser.add_argument("--processed", type=Path, default=PROCESSED)
    parser.add_argument("--patches", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-recompute", action="store_true",
                        help="Keep all training activations on a high-memory GPU")
    parser.add_argument("--metric-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--with-b", action="store_true", help="Recompute shared masks with B e50 Half")
    args = parser.parse_args()
    if (not 1 <= args.batch_size <= 512 or args.workers < 0
            or min(args.epochs, args.val_every, args.metric_workers) < 1):
        parser.error("Invalid batch size, epochs, validation interval or workers")
    args.patches = args.patches or args.processed / "training_patches_256_1024_v1"
    args.run = (args.run or RUNS / args.model).resolve()
    args.name = "PUFM" if args.model == "pufm" else "PUFM_w_attn"
    args.split = "val" if args.action == "smoke" else "test"
    args.data = args.processed / f"{args.split}_full_boundary_2048_8192_v1"
    return args


def infer(args):
    import torch
    import fluid_native as native
    from fluid_train import B_MANIFEST, read_json, restore

    smoke = args.action == "smoke"
    folder = args.run / args.split
    checkpoint = args.run / "train/best.pth"
    train_status = read_json(args.run / "train/status.json")
    checksum = sha(checkpoint)
    state = restore(checkpoint)
    cfg = state["config"]
    if (train_status["state"] != "completed" or train_status["best_epoch"] != state["epoch"]
            or cfg["diagnostic"] != smoke or cfg["model"] != args.model
            or (not smoke and cfg["patch_manifest_sha256"] != B_MANIFEST)):
        raise ValueError("Expected a completed matching validation-selected run")
    manifest = args.data / "sample_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    if (len(rows) != (810 if smoke else 732) or len({r["sequence_id"] for r in rows}) != 10
            or len({(r["sequence_id"], int(r["frame_id"])) for r in rows}) != len(rows)
            or any(r["status"] != "success" or r["split"] != args.split for r in rows)):
        raise ValueError(f"Incomplete {args.split} manifest")
    if smoke:
        rows = rows[:1]
    provenance = dict(model=args.name, split=args.split, epoch=state["epoch"], diagnostic=smoke,
                      checkpoint=str(checkpoint), checkpoint_sha256=checksum, selection=cfg["selection"],
                      manifest_sha256=sha(manifest), patch_manifest_sha256=cfg["patch_manifest_sha256"],
                      steps=5, patch_rate=3, up_rate=4, inference="official eval_pufm 4X",
                      adapter_sha256=sha(native.__file__), runner_sha256=sha(__file__))
    meta = folder / "provenance.json"
    if meta.exists() and read_json(meta) != provenance:
        raise ValueError("Predictions in this folder have different provenance. Use a fresh --run.")
    dump(meta, provenance)
    native.cuda_modules(False)
    from models.utils import set_seed
    model = native.model_for(args.model)
    model.load_state_dict(state["model"])
    model.requires_grad_(False).eval()
    status = dict(model=args.name, expected=len(rows), completed=0, diagnostic=smoke,
                  state="running", checkpoint_selection="best.pth")
    dump(folder / "status.json", status)
    for index, row in enumerate(rows, 1):
        seq, frame = row["sequence_id"], int(row["frame_id"])
        seed = sample_seed(seq, frame)
        source = args.data / row["input_path"]
        digest = sha(source)
        path = folder / "predictions" / seq / f"fluid_mesh_{frame:04d}.npz"
        xyz = path.with_suffix(".xyz")
        if path.exists() and xyz.exists():
            with np.load(path, allow_pickle=False) as old:
                if (str(old["input_sha256"]) != digest or str(old["checkpoint_sha256"]) != checksum
                        or int(old["seed"]) != seed or old["prediction"].shape != (8192, 3)
                        or not np.array_equal(np.loadtxt(xyz, dtype=np.float32), old["prediction"])):
                    raise ValueError(f"Stale prediction at {path}")
        else:
            set_seed(seed)
            points = np.loadtxt(source, dtype=np.float32)
            if points.shape != (2048, 3) or not np.isfinite(points).all():
                raise ValueError(f"Bad input at {source}")
            pred = native.predict(model, points)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(xyz, pred, fmt="%.9g")
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, prediction=pred, input_sha256=digest,
                                seed=seed, checkpoint_sha256=checksum)
            temp.replace(path)
        status["completed"] = index
        if index == 1 or index % 10 == 0:
            dump(folder / "status.json", status)
            print(f"{args.split} {index}/{len(rows)} {seq}/{frame} 2048 -> 8192", flush=True)
    if sha(checkpoint) != checksum or not all(
            torch.equal(value.cpu(), state["model"][key]) for key, value in model.state_dict().items()):
        raise RuntimeError("Model changed during inference")
    status.update(state="completed", frozen_state_unchanged=True, checkpoint_unchanged=True)
    dump(folder / "status.json", status)


def metrics(args):
    cases = {args.name: str(args.run / args.split)}
    if args.with_b and args.split == "test":
        if not (B_DIR / "provenance.json").is_file():
            raise FileNotFoundError(f"No B e50 predictions under {B_DIR}. Run metrics without --with-b for PUFM only.")
        cases[B_NAME] = str(B_DIR)
    out = args.run / ("metrics_with_B" if B_NAME in cases else "metrics")
    dump(out / "sources.json", cases)
    cmd = [sys.executable, str(COMMON / "unified_metrics.py"), "--sources", str(out / "sources.json"),
           "--data", str(args.data), "--split", args.split, "--output", str(out),
           "--workers", str(args.metric_workers)]
    if args.action == "smoke":
        cmd += ["--limit", "1"]
    paths = [str(p) for p in RUNTIMES if p.is_dir()] + [os.environ.get("PYTHONPATH", "")]
    subprocess.run(cmd, check=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths))))
    print("Metrics", out / "summary.csv", flush=True)


def main():
    args = parse()
    if args.action == "smoke":
        args.run.mkdir(parents=True, exist_ok=True)
        args.run = Path(tempfile.mkdtemp(prefix="smoke-", dir=args.run))
    if args.action in ("all", "smoke", "test", "metrics") and not (args.data / "sample_manifest.csv").is_file():
        raise FileNotFoundError(f"Missing {args.split} data in {args.data}. Check --processed.")
    args.run.mkdir(parents=True, exist_ok=True)
    print("Run", args.run, flush=True)
    with output_lock(args.run / "run.lock"):
        if args.action in ("smoke", "train", "all"):
            from fluid_train import train
            train(args)
        if args.action in ("smoke", "test", "all"):
            infer(args)
        if args.action in ("smoke", "metrics", "all"):
            metrics(args)


if __name__ == "__main__":
    main()
