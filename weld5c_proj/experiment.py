"""Only the two new scheme C trials. Do not change any previous experiment's config."""
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "weld5c_tune"))
from settings import EPOCHS, LIMITS, digest, plan, read, record

OUT = plan.RUNS / "weld5c-proj-v1"
HALF = "B_half"
PROJ = "B_half_cover_proj"
ARMS = (HALF, PROJ)


def fingerprint(projected):
    # Sort relative POSIX names explicitly. Windows and Linux sort Path objects differently.
    paths = [
        HERE / "experiment.py", HERE / "train_arm.py",
        *(ROOT / "weld5c" / name for name in (
            "checksums.txt", "weldset.py", "engines.py", "worker.py", "objectives.py", "score.py"
        )),
        ROOT / "weld5c_ablation/plan.py", ROOT / "weld5c_ablation/trial.py",
        ROOT / "weld5c_tune/fit.py", ROOT / "weld5c_tune/loss.py",
        ROOT / "compare/retrain_common.py", ROOT / "compare/retrain_worker.py",
        *(ROOT / "our/PUCRN-Fluid" / name for name in (
            "fluid7_curvature.py", "fluid9_direction.py", "fluid10_direction.py", "frame.py"
        )),
        *(ROOT / "our/PUCRN-Fluid/network").glob("*.py"),
    ]
    if projected:
        paths.extend([HERE / "projection.py", HERE / "contours.py"])
    h = hashlib.sha256()
    for rel in sorted(p.relative_to(ROOT).as_posix() for p in paths):
        h.update(rel.encode() + b"\0")
        h.update((ROOT / rel).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def config(name, small=False):
    if name not in ARMS:
        raise ValueError(f"Unknown trial {name}")
    projected = name == PROJ
    cfg = plan.config("B", False, small)
    cfg.update(
        trial=name, source=fingerprint(projected), l3_multiplier=0.5,
        coverage=0.25 if projected else 0.0, projection=projected,
        projection_ratio=0.05 if projected else 0.0,
        calibration_batches=32 if projected else 0,
        selection="min val CD + min val MCFE within B60 limits + epoch 100",
        limits=LIMITS,
    )
    return cfg
