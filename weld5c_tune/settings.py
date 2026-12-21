"""Keep this experiment separate from both the fluid and weld5c training code."""
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "weld5c_ablation"))
import plan
from weldset import digest

OUT = plan.RUNS / "weld5c-tune-v1"
REFERENCES = {"B60": ("B", 60), "PU25": ("PU-CRN", 25)}
# Values are (multiplier on the original L3 calibration, coverage coefficient).
ARMS = {"B_half_cover": (0.5, 0.25), "B_half": (0.5, 0.0), "B_quarter_cover": (0.25, 0.25)}
PRIMARY = "B_half_cover"
LIMITS = {"CD_x1000": 1.01, "extent_RMSE_percent": 1.02, "HD_x1000": 1.02, "unseen_x1000": 1.0}
EPOCHS = tuple(range(5, 101, 5))


def reference(name):
    model, _ = REFERENCES[name]
    path = plan.ARCHIVE / model / "best.pth"
    if not path.is_file() or digest(path) != plan.PINNED[model]["best"]:
        raise ValueError(f"Missing or changed original scheme C checkpoint: {path}")
    return path


def config(name, small=False):
    cfg = plan.config("B", False, small)
    ratio, cover = ARMS[name]
    h = hashlib.sha256(cfg["source"].encode())
    for f in (
        HERE / "fit.py",
        HERE / "loss.py",
        HERE / "settings.py",
        ROOT / "weld5c_ablation" / "trial.py",
        ROOT / "weld5c" / "score.py",
    ):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    cfg.update(
        trial=name,
        source=h.hexdigest(),
        l3_multiplier=ratio,
        coverage=cover,
        selection="min val MCFE within B60 limits",
        limits=LIMITS,
    )
    return cfg


def record(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))
