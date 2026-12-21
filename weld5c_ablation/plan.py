"""Four paired runs. Never write into the original five-model run."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "weld5c"))
from weldset import MANIFEST, digest

RUNS = ROOT / "compare/phys-liquid-runs"
ARCHIVE = RUNS / "weld5c-v1"
GROUPS = {
    "PU-CRN": ("PU-CRN", False),
    "PU-CRN_L3": ("PU-CRN", True),
    "B_noL3": ("B", False),
    "B": ("B", True),
}
SPLITS = {"test": "", "test_v2": "v2_replay"}
PANELS = ("final", "best")
# These are the original server files returned with the scheme C run.
PINNED = {
    "PU-CRN": {
        "best": "b02466fb598698a28547fe00dbea4831b3c08c0bf7538e43e1d07d5b9e629549",
        "final": "58e894163c13f156d11cde88ec0e768403a7693626bf8b98ef171c572b7fded7",
    },
    "B": {
        "best": "b0e7cde0dd9651821b5fc8f2475c2c5cc6f5b060e390b09477655545c43d5ccd",
        "final": "cedb801b15aa73df6e23b630b1de0db7dd3139642a484be9e6e40a9b353860cd",
    },
}


def output(fresh):
    return RUNS / ("weld5c-ablation-v1-fresh" if fresh else "weld5c-ablation-v1")


def checkpoint(out, name, panel, fresh):
    base = ARCHIVE if name in PINNED and not fresh else out / "training"
    return base / name / (panel + ".pth")


def verify_archive():
    # Compare with the exact training-code fingerprint stored inside both old checkpoints.
    source = hashlib.sha256()
    for filename in ("engines.py", "worker.py", "weldset.py", "objectives.py", "checksums.txt"):
        source.update((ROOT / "weld5c" / filename).read_bytes().replace(b"\r\n", b"\n"))
    if source.hexdigest() != "65b0f3e86f4ee37be1d7e18b4c7969f0d67f72c8e2b06033b9b403ecc9d77380":
        raise ValueError("weld5c training code differs from the original run at ad266d9")
    for name, panels in PINNED.items():
        for panel, expected in panels.items():
            path = ARCHIVE / name / (panel + ".pth")
            if not path.is_file() or digest(path) != expected:
                raise ValueError(
                    f"Missing or changed scheme C checkpoint {path}. "
                    "Restore the original file or use --fresh for four new runs."
                )
    print("Verified both original best and epoch-100 checkpoints for PU-CRN and B.")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fingerprint():
    h = hashlib.sha256()
    for p in (
        HERE / "plan.py",
        HERE / "trial.py",
        ROOT / "weld5c/worker.py",
        ROOT / "weld5c/engines.py",
        ROOT / "weld5c/objectives.py",
        ROOT / "weld5c/weldset.py",
        ROOT / "weld5c/checksums.txt",
        ROOT / "our/PUCRN-Fluid/fluid7_curvature.py",
        ROOT / "our/PUCRN-Fluid/frame.py",
        ROOT / "our/PUCRN-Fluid/fluid10_direction.py",
        ROOT / "our/PUCRN-Fluid/fluid9_direction.py",
        ROOT / "compare/phys_liquid/training_model.py",
        ROOT / "compare/retrain_adapters.py",
        *sorted((ROOT / "our/PU-GCSNet/network").glob("*.py")),
        *sorted((ROOT / "our/PUCRN-Fluid/network").glob("*.py")),
    ):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def config(name, fresh, small=False):
    model, l3 = GROUPS[name]
    return dict(
        model=model,
        trial=name,
        l3=l3,
        batch_size=2 if small else 64,
        epochs=100,
        val_every=5,
        seed=42,
        manifest=MANIFEST,
        source=fingerprint(),
        initialization="scratch",
        selection="min val full CD_x1000",
        decay_iter=round(50000 * (5162 // 64) / 1171),
        protocol="weld5c_v1",
        half=False,
        sampler="balanced",
        test_merge="anchored",
        val_merge="anchored" if fresh or model == "B" else "fps",
    )
