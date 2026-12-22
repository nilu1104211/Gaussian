"""Shared I/O, source identity and schedule. No upstream model imports here."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from fluid18_refine.train import atomic, save_json, save_rows, exclusive
from weld5c.weldset import digest

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "compare/phys-liquid-runs/fluid19-v1"
# batch size, drop_last, model seed
MODELS = {
    "PU-CRN": (64, True, 42), "PointPAD": (32, False, 21),
    "PSCU": (16, True, 5), "PUFM": (64, False, 21),
    "Grad-PU": (32, False, 21), "ANCF-Net": (32, False, 21),
    "RepKPU": (32, False, 21), "PU-GAT": (12, True, 2021),
    "B": (64, True, 42),
}
EPOCHS, INTERVAL, HEAD_EPOCHS = 100, 5, 20
PROTOCOL = "fluid19-stabilized-no-confidence-v1"
ASSETS = ROOT / "fluid19/assets"


def fluid_checkpoint():
    from fluid18_refine.backbone import checkpoint, WEIGHTS
    try:
        return checkpoint("fluid")
    except FileNotFoundError:
        path = ASSETS / "epoch_50.pth"
        expected = WEIGHTS["fluid"][1]
        if not path.is_file():
            raise
        if digest(path) != expected:
            raise ValueError(f"Incorrect fluid B weights at {path}")
        return path, expected


def contour_root(root):
    from weld5c_proj.contours import FILE
    return ASSETS if not (root / FILE).exists() and (ASSETS / FILE).is_file() else root


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def save_checkpoint(path, state):
    atomic(path, lambda tmp: torch.save(state, tmp))


def save_array(path, values):
    def write(tmp):
        with tmp.open("wb") as f:
            np.save(f, values, allow_pickle=False)
    atomic(path, write)


def stamp(paths):
    h = hashlib.sha256()
    for p in sorted(set(paths)):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def code_id(name):
    here = ROOT / "fluid19"
    sources = [here / "common.py", here / "data19.py", ROOT / "compare/evaluate_pugaussian_protocol.py",
               ROOT / "weld5c/weldset.py", ROOT / "compare/phys_liquid/fluid_test_common.py"]
    if name in MODELS:
        sources += [here / "worker.py", ROOT / "weld5c/checksums.txt"]
        if name == "B":
            sources += [here / "b19.py"]
            sources += [ROOT / f for f in ("weld5c_proj/projection.py", "weld5c_proj/contours.py",
                          "weld5c_tune/loss.py", "weld5/weldset.py")]
        else:
            sources += [here / "baselines19.py"]
            sources += [ROOT/"weld5/engines.py", ROOT/"n_compare/PUFM-main/fluid_native.py"]
            folders = {"PU-CRN": "baseline/3DVision-main/PointUpsampling/PUCRN",
                       "Grad-PU": "compare/Grad-PU-main", "RepKPU": "compare/RepKPU-main"}
            directory = ROOT / folders.get(name, "n_compare/" + name + "-main")
            upstream = list(directory.rglob("*.py"))
            if not upstream:
                raise FileNotFoundError(directory)
            sources += upstream
            sources += [ROOT / "compare" / f for f in ("phys_liquid/added_models.py",
                "phys_liquid/extra_models.py", "phys_liquid/training_model.py",
                "native_training_adapter.py", "retrain_adapters.py")]
    else:
        sources += [here / "refinement.py", ROOT / "weld5c_tune/post.py",
                    ROOT / "weld5c_tune/surface_post.py"]
        sources += list((ROOT / "fluid18_refine").glob("*.py"))
    if name in ("B", "refine"):
        directory = ROOT / "our/PUCRN-Fluid"
        sources += list((directory / "network").glob("*.py"))
        sources += list(directory.glob("*.py"))
    return stamp([p for p in sources if not p.name.startswith("test_")])


def guard_config(out, cfg):
    out.mkdir(parents=True, exist_ok=True)
    f = out / "config.json"
    if f.exists():
        if read(f) != cfg:
            raise ValueError(f"Data, settings or source changed in {out}. Choose another --out.")
    elif any(p.name != "train.lock" for p in out.iterdir()):
        raise ValueError(f"Refusing to reuse unidentified files in {out}")
    else:
        save_json(f, cfg)


def selected_model(out, name, smoke=False):
    cfg = read(out / "config.json")
    rec = read(out / "selection.json")
    path = out / "best.pth"
    if (cfg["protocol"] != PROTOCOL or cfg["dataset"] != "weld" or cfg["model"] != name
            or cfg["code"] != code_id(name) or cfg["smoke"] != smoke
            or rec["completed_epochs"] != (1 if smoke else EPOCHS)
            or rec["sha256"] != digest(path)):
        raise ValueError(f"Unverified {name} model at {out}")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["config"] != cfg or obj["epoch"] != rec["best_epoch"] or obj["cd"] != rec["best_cd"]:
        raise ValueError(f"Invalid selection for {name}")
    return obj, rec["sha256"]
