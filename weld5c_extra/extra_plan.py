"""Fixed recipe for the missing Phys-Liquid baselines on weld scheme C."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / "compare/phys-liquid-runs"
OUT = RUNS / "weld5c-extra-v1"
sys.path.insert(0, str(ROOT / "weld5c"))
from weldset import MANIFEST

DEFAULTS = ("RepKPU", "Grad-PU", "ANCF-Net", "PU-GAT")
BATCH = {"RepKPU": 32, "Grad-PU": 32, "ANCF-Net": 32, "PU-GAT": 12, "PU-DT": 32}
DISTANCE_STEP = {"Grad-PU": 153, "ANCF-Net": 500}


def data_root(path):
    default = Path.home() / "weld5c_v1"
    if not (default / "train/local_4x.h5").is_file():
        default = ROOT / "data/weld5c_v1"
    return (path or default).expanduser().resolve()


def add_models(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--models", nargs="+", choices=BATCH, help="Run a subset, e.g. --models Grad-PU")
    group.add_argument("--include-pudt", action="store_true", help="Also run the retired PU-DT baseline")


def selected(args):
    return tuple(dict.fromkeys(args.models or (BATCH if args.include_pudt else DEFAULTS)))


def fingerprint(name):
    # Include only this arm's dependencies. Changes to reporting must not invalidate training.
    files = [HERE / "extra_plan.py", HERE / "extra_worker.py",
             ROOT / "n_compare/PUFM-main/fluid_native.py"]
    files += [ROOT / "weld5c" / f for f in
              ("checksums.txt", "worker.py", "weldset.py", "objectives.py", "engines.py")]
    common = ROOT / "compare"
    files += [common / f for f in ("evaluate_pugaussian_protocol.py", "phys_liquid/fluid_test_common.py")]
    if name == "RepKPU":
        files.append(HERE / "rep_model.py")
        files += [common / f for f in ("native_training_adapter.py", "native_io_cache.py",
                  "retrain_adapters.py", "retrain_common.py", "phys_liquid/training_model.py")]
    elif name in DISTANCE_STEP:
        files.append(HERE / "distance_models.py")
    else:
        files += [HERE / "added_engine.py", common / "phys_liquid/added_models.py",
                  common / "phys_liquid/sample_train_val.py", common / "retrain_adapters.py",
                  common / "retrain_common.py"]
    vendor = (common if name in ("RepKPU", "Grad-PU") else ROOT / "n_compare") / (name + "-main")
    if not vendor.is_dir():
        raise FileNotFoundError(vendor)
    files += [p for p in vendor.rglob("*.py") if "build" not in p.parts and "evaluation_code" not in p.parts]
    sha = hashlib.sha256()
    for f in sorted(files, key=lambda p: p.relative_to(ROOT).as_posix()):
        sha.update(f.relative_to(ROOT).as_posix().encode() + b"\0")
        sha.update(f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return sha.hexdigest()


def config(name, small=False):
    batch = 2 if small else BATCH[name]
    cfg = dict(model=name, protocol="weld5c_v1", manifest=MANIFEST, source=fingerprint(name),
               batch_size=batch, steps_per_epoch=5162 // batch, epochs=100, val_every=5,
               seed=42, model_seed=2021 if name in ("PU-GAT", "PU-DT") else 21,
               sampler="balanced", initialization="scratch", selection="min val full CD_x1000")
    if name in DISTANCE_STEP:
        cfg["distance_step"] = DISTANCE_STEP[name]
    if name == "PU-GAT":
        cfg["gat_use_gan"] = True
    return cfg


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
