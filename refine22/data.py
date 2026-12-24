"""Load the original partitions and stream verified, same-pass frozen B inputs."""
from functools import partial
from pathlib import Path

from fluid18_refine.datasets import load_split
from fluid19.common import ROOT, digest, read, seed
from fluid19.refinement import weld_rows
from fluid21 import cache as fluid
from weld21 import backbone as weld

from .spans import apply_spans

RUNS = ROOT / "compare/phys-liquid-runs"
PREVIOUS = {"fluid": RUNS/"fluid21-v1", "weld": RUNS/"weld21-v1"}
_CACHE = {"fluid": fluid, "weld": weld}
B_SHA = {domain: cache.B_SHA for domain, cache in _CACHE.items()}


def load_data(domain, root, check):
    """Read only training and validation data. Fingerprints follow the original runs."""
    root = Path(root)
    nt, nv = (8, 2) if check else (None, None)
    if domain == "fluid":
        train = load_split(domain, "train", root, nt)
        val = load_split(domain, "val", root, nv)
        if set(train.calibration).intersection(val.calibration):
            raise ValueError("Overlapping fluid training and validation sequences")
        splits = dict(train=train.fingerprint, val=val.fingerprint)
    elif domain == "weld":
        train = weld_rows(root, "train", nt)
        val = weld_rows(root, "val", nv)
        if len({r["id"] for r in train + val}) != len(train) + len(val):
            raise ValueError("Duplicate weld training or validation frames")
        splits = dict(train=digest(root/"train/whole_4x.h5"), val=digest(root/"val/eval_4x.h5"))
        apply_spans(train)
    else:
        raise ValueError(f"Unknown domain {domain}")
    previous = read(PREVIOUS[domain]/"refine/config.json")
    # Limited Phys-Liquid loaders include the limit in the fingerprint.
    if (previous["dataset"] != domain or previous["smoke"] or previous["backbone_sha256"] != B_SHA[domain]
            or ((not check or domain == "weld") and splits != previous["splits"])):
        raise ValueError(f"Unexpected {domain} partition or frozen backbone")
    return train, val, splits


def load_test(domain, root):
    """Called separately after selection. Both original loaders verify the test roster."""
    if domain == "fluid":
        from fluid19.fluid_test import load_test as fluid_test
        return fluid_test(Path(root))
    if domain == "weld":
        return weld_rows(Path(root), "test")
    raise ValueError(f"Unknown domain {domain}")


def iter_cached(domain, split, samples, dest):
    """Yield (row, (raw, xyz, ids)) in order. The caller owns the new run lock."""
    if domain not in _CACHE or split not in ("train", "val", "test"):
        raise ValueError(f"Unknown partition {domain}/{split}")
    cache = _CACHE[domain]
    source = PREVIOUS[domain]/"refine/cache"/split
    target = Path(dest)/"cache"/split
    if any(prior.resolve() in target.resolve().parents for prior in PREVIOUS.values()):
        raise ValueError("Cannot write to a previous run")
    predict = None
    created = 0
    for i, sample in enumerate(samples):
        name = f"{i:05d}.npz"
        path = source/name
        if not path.is_file():
            path = target/name
            if not path.is_file():
                meta = cache._metadata(split, sample)
                if predict is None:
                    print("Loading frozen B for missing", domain, split, "frames", flush=True)
                    predict = (fluid.build_backbone() if domain == "fluid" else
                               partial(weld.predict, weld.load_backbone()))
                    target.mkdir(parents=True, exist_ok=True)
                seed(meta["seed"])
                fluid._save(path, sample, meta, predict(sample["x"].copy()))
                created += 1
        # Both readers check the split, frame, input, seed, backbone and content digest.
        row = dict(sample, cache_path=path)
        inputs = cache.read_inputs(row)
        row["raw"] = inputs[0]
        if i == 0 or (i+1) % 100 == 0:
            print(domain, split, "cache", i+1, "new", created, flush=True)
        yield row, inputs
