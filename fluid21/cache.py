"""Paired, resumable cache of frozen B50 candidates and their native anchored FPS."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from compare.phys_liquid.fluid_test_common import sample_seed
from fluid18_refine.backbone import WEIGHTS
from fluid19.common import atomic, seed
from fluid20.refine import N, validate
from fluid20_cross.inference import build_backbone, selected_indices

B_SHA = WEIGHTS["fluid"][1]


def _metadata(split, sample):
    group, number = sample["id"].rsplit("_", 1)
    if group != sample["group"] or not number.isdigit():
        raise ValueError(f"Bad fluid frame ID {sample['id']}")
    return dict(frame=sample["id"], split=split, sha=B_SHA, seed=sample_seed(group, int(number)))


def _digest(meta, observed, xyz, ids):
    h = sha256(repr(tuple(meta.values())).encode("utf-8"))
    for a in (observed, xyz, ids):
        h.update(np.ascontiguousarray(a))
    return h.hexdigest()


def _save(path, sample, meta, prediction):
    raw, xyz, ids = prediction
    if (not np.array_equal(raw[:N], sample["x"]) or ids.dtype.kind not in "iu"
            or not np.array_equal(ids, selected_indices(raw, xyz))):
        raise ValueError(f"Misaligned B50 predictions for {sample['id']}")
    # The 24,576 candidates fit in uint16. Storing the indices and anchors
    # reproduces the merged B frame exactly without duplicating its new points.
    ids = ids.astype(np.uint16)
    observed = raw[:N]
    checksum = _digest(meta, observed, xyz, ids)

    def write(tmp):
        with tmp.open("wb") as stream:
            np.savez(stream, **meta, observed=observed, xyz=xyz, ids=ids, checksum=checksum)

    atomic(path, write)


def read_inputs(row):
    """Recover the exact aligned triple, never using targets for correspondence."""
    path = Path(row["cache_path"])
    meta = _metadata(path.parent.name, row)
    with np.load(path, allow_pickle=False) as z:
        if any(z[key].item() != value for key, value in meta.items()):
            raise ValueError(f"Wrong B50 cache identity: {path}")
        observed, xyz, ids = z["observed"], z["xyz"], z["ids"]
        if (observed.dtype != np.float32 or observed.shape != (N, 3)
                or not np.array_equal(observed, row["x"])
                or xyz.dtype != np.float32 or xyz.shape != (24576, 3) or not np.isfinite(xyz).all()
                or ids.dtype != np.uint16 or ids.shape != (6144,) or ids.max() >= len(xyz)
                or len(np.unique(ids)) != len(ids)
                or _digest(meta, observed, xyz, ids) != z["checksum"].item()):
            raise ValueError(f"Damaged or unaligned B50 cache: {path}")
    ids = ids.astype(np.int64)
    raw = np.concatenate((observed, xyz[ids]))
    validate(raw)
    if "raw" in row and not np.array_equal(row["raw"], raw):
        raise ValueError(f"Cached B50 prediction has changed: {path}")
    return raw, xyz, ids


def materialize(split, samples, dest, *, generator=None):
    """Build missing frames only. The caller holds the run's exclusive lock."""
    if split not in ("train", "val"):
        raise ValueError(f"Unexpected training split {split}")
    directory = Path(dest) / "cache" / split
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    created = 0
    for i, sample in enumerate(samples):
        path = directory / f"{i:05d}.npz"
        if not path.exists():
            if generator is None:
                print("Loading frozen B50 for missing", split, "frames", flush=True)
                generator = build_backbone()
            meta = _metadata(split, sample)
            seed(meta["seed"])
            _save(path, sample, meta, generator(sample["x"].copy()))
            created += 1
        row = dict(sample, cache_path=path)
        row["raw"] = read_inputs(row)[0]
        rows.append(row)
        if i == 0 or (i+1) % 100 == 0 or i+1 == len(samples):
            print(split, "B50 cache", i+1, "/", len(samples), "new", created, flush=True)
    return rows
