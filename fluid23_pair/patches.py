"""Read the original training-only patch pairs into CPU memory, without disk caches."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

from fluid19 import data19

_RUNS = Path(__file__).resolve().parents[1] / "compare/phys-liquid-runs"
_SMOKE = 64
# Phys-Liquid B50 and PUFM used this same manifest. Its train entry pins train.h5.
_FLUID_MANIFEST = "d875b31e9f38afab4228c5d666bda761b7dcebfd6a5b0f0b2ecdcc5b17e6b319"
_FLUID_FRAMES = 6247
# Fluid19's _content over just the two coordinate datasets of prepared/train.h5.
# This checks the arrays even if regenerated, independently of the HDF5 container.
_WELD_PAIRS = "7ca52b280500f895ae9e8685889462c79914bfa9fe9127e98b5794efb5df43a7"
_WELD_PREFIX = "0cfd1566729386bea7aacf6142f149d3443f55ae568c87f54f00800108c7ffad"
_NAMES = ("poisson_256", "poisson_1024")


def _read_pairs(h, total, count):
    # Each Phys-Liquid patch is a separate gzip chunk. Bound HDF5's per-read
    # chunk bookkeeping and decompress once, not after each epoch's shuffle.
    arrays = []
    for key, n in zip(_NAMES, (256, 1024)):
        d = h[key]
        if d.dtype != np.float32 or d.shape != (total, n, 3):
            raise ValueError(f"Unexpected {key} in {h.filename}")
        a = np.empty((count, n, 3), dtype=np.float32)
        for i in range(0, count, 512):
            rows = np.s_[i:min(i + 512, count)]
            d.read_direct(a, source_sel=rows, dest_sel=rows)
            if not np.isfinite(a[rows]).all():
                raise ValueError(f"Nonfinite {key} in {h.filename}")
        arrays.append(a)
    return arrays


def _fluid(root, smoke):
    folder = root / "training_patches_256_1024_v1"
    raw = (folder / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != _FLUID_MANIFEST:
        raise ValueError(f"Expected the original Phys-Liquid patch manifest in {folder}")
    meta = json.loads(raw)
    info, cfg = meta["train"], meta["config"]
    frames = info["frames"]
    ids = [f"{r['sequence_id']}_{int(r['frame_id']):04d}" for r in frames]
    groups = [r["sequence_id"] for r in frames]
    total = len(ids) * 12
    path = folder / "train.h5"
    if (cfg["diagnostic"] or len(ids) != _FLUID_FRAMES or len(set(ids)) != len(ids)
            or info["patches_per_frame"] != 12 or info["patch_count"] != total
            or info["file"] != path.name or path.stat().st_size != info["bytes"]):
        raise ValueError(f"Invalid Phys-Liquid training data in {folder}")
    if not smoke and data19._sha256(path) != info["sha256"]:
        raise ValueError(f"Phys-Liquid training SHA-256 mismatch: {path}")
    count = _SMOKE if smoke else total
    with h5py.File(path, "r") as h:
        if (h.attrs["split"] != "train" or h.attrs["patches_per_frame"] != 12
                or h.attrs["source_sha256"] != cfg["source_sha256"]):
            raise ValueError(f"Wrong Phys-Liquid patch source: {path}")
        x, y = _read_pairs(h, total, count)
    fingerprint = dict(manifest_sha256=_FLUID_MANIFEST, train_h5_sha256=info["sha256"])
    if smoke:
        fingerprint["prefix_sha256"] = data19._content(dict(zip(_NAMES, (x, y))))
    return ids, groups, x, y, fingerprint


def _weld(root, smoke):
    expected = {name: key for key, name in
                (line.split() for line in data19._CHECKSUMS.read_text(encoding="utf-8").splitlines())}
    for name in ("train.txt", "frames.csv"):
        if data19._sha256(root / name) != expected[name]:
            raise ValueError(f"Unexpected weld roster: {root / name}")
    ids = (root / "train.txt").read_text(encoding="utf-8-sig").splitlines()
    with (root / "frames.csv").open(encoding="utf-8-sig", newline="") as stream:
        group = {r["frame"]: r["group"] for r in csv.DictReader(stream) if r["split"] == "train"}
    groups = [group[key] for key in ids]
    step = data19._PER_FRAME
    total = len(ids) * step
    count = _SMOKE if smoke else total
    source = expected["train/whole_4x.h5"]
    for name in ("fluid19-v1", "weld-ablation-v1"):
        path = _RUNS / name / "prepared/train.h5"
        if not path.is_file():
            continue
        with h5py.File(path, "r") as h:
            if (h.attrs["protocol"] != data19._PROTOCOL or h.attrs["split"] != "train"
                    or h.attrs["source_sha256"] != source or h.attrs["seed"] != data19._SEED
                    or h.attrs["roster_sha256"] != expected["train.txt"]
                    or h.attrs["patches_per_frame"] != step
                    or not np.array_equal(h["frame"].asstr()[:count], np.repeat(ids, step)[:count])):
                raise ValueError(f"Wrong Fluid19 patch source: {path}")
            x, y = _read_pairs(h, total, count)
        break
    else:
        # Some servers retained only the original repaired whole-frame file.
        # Regenerate the same patches directly in memory, never train/local_4x.h5.
        path = root / "train/whole_4x.h5"
        if not smoke and data19._sha256(path) != source:
            raise ValueError(f"Unexpected repaired weld surface: {path}")
        x = np.empty((count, 256, 3), dtype=np.float32)
        y = np.empty((count, 1024, 3), dtype=np.float32)
        with h5py.File(path, "r") as h:
            if (h.attrs["protocol"] != "weld5c_v1" or h.attrs["split"] != "train"
                    or h.attrs["manifest_sha256"] != expected["frames.csv"]
                    or h["frame"].asstr()[:].tolist() != ids):
                raise ValueError(f"Wrong weld training surface or frame order: {path}")
            for i, points in enumerate(h["reference"][:count // step]):
                patch = data19._patches(points, ids[i], i)
                x[i*step:(i+1)*step] = patch["poisson_256"]
                y[i*step:(i+1)*step] = patch["poisson_1024"]
    coordinates = data19._content(dict(zip(_NAMES, (x, y))))
    if coordinates != (_WELD_PREFIX if smoke else _WELD_PAIRS):
        raise ValueError(f"Training coordinates differ from the original Fluid19 patches: {path}")
    return ids, groups, x, y, dict(source_sha256=source, roster_sha256=expected["train.txt"],
                                  pairs_sha256=coordinates)


class Patches:
    """Unmodified XYZ from the two training H5 datasets, prior to normalization.

    ids and groups describe the source frames. len() and batch() index patches.
    Smoke runs expose only the first 64 patches, and skip full-file scans.
    """

    def __init__(self, domain, root, smoke=False):
        if domain not in ("fluid", "weld"):
            raise ValueError(f"Unknown training domain: {domain}")
        load = _fluid if domain == "fluid" else _weld
        self.ids, self.groups, self._x, self._y, identity = load(Path(root), smoke)
        self.fingerprint = dict(domain=domain, split="train", smoke=bool(smoke),
                                patches=len(self._x), **identity)

    def __len__(self):
        return self.fingerprint["patches"]

    def batch(self, indices):
        if self._x is None:
            raise RuntimeError("Training patches already released")
        rows = np.asarray(indices)
        if rows.ndim != 1 or rows.dtype.kind not in "iu":
            raise ValueError("Expected a vector of integer patch indices")
        if len(rows) and (rows.min() < 0 or rows.max() >= len(self)):
            raise IndexError("Patch index out of range")
        # Fancy indexing returns independent arrays even for repeated rows.
        return self._x[rows], self._y[rows]

    def close(self):
        self._x = self._y = None
