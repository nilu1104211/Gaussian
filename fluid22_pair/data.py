"""Read Fluid19 whole-frame pairs without resampling or writing a cache."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

from fluid19.data19 import _source
from fluid19.fluid_test import _MANIFEST
from weld5c.weldset import digest, normalize


# Sequence, frame and relative bundle names from the frozen Phys-Liquid
# fluid-added-v3 PSCU training manifest. Do not depend on those run files.
_ROSTERS = {
    "train": "6661e7d37a6ad72af9e013ea471992a46e995ee3fb829bf8204b79c0b502cf85",
    "val": "3271287193f23141eb63f2aea919b0412a99a9f316f9ba1652caf55f795bd318",
}


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _fluid(root, split):
    folder = (root / f"{split}_full_boundary_2048_8192_v1").resolve()
    manifest = folder / "sample_manifest.csv"
    fingerprint = digest(manifest)
    if split == "test":
        if fingerprint != _MANIFEST:
            raise ValueError(f"Unexpected Phys-Liquid test manifest: {manifest}")
    else:
        config = json.loads((folder / "sampling_config.json").read_text(encoding="utf-8-sig"))
        summary = json.loads((folder / "generation_summary.json").read_text(encoding="utf-8-sig"))
        if (config["split"] != split or not summary["complete"] or summary["failed"]
                or not summary["full_split_complete"]):
            raise ValueError(f"Incomplete Phys-Liquid split: {folder}")
    rows = _csv(manifest)
    if any(r["split"] != split or r["status"] != "success" for r in rows):
        raise ValueError(f"Invalid frame in {manifest}")
    keys = sorted((r["sequence_id"], int(r["frame_id"]), r["bundle_path"]) for r in rows)
    ids = [f"{s}_{i:04d}" for s, i, _ in keys]
    groups = [s for s, _, _ in keys]
    if split in _ROSTERS:
        names = "".join(f"{s}_{i:04d} {b}\n" for s, i, b in keys)
        if sha256(names.encode()).hexdigest() != _ROSTERS[split]:
            raise ValueError(f"Unexpected sequence or frame list: {manifest}")
    paths = [(folder / b).resolve() for _, _, b in keys]
    for path in paths:
        path.relative_to(folder)
        if not path.is_file():
            raise FileNotFoundError(path)
    return ids, groups, paths, fingerprint


def _weld(root, split):
    # Fluid19 validates the split-specific roster and H5 against weld5c/checksums.txt.
    path, ids, expected = _source(root, split)
    table = root / "frames.csv"
    if digest(table) != expected["frames.csv"]:
        raise ValueError(f"Unexpected weld split manifest: {table}")
    groups = {r["frame"]: r["group"] for r in _csv(table) if r["split"] == split}
    ordered = [groups[key] for key in ids]
    with h5py.File(path, "r") as h:
        if (h.attrs["protocol"] != "weld5c_v1" or h.attrs["split"] != split
                or h.attrs["manifest_sha256"] != expected["frames.csv"]
                or h["frame"].asstr()[:].tolist() != ids
                or (split != "train" and h["split_group"].asstr()[:].tolist() != ordered)):
            raise ValueError(f"Incorrect weld frame order or surface: {path}")
    return ids, ordered, path, expected[path.relative_to(root).as_posix()]


class Frames:
    """Return (id, input, target) in Fluid19 coordinates, before model transforms.

    Only the weld training H5 stores raw camera XYZ. All other sources already
    store normalized coordinates. No mesh or curvature data are needed here.
    Construction checks the split without loading point clouds. The fingerprint
    is the SHA-256 of the fluid sample manifest or the verified weld H5.
    """

    def __init__(self, domain: str, split: str, root: Path):
        if domain not in ("fluid", "weld") or split not in ("train", "val", "test"):
            raise ValueError(f"Unknown data split: {domain}/{split}")
        self.domain, self.split = domain, split
        if domain == "fluid":
            self.ids, self.groups, self._paths, self.fingerprint = _fluid(Path(root), split)
        else:
            self.ids, self.groups, self._h5, self.fingerprint = _weld(Path(root), split)
            self._block = None

    def __len__(self):
        return len(self.ids)

    def _weld_pair(self, i):
        # H5 uses 16-frame gzip chunks. Keep one decompressed block per reader
        # but never carry an open h5py handle across DataLoader workers.
        start = i // 16 * 16
        if self._block is None or self._block[0] != start:
            sl = slice(start, start + 16)
            with h5py.File(self._h5, "r") as h:
                y = h["reference"][sl]
                ix = h["input_indices"][sl]
                x = None if self.split == "train" else h["input"][sl]
            self._block = start, y, ix, x
        _, y, ix, x = self._block
        j = i - start
        return y[j].copy(), ix[j], None if x is None else x[j].copy()

    def __getitem__(self, i):
        key = self.ids[i]
        if self.domain == "fluid":
            with np.load(self._paths[i], allow_pickle=False) as z:
                x, y, ix = z["input"], z["gt"], z["input_indices"]
                scale = float(z["scale"].item())
                if not 0 < scale < np.inf:
                    raise ValueError(f"Invalid normalization scale: {key}")
        else:
            y, ix, x = self._weld_pair(i % len(self))
        if (y.shape != (8192, 3) or y.dtype != np.float32 or not np.isfinite(y).all()
                or ix.shape != (2048,) or ix.dtype.kind not in "iu"
                or ix.min() < 0 or ix.max() >= len(y) or len(np.unique(ix)) != 2048):
            raise ValueError(f"Invalid whole-frame pair: {key}")
        if x is None:
            x, y, _ = normalize(y[ix][None], y[None])
            return key, x[0], y[0]
        if x.dtype != np.float32 or not np.array_equal(x, y[ix]):
            raise ValueError(f"Stored input disagrees with reference indices: {key}")
        return key, x, y
