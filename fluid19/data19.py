"""Read the frozen repaired weld surfaces and build unweighted training patches."""
from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.spatial import cKDTree


_CHECKSUMS = Path(__file__).resolve().parents[1] / "weld5c/checksums.txt"
_COUNTS = {"train": 650, "val": 81, "test": 82}
_SEED = 42
_PER_FRAME = 8
_PROTOCOL = "fluid19_repaired_fps_knn_v1"


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _source(root, split):
    if split not in _COUNTS:
        raise ValueError(f"Unknown weld split: {split}")
    expected = {name: key for key, name in
                (line.split() for line in _CHECKSUMS.read_text(encoding="utf-8").splitlines())}
    data = "train/whole_4x.h5" if split == "train" else f"{split}/eval_4x.h5"
    roster = f"{split}.txt"
    # Only the requested split is opened, including during automatic restarts.
    for name in (roster, data):
        if _sha256(root / name) != expected[name]:
            raise ValueError(f"Expected the frozen weld5c_v1 file: {root / name}")
    frames = (root / roster).read_text(encoding="utf-8-sig").splitlines()
    if len(frames) != _COUNTS[split] or len(set(frames)) != len(frames):
        raise ValueError(f"Invalid frame list: {roster}")
    return root / data, frames, expected


def _arrays(path, split, frames, expected):
    n = len(frames)
    with h5py.File(path, "r") as h:
        if (h.attrs.get("protocol") != "weld5c_v1" or h.attrs.get("split") != split
                or h.attrs.get("manifest_sha256") != expected["frames.csv"]
                or h["frame"].asstr()[:].tolist() != frames):
            raise ValueError(f"Wrong surface version or frame order in {path}")
        y, ids = h["reference"][:], h["input_indices"][:]
        if (y.shape != (n, 8192, 3) or y.dtype != np.float32 or not np.isfinite(y).all()
                or ids.shape != (n, 2048) or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= 8192 or (np.diff(np.sort(ids, axis=1)) == 0).any()):
            raise ValueError(f"Invalid reference cloud or input indices in {path}")
        x = np.take_along_axis(y, ids[..., None], axis=1)
        if split != "train":
            saved = h["input"][:]
            if saved.dtype != np.float32 or not np.array_equal(saved, x):
                raise ValueError(f"Stored input is not the stable surface subset in {path}")
            x = saved
    return x, y, frames


def read_frames(root: Path, split: str):
    """Return (input, target, frame names) in stored order and coordinates.

    Training uses camera XYZ. Validation and test already use the input's
    normalized coordinates. In every split the target is the full repair.
    """
    path, frames, expected = _source(Path(root), split)
    return _arrays(path, split, frames, expected)


def _patches(points, frame, row):
    # Independent per-frame streams keep sample order stable across model runs.
    rng = np.random.default_rng([_SEED, int(frame)])
    xyz = points.astype(np.float64)
    centers = np.empty(_PER_FRAME, dtype=np.int64)
    nearest = np.full(len(xyz), np.inf)
    pick = int(rng.integers(len(xyz)))
    for i in range(_PER_FRAME):
        centers[i] = pick
        delta = xyz - xyz[pick]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
        pick = int(nearest.argmax())
    neighbors = cKDTree(xyz).query(xyz[centers], k=1024)[1]
    # PU-CRN's native nonuniform index sampler must not see KNN distance order.
    patches = np.stack([rng.permutation(ids) for ids in neighbors])
    inputs = np.stack([rng.choice(1024, 256, replace=False) for _ in centers])
    y = points[patches]
    x = np.take_along_axis(y, inputs[..., None], axis=1)
    center = x.mean(axis=1, dtype=np.float64)
    radius = np.linalg.norm(x - center[:, None, :], axis=2).max(axis=1)
    if len(np.unique(centers)) != _PER_FRAME or not np.all(radius > 0):
        raise ValueError(f"Degenerate repaired surface in frame {frame}")
    return dict(poisson_256=x, poisson_1024=y, center_index=centers,
                patch_indices=patches.astype(np.int64), input_indices=inputs.astype(np.int64),
                frame=np.full(_PER_FRAME, frame, dtype="S4"),
                whole_row=np.full(_PER_FRAME, row, dtype=np.int64), center=center, radius=radius)


def _content(h):
    digest = hashlib.sha256()
    for key in sorted(h):
        a = h[key]
        digest.update(f"{key}:{a.shape}:{a.dtype.str}".encode())
        for start in range(0, len(a), 256):
            digest.update(a[start:start + 256].tobytes())
    return digest.hexdigest()


def prepare(root: Path, out: Path) -> Path:
    """Build once, then verify and reuse one shared H5 for all patch models."""
    root, out = Path(root), Path(out)
    path, frames, expected = _source(root, "train")
    n = len(frames) * _PER_FRAME
    attr = dict(protocol=_PROTOCOL, split="train", seed=_SEED, patches_per_frame=_PER_FRAME,
                source_sha256=expected["train/whole_4x.h5"], roster_sha256=expected["train.txt"])
    result = out / "train.h5"
    if result.exists():
        with h5py.File(result, "r") as h:
            if (any(h.attrs.get(k) != v for k, v in attr.items())
                    or h["poisson_256"].shape != (n, 256, 3)
                    or h["poisson_1024"].shape != (n, 1024, 3)
                    or h.attrs.get("content_sha256") != _content(h)):
                raise ValueError(f"Wrong or damaged patch cache, choose a new directory: {result}")
        return result

    _, surfaces, _ = _arrays(path, "train", frames, expected)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        pending = Path(temp) / "train.h5"
        with h5py.File(pending, "w") as h:
            h.attrs.update(attr)
            for i, frame in enumerate(frames):
                data = _patches(surfaces[i], frame, i)
                for name, a in data.items():
                    if i == 0:
                        h.create_dataset(name, (n, *a.shape[1:]), dtype=a.dtype)
                    h[name][i * _PER_FRAME:(i + 1) * _PER_FRAME] = a
            h.attrs["content_sha256"] = _content(h)
        pending.replace(result)
    return result
