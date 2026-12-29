"""Prepare the original whole-frame train/val splits for Fluid24, on CPU.

    python -Bu -m fluid24_server.data --output /path/to/run/data
    python -Bu -m fluid24_server.data --output /path/to/smoke/data --local-cache

Production reads only Phys-Liquid bundles and weld5c_v1. The explicit local
mode pairs the existing B3 training subset with B2's observation weights.
No test predictions, test samples, CUDA extensions or trained models are used.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from fluid22_pair.data import _fluid, _weld
from weld5c.weldset import digest, normalize


ROOT = Path(__file__).resolve().parents[1]
FLUID_ROOT = Path(os.environ.get("FLUID_ROOT", ROOT.parent / "fluid_resampling/processed"))
WELD_ROOT = Path(os.environ.get("WELD_ROOT", ROOT.parent / "weld5c_v1"))
COUNTS = {"fluid": {"train": (6247, 80), "val": (810, 10)},
          "weld": {"train": (650, 128), "val": (81, 16)}}


def _check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def _empty(names, groups):
    n = len(names)
    return dict(x=np.empty((n, 2048, 3), dtype="f4"), y=np.empty((n, 8192, 3), dtype="f4"),
                idx=np.empty((n, 2048), dtype="i8"), frame=np.asarray(names, dtype=str),
                group=np.asarray(groups, dtype=str), w=np.ones((n, 2048), dtype="f4"))


def _validate(data, domain, split, local_cache):
    n, groups = COUNTS[domain][split]
    if local_cache and domain == "fluid" and split == "train":
        n = 317
    x, y, idx, w = (data[k] for k in ("x", "y", "idx", "w"))
    names, labels = data["frame"], data["group"]
    tag = f"{domain}/{split}"
    _check(names.shape == labels.shape == (n,) and names.dtype.kind == labels.dtype.kind == "U"
           and len(set(names)) == n and len(set(labels)) == groups, f"Wrong split roster: {tag}")
    _check(x.shape == (n, 2048, 3) and y.shape == (n, 8192, 3)
           and idx.shape == w.shape == (n, 2048) and idx.dtype == np.int64
           and x.dtype == y.dtype == w.dtype == np.float32, f"Invalid arrays: {tag}")
    for start in range(0, n, 32):
        s = slice(start, start + 32)
        ids, weights = idx[s], w[s]
        where = f"{tag} starting at frame {start}"
        _check(ids.min() >= 0 and ids.max() < 8192 and np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0),
               f"Out of range or repeated index: {where}")
        _check(np.isfinite(y[s]).all() and np.array_equal(x[s], np.take_along_axis(y[s], ids[..., None], 1)),
               f"Invalid input/target correspondence: {where}")
        _check(np.all((weights >= 0) & (weights <= 1)) and np.all(weights.sum(1) > 0),
               f"Invalid sparse supervision: {where}")
        obs = x[s].astype("f8")
        center = obs.mean(1, keepdims=True)
        radius = np.linalg.norm(obs - center, axis=2).max(1)
        _check(np.abs(center).max() < 1e-6 and np.abs(radius - 1).max() < 1e-6,
               f"Expected sparse-input centering and unit radius: {where}")


def _fluid_frames(root, split):
    # The Fluid22 reader pins (sequence, frame, relative bundle path), independent
    # of machine-specific absolute paths and sampling durations in the manifest.
    names, groups, paths, _ = _fluid(root, split)
    data = _empty(names, groups)
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as z:
            x, y, idx = z["input"], z["gt"], z["input_indices"]
            scale = float(z["scale"].item())
        _check(x.shape == (2048, 3) and y.shape == (8192, 3) and idx.shape == (2048,)
               and x.dtype == y.dtype == np.float32 and idx.dtype.kind in "iu"
               and 0 < scale < np.inf, f"Malformed Phys-Liquid bundle: {path}")
        # Both arrays were normalized by the sparse input at sampling time.
        # Re-normalizing either array would change the frozen coordinates.
        data["x"][i], data["y"][i], data["idx"][i] = x, y, idx
        if (i + 1) % 1000 == 0:
            print("fluid", split, i + 1, "/", len(paths), flush=True)
    return data


def _weld_frames(root, split):
    # Checks the H5, frame manifest and the requested split against the
    # repository's frozen weld5c/checksums.txt, without opening a test split.
    names, groups, path, _ = _weld(root, split)
    data = _empty(names, groups)
    if split == "train":
        policy = root / "policy.json"
        sums = (ROOT / "weld5c/checksums.txt").read_text(encoding="utf-8").splitlines()
        expected = {name: sha for sha, name in (s.split() for s in sums if s.strip())}
        _check(digest(policy) == expected["policy.json"], f"Unexpected weld policy: {policy}")
        factor = np.float32(json.loads(policy.read_text(encoding="utf-8-sig"))["fitted_anchor_factor"])
    with h5py.File(path, "r") as h:
        for start in range(0, len(names), 32):
            s = slice(start, start + 32)
            raw = h["reference"][s]
            idx = h["input_indices"][s].astype("i8")
            data["idx"][s] = idx
            if split == "train":
                # As in B2/B3, XYZ comes from the fitted surface. Only weights
                # are gathered from the dense strong/weak supervision arrays.
                obs = np.take_along_axis(raw, idx[..., None], 1)
                data["x"][s], data["y"][s], _ = normalize(obs, raw)
                weight = factor * h["weight"][s] + h["weak"][s]
                data["w"][s] = np.take_along_axis(weight, idx, 1)
            else:
                data["x"][s], data["y"][s] = h["input"][s], raw
    return data


def _local_train(domain):
    """Use only the intersection with B3's dense pairs, preserving B3 order."""
    def checked(version):
        root = ROOT / "outputs" / ("fluid24_" + version)
        path = root / "train_data" / (domain + ".npz")
        config = json.loads((root / "fit" / domain / "config.json").read_text(encoding="utf-8-sig"))
        _check(config["domain"] == domain and digest(path) == config["train_sha"], f"Stale cache: {path}")
        return np.load(path, allow_pickle=False)

    with checked("B3") as b3, checked("B2") as b2:
        data = {k: b3[k] for k in ("x", "y", "idx", "frame")}
        lookup = {name: i for i, name in enumerate(b2["frame"])}
        _check(len(lookup) == len(b2["frame"]) == COUNTS[domain]["train"][0],
               f"Invalid B2 training roster for {domain}")
        indices = np.asarray([lookup[key] for key in data["frame"]])
        _check(np.array_equal(data["x"], b2["x"][indices]), f"B2/B3 observations differ for {domain}")
        data.update(group=b2["group"][indices], w=b2["w"][indices])
    return data


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open("wb") as f:
            np.savez(f, **data)
        # Repeated preparations are deterministic. Refuse to overwrite a
        # different split, e.g. a full training archive with a smoke subset.
        if path.exists():
            _check(digest(path) == digest(tmp), f"Data changed, use a different output directory: {path}")
        else:
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(path, len(data["frame"]), "frames,", len(set(data["group"])), "groups", flush=True)


def prepare(domain: str, output: Path, fluid_root: Path = FLUID_ROOT, weld_root: Path = WELD_ROOT,
            local_cache: bool = False) -> tuple[Path, Path]:
    """Return (train.npz, val.npz) with x, y, idx, frame, group, w.

    x and y are float32 in a shared sparse-centered unit sphere. idx gathers
    x from y exactly. w is sparse [frames,2048] confidence, unit everywhere
    except the weld training split. Full train/val sizes are 6247/810 and
    650/81. Local smoke uses just 317 fluid training frames across 80 groups.
    """
    if domain not in COUNTS:
        raise ValueError(f"Unknown dataset {domain}")
    dest = Path(output) / domain
    train_path, val_path = dest / "train.npz", dest / "val.npz"
    loader = _fluid_frames if domain == "fluid" else _weld_frames
    root = Path(fluid_root if domain == "fluid" else weld_root)
    if local_cache:
        print("Local smoke data only:", domain, flush=True)
        if domain == "fluid" and not (root / "val_full_boundary_2048_8192_v1").is_dir():
            root = ROOT / "tmp/fluid6_sampling_val810"
        if domain == "weld" and not (root / "val/eval_4x.h5").is_file():
            root = ROOT / "data/weld5c_v1"
    train = _local_train(domain) if local_cache else loader(root, "train")
    _validate(train, domain, "train", local_cache)
    val = loader(root, "val")
    _validate(val, domain, "val", local_cache)
    for key in ("frame", "group"):
        overlap = set(train[key]) & set(val[key])
        _check(not overlap, f"{domain} train/val {key} overlap: {sorted(overlap)[:3]}")
    _save(train_path, train)
    _save(val_path, val)
    return train_path, val_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=(*COUNTS, "both"), default="both")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fluid-root", type=Path, default=FLUID_ROOT)
    parser.add_argument("--weld-root", type=Path, default=WELD_ROOT)
    parser.add_argument("--local-cache", action="store_true")
    args = parser.parse_args()
    for key in (COUNTS if args.domain == "both" else [args.domain]):
        prepare(key, args.output, args.fluid_root, args.weld_root, args.local_cache)
