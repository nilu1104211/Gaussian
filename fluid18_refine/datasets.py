"""Whole-frame B inputs and supervision. The training loader never opens a test split."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from compare.phys_liquid.fluid_test_common import sample_seed
from compare.phys_liquid.geometry_metrics import read_obj
from weld5c.weldset import MANIFEST, digest, normalize


# Scheme C uses the same fixed physical length for all frames. The training
# file stores raw coordinates without the normalization attributes.
WELD_L = 15.109460742456925


def _csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _checked(sample):
    x, gt, weight = (sample[k] for k in ("x", "gt", "weight"))
    if (x.shape != (2048, 3) or gt.shape != (8192, 3) or x.dtype != np.float32
            or gt.dtype != np.float32 or not np.isfinite(x).all() or not np.isfinite(gt).all()
            or weight.shape != (8192,) or not np.all((weight >= 0) & (weight <= 1))
            or not weight.any() or not 0 < sample["factor"] < np.inf
            or sample["span"].shape != (3,) or not np.isfinite(sample["span"]).all()):
        raise ValueError(f"Invalid whole-frame data for {sample['id']}")
    if "sr" in sample and (sample["sr"].shape != (8192, 3)
                           or not np.isfinite(sample["sr"]).all()
                           or not np.all((sample["radii"] > 0) & np.isfinite(sample["radii"]))):
        raise ValueError(f"Invalid curvature reference for {sample['id']}")
    return sample


def _validation(key, group, x, gt, sr, scale, center, origin, length, span, radii, seed):
    return _checked(dict(
        id=key, group=group, x=x, gt=gt, weight=np.ones(8192, dtype="f4"),
        span=span, factor=float(scale / length), offset=(center - origin) / length,
        sr=(sr.astype("f8") * scale + center - origin) / length,
        radii=np.asarray(radii, dtype="f8"), seed=seed,
    ))


def _weld_train(h, i, key, group, confidence):
    ref = h["reference"][i]
    x = ref[h["input_indices"][i]]
    # Same fitted-surface targets and confidence as the B stream of WeldTrain.
    # Raw anchors are deliberately never read.
    strong, weak = h["weight"][i], h["weak"][i]
    estimated = h["code"][i] == 1
    valid = h["strong"][i] & ~estimated & ~h["risk"][i]
    blocked = h["saturated"][i] | h["excluded_pilot"][i] | h["outside_roi"][i]
    if (np.any((strong > 0) != valid) or np.any((weak > 0) & ~estimated)
            or np.any(blocked & ((strong + weak) > 0)) or np.any((weak < 0) | (weak > 0.1))):
        raise ValueError(f"Invalid confidence masks for {key}")
    x, gt, radius = normalize(x[None], ref[None])
    # No train mesh bounds in whole_4x.h5. Use the sampled span as a proxy.
    return _checked(dict(
        id=key, group=group, x=x[0], gt=gt[0], weight=strong * np.float32(confidence) + weak,
        span=np.ptp(ref.astype("f8"), axis=0) / WELD_L, factor=float(radius[0] / WELD_L),
    ))


class _Weld(list):
    def __init__(self, split, root, limit):
        train = split == "train"
        h5 = split + ("/whole_4x.h5" if train else "/eval_4x.h5")
        checks = Path(__file__).resolve().parents[1] / "weld5c/checksums.txt"
        expected = {name: sha for sha, name in (s.split() for s in checks.read_text().splitlines() if s)}
        fingerprint = hashlib.sha256(f"weld/{split}/{limit}".encode())
        for name in (h5, "frames.csv", "policy.json"):
            sha = digest(root / name)
            if sha != expected[name]:
                raise ValueError(f"Wrong Scheme C file {root / name}")
            fingerprint.update(sha.encode())
        groups = {r["frame"]: r["group"] for r in _csv(root / "frames.csv") if r["split"] == split}
        confidence = _json(root / "policy.json")["fitted_anchor_factor"]
        with h5py.File(root / h5, "r") as h:
            keys = h["frame"].asstr()[:].tolist()
            if (h.attrs["manifest_sha256"] != MANIFEST or h.attrs["split"] != split
                    or h.attrs["protocol"] != "weld5c_v1" or len(keys) != (650 if train else 81)
                    or len(groups) != len(keys) or set(keys) != set(groups)):
                raise ValueError(f"Unexpected Scheme C {split} partition")
            if not train:
                masks = h["original_common_mask"][:].astype(bool)
                self.mask_source = "eval_4x.h5/original_common_mask"
                previous = checks.parents[1] / "compare/phys-liquid-runs/weld5c-proj-v1/validation/masks.npz"
                if previous.is_file():
                    with np.load(previous, allow_pickle=False) as archive:
                        prior = archive["mask"].astype(bool)
                        if (not np.array_equal(archive["frame"], keys) or prior.shape != masks.shape
                                or np.any(prior & ~masks) or prior.sum(axis=1).min() < 717):
                            raise ValueError(f"Incompatible validation masks: {previous}")
                        masks = prior
                    self.mask_source = "weld5c-proj-v1/validation/masks.npz"
                fingerprint.update(masks.tobytes())
            self.fingerprint = fingerprint.hexdigest()
            for i, key in enumerate(keys[:limit]):
                if train:
                    self.append(_weld_train(h, i, key, groups[key], confidence))
                    continue
                length, origin = h.attrs["L"], h.attrs["origin"]
                if length != WELD_L or h["split_group"].asstr()[i] != groups[key]:
                    raise ValueError("Inconsistent weld sequence metadata")
                spacing = np.sqrt(json.loads(h["row"][i])["area"] / 8192) / length
                self.append(_validation(
                    key, groups[key], h["input"][i], h["reference"][i], h["scr_reference"][i],
                    h["scale"][i], h["center"][i], origin, length, h["span"][i] / length,
                    spacing * np.array([4, 5, 8]), sample_seed("weld_new", int(key)),
                ))
                self[-1]["mask"] = masks[i]


class _Fluid:
    def __init__(self, split, root, limit):
        self.train = split == "train"
        folder = root / f"{split}_full_boundary_2048_8192_v1"
        config = _json(folder / "sampling_config.json")
        summary = _json(folder / "generation_summary.json")
        rows = _csv(folder / "sample_manifest.csv")
        if (config["split"] != split or not summary["complete"] or summary["failed"]
                or not summary["full_split_complete"] or len(rows) != (6247 if self.train else 810)
                or len({(r["sequence_id"], int(r["frame_id"])) for r in rows}) != len(rows)
                or any(r["split"] != split or r["status"] != "success" for r in rows)):
            raise ValueError(f"Wrong or incomplete Phys-Liquid {split} partition")
        rows.sort(key=lambda r: (r["sequence_id"], int(r["frame_id"])))
        self.frames = []
        self.calibration = {}
        fingerprint = hashlib.sha256(f"fluid/{split}/{limit}".encode())
        for name in ("sampling_config.json", "sample_manifest.csv"):
            fingerprint.update(digest(folder / name).encode())
        for r in rows[:limit]:
            group, frame = r["sequence_id"], int(r["frame_id"])
            bundle = folder / r["bundle_path"]
            mesh = folder / r["reference_mesh_path"]
            for path in (bundle, mesh):
                path.resolve().relative_to(folder.resolve())
                fingerprint.update(digest(path).encode())
            self.frames.append((group, frame, bundle, mesh))
            if group not in self.calibration:
                # Same first-frame normalization as evaluate_main_metrics.sequence_configuration.
                v, f = read_obj(mesh)
                length = float(np.linalg.norm(np.ptp(v, axis=0)))
                crosses = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
                area = np.linalg.norm(crosses, axis=1).sum() / 2
                radii = np.array([3, 5, 8]) * np.sqrt(area / 8192) / length
                self.calibration[group] = length, v.mean(0), radii
        self.fingerprint = fingerprint.hexdigest()

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        group, frame, bundle, mesh = self.frames[i]
        key = f"{group}_{frame:04d}"
        length, origin, radii = self.calibration[group]
        vertices, faces = read_obj(mesh)
        span = np.ptp(vertices[np.unique(faces)], axis=0) / length
        with np.load(bundle, allow_pickle=False) as z:
            x, gt, scale = z["input"], z["gt"], float(z["scale"])
            if not np.array_equal(gt[z["input_indices"]], x):
                raise ValueError(f"Input mismatch for {key}")
            if self.train:
                return _checked(dict(id=key, group=group, x=x, gt=gt, weight=np.ones(8192, dtype="f4"),
                                     span=span, factor=scale / length))
            return _validation(key, group, x, gt, z["scr_reference"], scale, z["center"],
                               origin, length, span, radii, sample_seed(group, frame))


def load_split(dataset: str, split: str, root: Path, limit: int | None = None):
    """Load training or validation frames from weld5c_v1 or fluid_resampling/processed."""
    if split not in ("train", "val") or dataset not in ("weld", "fluid"):
        raise ValueError(f"Unsupported dataset or split {dataset}/{split}")
    if limit is not None and limit < 1:
        raise ValueError("Expected a positive frame limit")
    return (_Weld if dataset == "weld" else _Fluid)(split, Path(root), limit)
