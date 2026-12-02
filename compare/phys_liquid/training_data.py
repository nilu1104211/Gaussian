"""Compact shared 256/1024 patches from the frozen Phys-Liquid frame pairs."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrain_common import sha256, stable_seed, write_json
from sample_train_val import read_csv, require, output_lock

SPLITS = "sequence_80_10_10_seed20261130"
FRAME_COUNTS = {"train": 6247, "val": 810}


def frame_rows(base, split, diagnostic=False):
    root = base / "processed" / f"{split}_full_boundary_2048_8192_v1"
    config = json.loads((root / "sampling_config.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "generation_summary.json").read_text(encoding="utf-8"))
    require(summary.get("complete") and summary.get("failed") == 0,
            f"Sampling is incomplete: {root}")
    require(diagnostic or summary.get("full_split_complete") is True,
            f"Diagnostic sampling cannot be used for formal training: {root}")
    require(config["split"] == split, f"Wrong sampling split: {root}")
    split_root = base / "splits" / SPLITS
    members = {name: set((split_root / f"{name}_sequences.txt").read_text(
        encoding="utf-8-sig").splitlines()) for name in ("train", "val", "test")}
    require(not (members["train"] & members["val"] or members["train"] & members["test"]
                 or members["val"] & members["test"]), "Sequence split overlap")
    expected = {(row["sequence_id"], int(row["frame_id"]))
                for row in read_csv(split_root / "frame_assignments.csv")
                if row["split"] == split and row["exclude_empty"].lower() == "false"}
    rows = read_csv(root / "sample_manifest.csv")
    keys = {(row["sequence_id"], int(row["frame_id"])) for row in rows}
    require(len(keys) == len(rows) and bool(rows), "Empty or duplicate frame manifest")
    require(keys <= expected if diagnostic else keys == expected,
            f"Frame membership differs from frozen {split} assignments")
    require(all(row["split"] == split and row["status"] == "success"
                and row["sequence_id"] in members[split] for row in rows), "Invalid manifest row")
    if not diagnostic:
        require(len(rows) == FRAME_COUNTS[split], f"Expected {FRAME_COUNTS[split]} {split} frames")
    rows.sort(key=lambda row: (row["sequence_id"], int(row["frame_id"])))
    for row in rows:
        path = (root / row["bundle_path"]).resolve()
        require(root.resolve() in path.parents and path.is_file(), f"Invalid frame bundle: {path}")
    return root, rows


def local_patches(gt, count, seed):
    """FPS centers, Euclidean KNN targets, random Input subsets of each target."""
    require(gt.shape == (8192, 3) and np.isfinite(gt).all(), "Expected 8192 finite GT points")
    require(1 <= count <= len(gt), "Invalid patches per frame")
    rng = np.random.default_rng(seed)
    centers = []
    distance = np.full(len(gt), np.inf)
    chosen = int(rng.integers(len(gt)))
    for _ in range(count):
        centers.append(chosen)
        distance = np.minimum(distance, np.square(gt.astype(np.float64) - gt[chosen]).sum(axis=1))
        chosen = int(distance.argmax())
    indices = cKDTree(gt).query(gt[centers], k=1024, workers=1)[1]
    # Native PU-CRN samples nonuniform array indices. Shuffle new patch order
    # so those indices do not inadvertently select a KNN distance/radius band.
    indices = np.stack([values[rng.permutation(1024)] for values in indices])
    target = gt[indices].copy()
    input_ids = np.stack([rng.choice(1024, 256, replace=False) for _ in centers])
    sparse = np.take_along_axis(target, input_ids[:, :, None], axis=1)
    return sparse, target, np.asarray(centers, dtype=np.int32), indices, input_ids


def prepare(base, cache, train_patches=12, val_patches=4, seed=20261130, diagnostic=False):
    base, cache = Path(base).resolve(), Path(cache).resolve()
    require(cache != base and cache not in base.parents, "Invalid patch output directory")
    for protected in (base / "Phys-Liquid", base / "splits"):
        require(cache != protected and protected not in cache.parents, "Patch output overlaps source data")
    selections = {split: frame_rows(base, split, diagnostic) for split in ("train", "val")}
    config = dict(version=1, base=str(base), train_patches=train_patches, val_patches=val_patches,
                  seed=seed, diagnostic=diagnostic, generator_sha256=sha256(__file__),
                  scipy=__import__("scipy").__version__, numpy=np.__version__, h5py=h5py.__version__,
                  protocol="FPS centers on frame GT; KNN1024; uniform random subset256; native augmentation",
                  splits={name: sha256(base / "splits" / SPLITS / name) for name in
                          ("train_sequences.txt", "val_sequences.txt", "test_sequences.txt", "frame_assignments.csv")})
    frames = {}
    for split, (root, rows) in selections.items():
        print(f"Hashing {split} frame bundles: {len(rows)}", flush=True)
        frames[split] = [dict(sequence_id=row["sequence_id"], frame_id=int(row["frame_id"]),
                              bundle_path=row["bundle_path"], sha256=sha256(root / row["bundle_path"]))
                         for row in rows]
    config["source_sha256"] = hashlib.sha256(json.dumps(frames, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    with output_lock(cache / "patches.lock"):
        manifest_file = cache / "manifest.json"
        if manifest_file.exists():
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            require(manifest["config"] == config, "Patch data/config changed; choose a new --patch-root")
            for split in ("train", "val"):
                require(sha256(cache / f"{split}.h5") == manifest[split]["sha256"], "Patch H5 hash mismatch")
            print(f"Reusing verified patches: {cache}", flush=True)
            return manifest
        manifest = dict(config=config)
        for split, patches in (("train", train_patches), ("val", val_patches)):
            root, rows = selections[split]
            path, temporary = cache / f"{split}.h5", cache / f"{split}.h5.partial"
            total = len(rows) * patches
            with h5py.File(temporary, "w") as file:
                sparse = file.create_dataset("poisson_256", (total, 256, 3), dtype="f4",
                    chunks=(1, 256, 3), compression="gzip", compression_opts=1, shuffle=True)
                dense = file.create_dataset("poisson_1024", (total, 1024, 3), dtype="f4",
                    chunks=(1, 1024, 3), compression="gzip", compression_opts=1, shuffle=True)
                centers = file.create_dataset("center_index", (len(rows), patches), dtype="i4")
                for index, row in enumerate(rows):
                    source = root / row["bundle_path"]
                    require(sha256(source) == frames[split][index]["sha256"], "Frame bundle changed")
                    with np.load(source, allow_pickle=False) as bundle:
                        gt, inp, ids = bundle["gt"], bundle["input"], bundle["input_indices"]
                        require(inp.shape == (2048, 3) and np.array_equal(inp, gt[ids]), "Invalid frame Input/GT")
                        x, y, center_ids, _, subset = local_patches(gt, patches,
                            stable_seed(seed, split, row["sequence_id"], row["frame_id"], "patches"))
                    start, end = index * patches, (index + 1) * patches
                    sparse[start:end], dense[start:end], centers[index] = x, y, center_ids
                    require(np.array_equal(sparse[start:end], np.take_along_axis(
                        dense[start:end], subset[:, :, None], axis=1)), "Patch readback/subset mismatch")
                    require(np.array_equal(dense[start:end], y), "GT patch H5 readback mismatch")
                    if (index + 1) % 100 == 0 or index + 1 == len(rows):
                        file.flush()
                        print(f"Patches {split}: {index + 1}/{len(rows)} frames, {end}/{total} patches", flush=True)
                file.attrs["split"] = split
                file.attrs["patches_per_frame"] = patches
                file.attrs["source_sha256"] = config["source_sha256"]
            temporary.replace(path)
            manifest[split] = dict(file=path.name, sha256=sha256(path), frames=frames[split],
                                    patches_per_frame=patches, patch_count=total, bytes=path.stat().st_size)
        write_json(manifest_file, manifest)
        return manifest


class FluidDataset:
    """Native training augmentation and fixed, unaugmented validation patches."""
    def __init__(self, cache, manifest, split, adapter, limit=None):
        from native_training_adapter import PublisherDataset
        self.path = Path(cache) / f"{split}.h5"
        self.info, self.split, self.epoch = manifest[split], split, 1
        self.count = min(limit, self.info["patch_count"]) if limit else self.info["patch_count"]
        self.file = None
        self.native = (PublisherDataset(self.path, adapter.dataset_adapter,
                                       adapter.config["model_seed"], limit, cache_root=False)
                       if split == "train" else None)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        import torch
        if self.native is not None:
            self.native.epoch = self.epoch
            result = self.native[index]
        else:
            if self.file is None:
                self.file = h5py.File(self.path, "r")
            points, gt = self.file["poisson_256"][index], self.file["poisson_1024"][index]
            center = points.mean(axis=0, keepdims=True)
            radius = float(np.linalg.norm(points - center, axis=1).max())
            require(np.isfinite(radius) and radius > 0, "Degenerate validation patch")
            result = dict(input=torch.from_numpy((points - center) / radius),
                          gt=torch.from_numpy((gt - center) / radius), radius=torch.tensor(1.0))
        result["frame_index"] = index // self.info["patches_per_frame"]
        return result

    def close(self):
        if self.native is not None:
            self.native.close()
        if self.file is not None:
            self.file.close()
            self.file = None


def aggregate_validation(scores, info):
    per_sequence = defaultdict(list)
    for frame, values in scores.items():
        per_sequence[info["frames"][frame]["sequence_id"]].append(float(np.mean(values)))
    require(bool(per_sequence), "No validation scores")
    return float(np.mean([np.mean(values) for values in per_sequence.values()]))
