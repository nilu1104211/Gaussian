"""Phys-Liquid test-only iterator for the frozen 732-frame benchmark."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from compare.phys_liquid.fluid_test_common import sample_seed, sha
from compare.phys_liquid.geometry_metrics import read_obj
from fluid18_refine.datasets import _csv, _validation


# Same immutable test manifest used by the archived fluid baselines.
_MANIFEST = "283d560f691881bf06229c371b3dc7fab3bd12e4c1db58737f4376d16552e84b"


def load_test(root: Path):
    """Yield full frames in sequence order, calibrated with each first mesh."""
    folder = (Path(root) / "test_full_boundary_2048_8192_v1").resolve()
    manifest = folder / "sample_manifest.csv"
    if sha(manifest) != _MANIFEST:
        raise ValueError(f"Unexpected Phys-Liquid test manifest: {manifest}")
    rows = _csv(manifest)
    rows.sort(key=lambda r: (r["sequence_id"], int(r["frame_id"])))
    keys = [(r["sequence_id"], int(r["frame_id"])) for r in rows]
    if (len(keys) != 732 or len(set(keys)) != 732 or len({s for s, _ in keys}) != 10
            or any(r["split"] != "test" or r["status"] != "success" for r in rows)):
        raise ValueError("Expected all 732 test frames from 10 Phys-Liquid sequences")

    previous = None
    for (group, frame), row in zip(keys, rows):
        key = f"{group}_{frame:04d}"
        bundle = (folder / row["bundle_path"]).resolve()
        mesh = (folder / row["reference_mesh_path"]).resolve()
        for path in (bundle, mesh):
            path.relative_to(folder)
        vertices, faces = read_obj(mesh)
        if previous != group:
            # Follow evaluate_main_metrics.sequence_configuration exactly.
            length = float(np.linalg.norm(np.ptp(vertices, axis=0)))
            origin = vertices.mean(axis=0)
            a, b, c = vertices[faces.T]
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
            radii = np.array([3, 5, 8]) * np.sqrt(area / 8192) / length
            previous = group
        span = np.ptp(vertices[np.unique(faces)], axis=0) / length
        with np.load(bundle, allow_pickle=False) as z:
            x, gt, ids = z["input"], z["gt"], z["input_indices"]
            center, scale, sr = z["center"], float(z["scale"]), z["scr_reference"]
        if (ids.shape != (2048,) or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= 8192
                or len(np.unique(ids)) != 2048 or not np.array_equal(x, gt[ids])
                or center.shape != (3,) or not np.isfinite(center).all() or sr.shape != (8192, 3)):
            raise ValueError(f"Invalid Phys-Liquid test pair: {key}")
        yield _validation(key, group, x, gt, sr, scale, center, origin, length, span,
                          radii, sample_seed(group, frame))
