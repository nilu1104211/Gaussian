"""Full repaired-surface spans for the 650 frozen weld training frames only."""
import argparse
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np

from fluid18_refine.datasets import WELD_L
from fluid19.data19 import _source

TABLE = Path(__file__).with_name("train_spans.csv")
SPAN_SHA = "cb4cff7157937752d5b505b25acc3c7670efe4ae8e050c5ccdca1b44bbaa935d"
ROOT = TABLE.resolve().parents[1]
DATA = ROOT / "data/weld5c_v1"
SURFACES = ROOT / "compare/phys-liquid-runs/weld5-v2-mechanism/free_surface/stabilized/surface"


def _verified_table():
    raw = TABLE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SPAN_SHA:
        raise ValueError(f"Incorrect weld training span table: {TABLE}")
    return raw


def apply_spans(rows):
    """Replace only the weld training targets, in original roster order."""
    labels = list(csv.DictReader(_verified_table().decode("ascii").splitlines()))
    if (not 0 < len(rows) <= len(labels) or len(labels) != 650
            or any(r["id"] != label["frame"] or "sr" in r or "mask" in r
                   or r.get("split", "train") != "train" for r, label in zip(rows, labels))):
        raise ValueError("Expected weld training rows in the original frame order")
    spans = np.array([[r[k] for k in ("x", "y", "z")] for r in labels], dtype=np.float64) / WELD_L
    for row, span in zip(rows, spans):
        row["span"] = span.copy()
    return rows


def build_table():
    """Local export. The training server uses just the versioned CSV."""
    path, frames, checks = _source(DATA, "train")
    manifest = DATA / "stabilized_surfaces.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != checks[manifest.name]:
        raise ValueError("Unexpected stabilized surface manifest")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        roster = set(frames)
        surfaces = {r["frame"]: r for r in csv.DictReader(stream) if r["frame"] in roster}
    lines = ["frame,x,y,z"]
    with h5py.File(path) as h:
        if h.attrs["split"] != "train" or h["frame"].asstr()[:].tolist() != frames:
            raise ValueError("Weld training frame order changed")
        refs, indices = h["reference"][:], h["surface_indices"][:]
    for key, ref, ids in zip(frames, refs, indices):
        raw = (SURFACES / (key + ".ply")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != surfaces[key]["sha256"]:
            raise ValueError(f"Unexpected repaired surface for {key}")
        # These hash-pinned PLYs store XYZ float32 vertices without faces.
        xyz = np.frombuffer(raw.split(b"end_header\n", 1)[1], "<f4").reshape(-1, 3)
        if (len(xyz) != int(surfaces[key]["n"]) or not np.isfinite(xyz).all()
                or ids.min() < 0 or ids.max() >= len(xyz) or not np.array_equal(xyz[ids], ref)):
            raise ValueError(f"Training reference and repaired surface differ at {key}")
        span = np.ptp(xyz.astype(np.float64), axis=0)
        if (span <= 0).any():
            raise ValueError(f"Degenerate repaired surface for {key}")
        lines.append(key + "," + ",".join(format(x, ".17g") for x in span))
    return ("\n".join(lines) + "\n").encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the pinned CSV from local training assets")
    args = parser.parse_args()
    data = build_table()
    if hashlib.sha256(data).hexdigest() != SPAN_SHA:
        raise ValueError("Rebuilt weld training spans do not match the pinned training targets")
    if args.write:
        TABLE.write_bytes(data)
    if data != _verified_table():
        raise ValueError("Stored spans differ from the reconstructed training labels")
    print("Verified all 650 full-surface training spans", SPAN_SHA)
