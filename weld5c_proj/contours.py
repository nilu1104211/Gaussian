"""Build training-only E2 labels locally. Training calls load_contours(data) on the server."""
import argparse
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, distance_transform_edt


ROOT = Path(__file__).resolve().parents[1]
SURFACE = ROOT / "compare/phys-liquid-runs/weld5-v2-mechanism/free_surface/stabilized"
WAVE = ROOT / "compare/phys-liquid-reports/20261217/fluid14/gmaw_wave_v1/maps"
FILE = Path("train/contours_v1.h5")
VERSION = "weld5c_contours_v1"
CONTENT_SHA256 = "f4fea3c674841b90532d76e91f795307e382e0c4e61d3c3438c484cdc3ba04ac"
FIELDS = ("frame", "family", "surface_sha256", "mask_sha256", "mask_bits", "edge_confidence")
SIDE = 512


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(condition, reason):
    if not condition:
        raise ValueError(f"Invalid {VERSION}: {reason}")


def _training(data):
    """Check the frozen training partition without opening validation or test samples."""
    entries = (ROOT / "weld5c/checksums.txt").read_text().splitlines()
    expected = {rel: digest for digest, rel in (line.split() for line in entries)}
    for rel in ("frames.csv", "train.txt", "stabilized_surfaces.csv", "train/whole_4x.h5"):
        _check(_sha(data / rel) == expected[rel], rel)
    with (data / "frames.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    frames = [r["frame"] for r in rows]
    _check(len(set(frames)) == len(frames) == 650, "training frame count")
    _check(frames == (data / "train.txt").read_text().splitlines(), "training list")
    with h5py.File(data / "train/whole_4x.h5", "r") as h:
        _check(h.attrs["split"] == "train" and h.attrs["protocol"] == "weld5c_v1", "whole protocol")
        _check(h.attrs["manifest_sha256"] == expected["frames.csv"], "whole manifest")
        _check(h["frame"].asstr()[:].tolist() == frames, "whole frame order")
    return rows, expected["frames.csv"]


def _labels(x, y, distance, excluded):
    # The outer edge is independent of the stereo strong/risk mask. Never supervise crop edges.
    raw = np.zeros((SIDE, SIDE), bool)
    raw[y, x] = True
    _check(raw.sum() == len(x), "repeated image coordinates")
    mask = binary_fill_holes(raw)
    edge = mask & ~binary_erosion(mask)
    valid = ~excluded & np.isfinite(distance) & (distance >= 0) & (distance <= 30)
    valid &= (x > 0) & (x < SIDE - 1) & (y > 0) & (y < SIDE - 1)
    # Keep the source float16 convention used by the frozen support probe.
    confidence = np.zeros(raw.shape, "<f2")
    confidence[y[valid], x[valid]] = np.exp(-distance[valid] / 12.0)
    return np.packbits(mask, axis=1), confidence[edge]


def _build(data, rows):
    with (data / "stabilized_surfaces.csv").open(encoding="utf-8-sig") as f:
        surfaces = {r["frame"]: r["sha256"] for r in csv.DictReader(f)}
    with h5py.File(data / "train/whole_4x.h5", "r") as h:
        sites, pixels, reference = (h[name][:] for name in ("surface_indices", "pixels", "reference"))
        support = h["trusted_distance"][:]
        blocked = h["excluded_pilot"][:] | h["outside_roi"][:] | h["saturated"][:]
    masks, weights, hashes = [], [], []
    gap = 0.0
    for i, row in enumerate(rows):
        key = row["frame"]
        b = (SURFACE / "surface" / (key + ".ply")).read_bytes()
        _check(hashlib.sha256(b).hexdigest() == surfaces[key], f"surface {key}")
        xyz = np.frombuffer(b.split(b"end_header\n", 1)[1], "<f4").reshape(-1, 3).astype("f8")
        with np.load(SURFACE / "maps" / (key + ".npz")) as s, np.load(WAVE / (key + ".npz")) as w:
            x, y = w["x"].astype(int), w["y"].astype(int)
            _check(np.array_equal(x, s["x"]) and np.array_equal(y, s["y"]), f"map order {key}")
            distance = w["trusted_distance"]
            excluded = w["excluded_pilot"] | w["outside_roi"] | w["saturated"]
        xy = np.column_stack((x, y))
        _check(xy.min() >= 0 and xy.max() < SIDE, f"image coordinates {key}")
        idx = sites[i]
        _check(np.array_equal(xy[idx], pixels[i]) and np.array_equal(xyz[idx], reference[i]), f"sites {key}")
        _check(np.array_equal(distance[idx], support[i]) and np.array_equal(excluded[idx], blocked[i]),
               f"support {key}")
        uv = xyz[:, :2] * 10357 / xyz[:, 2:] + [-1172.8, 108.3695]
        error = np.abs(uv - xy).max()
        _check(error < 0.001, f"projection {key}")
        gap = max(gap, error)
        bits, edge = _labels(x, y, distance, excluded)
        masks.append(bits)
        hashes.append(hashlib.sha256(bits).hexdigest())
        weights.append(edge)
    print(f"Training contours: {len(rows)} frames, maximum projection error {gap:.8f} px")
    return dict(
        frame=np.array([r["frame"] for r in rows], "S4"),
        family=np.array([r["family"] for r in rows], "S16"),
        surface_sha256=np.array([surfaces[r["frame"]] for r in rows], "S64"),
        mask_sha256=np.array(hashes, "S64"),
        mask_bits=np.stack(masks),
        edge_confidence=np.concatenate(weights),
    )


def _digest(arrays):
    # Hash portable logical values. HDF5 headers and gzip versions may differ between machines.
    h = hashlib.sha256(VERSION.encode())
    for name in FIELDS:
        a = arrays[name]
        h.update(f"{name}:{a.shape}:{a.dtype.str}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _read(data, rows, manifest):
    with h5py.File(data / FILE, "r") as h:
        _check(h.attrs["protocol"] == VERSION and h.attrs["split"] == "train", "protocol")
        _check(h.attrs["manifest_sha256"] == manifest, "manifest")
        _check(h.attrs["content_sha256"] == CONTENT_SHA256, "content version")
        arrays = {name: h[name][:] for name in FIELDS}
    _check(arrays["frame"].astype(str).tolist() == [r["frame"] for r in rows], "frame order")
    _check(_digest(arrays) == CONTENT_SHA256, "payload checksum")
    return arrays


def export(data):
    rows, manifest = _training(data)
    path = data / FILE
    if not path.exists():
        arrays = _build(data, rows)
        digest = _digest(arrays)
        _check(digest == CONTENT_SHA256, f"unexpected export {digest}")
        with h5py.File(path, "x") as h:
            h.attrs.update(protocol=VERSION, split="train", manifest_sha256=manifest, content_sha256=digest)
            for name, a in arrays.items():
                h.create_dataset(name, data=a, compression="gzip", shuffle=True)
    arrays = _read(data, rows, manifest)
    weights = arrays["edge_confidence"]
    print(f"Eligible contour pixels {np.count_nonzero(weights)}/{len(weights)}")
    print(f"{path}  {path.stat().st_size} bytes  SHA256 {_sha(path)}")


def _maps(mask, weights):
    edge = mask & ~binary_erosion(mask)
    n = int(edge.sum())
    source = np.zeros(mask.shape, np.float32)
    source[edge] = weights[:n]
    exterior, nearest = distance_transform_edt(~mask, return_indices=True)
    # Pad for interior distances when a camera crop touches the edge of the image.
    interior = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    sdf = np.where(mask, 0.5 - interior, exterior - 0.5)
    confidence = source[tuple(nearest)]
    confidence[mask] = 0
    return sdf.astype(np.float32), confidence, n


def verify_contours(data: Path):
    """Check the training partition and E2 labels without allocating distance fields."""
    data = Path(data)
    _read(data, *_training(data))
    print(f"Verified {VERSION}: 650 training frames, content SHA256 {CONTENT_SHA256}", flush=True)


def load_contours(data: Path):
    """Return signed distance (px) and exterior confidence as float32 [whole_row, v, u]."""
    data = Path(data)
    arrays = _read(data, *_training(data))
    weights = arrays["edge_confidence"]
    sdf = np.empty((len(arrays["frame"]), SIDE, SIDE), np.float32)
    confidence = np.empty_like(sdf)
    start = 0
    for i, bits in enumerate(arrays["mask_bits"]):
        sdf[i], confidence[i], n = _maps(np.unpackbits(bits, axis=1).astype(bool), weights[start:])
        start += n
    _check(start == len(weights), "contour lengths")
    return sdf, confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/weld5c_v1")
    export(parser.parse_args().data)
