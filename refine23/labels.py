"""Training-only reference boxes in the input coordinate system."""
import argparse
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np

from fluid18_refine.datasets import WELD_L, _checked, read_obj
from fluid19.common import digest, read
from fluid19.data19 import _source, read_frames
from fluid19.refinement import weld_rows
from refine22.data import B_SHA, PREVIOUS, load_data as load_previous
from refine22.spans import DATA, SURFACES
from weld5c.weldset import normalize

TABLE = Path(__file__).with_name("train_bounds.csv")
BOUNDS_SHA = "28abe48ab0e8461d48866bb2e8bc39c510c976846513f84fef89aa174f62354a"
COLUMNS = ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax")


def build_table():
    """Rebuild from local train-only PLYs. No raw surfaces are needed on the server."""
    path, frames, checks = _source(DATA, "train")
    manifest = DATA/"stabilized_surfaces.csv"
    if digest(manifest) != checks[manifest.name]:
        raise ValueError("Unexpected stabilized surface manifest")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        roster = set(frames)
        surfaces = {r["frame"]: r for r in csv.DictReader(stream) if r["frame"] in roster}
    with h5py.File(path) as h:
        if h.attrs["split"] != "train" or h["frame"].asstr()[:].tolist() != frames:
            raise ValueError("Weld training roster changed")
        refs, indices = h["reference"][:], h["surface_indices"][:]
    lines = [",".join(("frame", *COLUMNS))]
    for key, ref, ids in zip(frames, refs, indices):
        raw = (SURFACES/(key+".ply")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != surfaces[key]["sha256"]:
            raise ValueError(f"Unexpected repaired surface for {key}")
        v = np.frombuffer(raw.split(b"end_header\n", 1)[1], "<f4").reshape(-1, 3)
        if (len(v) != int(surfaces[key]["n"]) or not np.isfinite(v).all()
                or ids.min() < 0 or ids.max() >= len(v) or not np.array_equal(v[ids], ref)):
            raise ValueError(f"Repaired surface and training reference differ at {key}")
        bounds = np.concatenate((v.min(0), v.max(0)))
        if (bounds[:3] >= bounds[3:]).any():
            raise ValueError(f"Degenerate repaired surface at {key}")
        lines.append(key + "," + ",".join(format(x, ".17g") for x in bounds))
    return ("\n".join(lines) + "\n").encode("ascii")


def _weld_boxes(frames):
    raw = TABLE.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != BOUNDS_SHA:
        raise ValueError("Unexpected weld training bounds table")
    labels = list(csv.DictReader(raw.decode("ascii").splitlines()))
    if len(labels) != 650 or [r["frame"] for r in labels] != frames:
        raise ValueError("Training boundary labels and frame order disagree")
    return np.array([[r[k] for k in COLUMNS] for r in labels], dtype="f8").reshape(-1, 2, 3)


def weld_train(root, limit=None):
    # read_frames gathers the observed subset from reference using input_indices.
    x, gt, frames = read_frames(root, "train")
    boxes = _weld_boxes(frames)[:limit]
    x, gt = x[:limit], gt[:limit]
    center = x.mean(1, keepdims=True, dtype=np.float64)
    x, gt, radius = normalize(x, gt)
    bounds = (boxes-center)/radius[:, None, None]
    span = (boxes[:, 1]-boxes[:, 0])/WELD_L
    return [dict(id=key, x=x[i], gt=gt[i], factor=float(radius[i]/WELD_L),
                 span=span[i], bounds=bounds[i]) for i,key in enumerate(frames[:limit])]


def fluid_row(group, number, bundle, mesh, length):
    """Read each mesh and bundle once, including only the vertices used by faces."""
    key = f"{group}_{number:04d}"
    vertices, faces = read_obj(mesh)
    used = vertices[np.unique(faces)]
    box = np.stack([used.min(0), used.max(0)])
    with np.load(bundle, allow_pickle=False) as z:
        x, gt = z["input"], z["gt"]
        center, scale = z["center"].astype("f8"), float(z["scale"])
        if (not np.array_equal(gt[z["input_indices"]], x) or center.shape != (3,)
                or not np.isfinite(center).all() or not 0 < scale < np.inf):
            raise ValueError(f"Bad training input or normalization for {key}")
    return _checked(dict(id=key, group=group, x=x, gt=gt, weight=np.ones(8192, dtype="f4"),
                         span=(box[1]-box[0])/length, factor=scale/length, bounds=(box-center)/scale))


class _FluidTrain:
    def __init__(self, train):
        if not train.train:
            raise ValueError("Boundary supervision is only for training")
        self.frames = train.frames
        self.calibration = train.calibration
        self.fingerprint = train.fingerprint

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        group, number, bundle, mesh = self.frames[i]
        return fluid_row(group, number, bundle, mesh, self.calibration[group][0])


def load_data(domain, root, check):
    """Use the same partition and validation loader as refine22; only train receives bounds."""
    root = Path(root)
    if domain == "fluid":
        train, val, splits = load_previous(domain, root, check)
        return _FluidTrain(train), val, splits
    if domain != "weld":
        raise ValueError(f"Unknown domain {domain}")
    train = weld_train(root, 8 if check else None)
    val = weld_rows(root, "val", 2 if check else None)
    if len({r["id"] for r in train + val}) != len(train) + len(val):
        raise ValueError("Duplicate weld training or validation frames")
    splits = dict(train=digest(root/"train/whole_4x.h5"), val=digest(root/"val/eval_4x.h5"))
    previous = read(PREVIOUS[domain]/"refine/config.json")
    if (previous["dataset"] != domain or previous["smoke"] or previous["backbone_sha256"] != B_SHA[domain]
            or splits != previous["splits"]):
        raise ValueError("Unexpected weld partition or frozen backbone")
    return train, val, splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the pinned training bounds locally")
    args = parser.parse_args()
    data = build_table()
    if hashlib.sha256(data).hexdigest() != BOUNDS_SHA:
        raise ValueError("Rebuilt table differs from the pinned training targets")
    if args.write:
        TABLE.write_bytes(data)
    if TABLE.read_bytes().replace(b"\r\n", b"\n") != data:
        raise ValueError("Stored training bounds differ from the original repaired surfaces")
    print("Verified all 650 weld training boxes", BOUNDS_SHA)
