"""Frozen weld_split_811_v2 only. All training tensors are resident in CPU memory."""
from pathlib import Path
import hashlib
import h5py
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
BATCH = {"PU-CRN": 64, "B": 64, "PointPAD": 32, "PSCU": 16, "PUFM": 64}
MANIFEST = "ae996cd2c615056251b9a62da25ee0c7becc8412b37c0560ab3d34fcafff75b1"


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def verify(root):
    for line in Path(__file__).with_name("checksums.txt").read_text().splitlines():
        key, rel = line.split()
        if digest(root / rel) != key:
            raise ValueError(f"Wrong or incomplete weld_split_811_v2 file: {rel}")
    print("Verified v2: 650 train / 81 val / 82 test", flush=True)


def normalize(x, y):
    center = x.mean(1, keepdims=True, dtype=np.float64)
    radius = np.linalg.norm(x - center, axis=2).max(1)
    if not np.all(np.isfinite(radius) & (radius > 0)):
        raise ValueError("Degenerate input")
    norm = lambda a: ((a - center) / radius[:, None, None]).astype("f4")
    return norm(x), norm(y), radius


class WeldTrain:
    def __init__(self, root, model, limit=None):
        import torch
        self.model = model
        whole = model == "PSCU"
        with h5py.File(root / "train" / ("whole_4x.h5" if whole else "local_4x.h5")) as f:
            if f.attrs["manifest_sha256"] != MANIFEST or f.attrs["split"] != "train":
                raise ValueError("Wrong split")
            if len(f["frame"]) != (650 if whole else 5162):
                raise ValueError("Unexpected training sample count")
            if whole:
                x = f["input"][:limit]
                y = f["anchor_xyz"][:limit]
                w = f["weight"][:limit]
                good = f["strong"][:limit].astype(bool) & (w > 0) & np.isfinite(y).all(2)
                for field in ("risk", "outside_roi", "excluded_pilot"):
                    good &= ~f[field][:limit].astype(bool)
                good &= f["code"][:limit] != 1
                if not good.any(1).all():
                    raise ValueError("Missing valid stereo supervision")
                # Only anchors query predictions, so placeholders cannot attract predictions.
                y[~good] = 0
                self.weight = torch.from_numpy(np.where(good, w, 0).astype("f4"))
            else:
                x, y = f["poisson_256"][:limit], f["poisson_1024"][:limit]
            x, y, self.scale = normalize(x, y)
            if whole:
                y[~good] = 0
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError("Nonfinite sample")
            self.x, self.y = torch.from_numpy(x), torch.from_numpy(y)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        import torch
        # Rigid augmentation keeps L3 radii, anchor indices and stereo masks aligned.
        q = torch.randn(4)
        w, x, y, z = q / q.norm()
        rot = torch.tensor([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        target = self.y[i] @ rot
        points = self.x[i] @ rot
        if self.model == "PUFM":
            points = target[torch.randperm(len(target))[:256]]
        item = dict(input=points, gt=target, radius=torch.tensor(1.), patch_index=i)
        if self.model == "PSCU":
            item["weight"] = self.weight[i]
        return item


def geometry(data, seed):
    """L3 on irregular stereo patches. Estimate h from local surface density."""
    import torch
    from geometry_metrics import curvature
    rng = np.random.default_rng(seed)
    n = len(data)
    indices = np.full((n, 32), -1, np.int64)
    radius = np.empty(n, np.float32)
    values = []
    # A single training-only physical length unit for curvature across patches.
    length = float(np.median(data.scale))
    sample = set(np.linspace(0, n-1, min(n, 512), dtype=int))
    for i, points in enumerate(data.y.numpy()):
        q = points.astype(np.float64)
        tree = cKDTree(q)
        # Expected area per point = pi * d8^2 / 8 on a locally flat surface.
        d8 = tree.query(q[::8], k=9)[0][:, -1]
        r = 3 * np.sqrt(np.pi / 8) * np.median(d8)
        if not np.isfinite(r) or r <= 0:
            raise ValueError(f"Cannot estimate local spacing for patch {i}")
        radius[i] = r
        pool = rng.choice(len(q), 128, replace=False)
        neighbors = tree.query_ball_point(q[pool], r, return_length=True)
        ids = pool[(neighbors >= 12) & (neighbors <= 128)][:32]
        indices[i, :len(ids)] = ids
        if i in sample and len(ids):
            k = curvature(q, q[ids], r)[0]
            values.extend(k[np.isfinite(k)] * length / data.scale[i])
    if not values:
        raise ValueError("No usable training-only L3 anchors")
    quantiles = np.quantile(values, [.2, .8]).tolist()
    print("L3 anchors", int((indices >= 0).sum()), "q20/q80", quantiles, flush=True)
    return dict(indices=torch.from_numpy(indices), radius=torch.from_numpy(radius),
                inv_metric_radius=torch.tensor(length / (radius * data.scale), dtype=torch.float32),
                quantiles=quantiles)
