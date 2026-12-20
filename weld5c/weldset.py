"""Scheme C, immutable frame split and two balanced training streams. All training tensors are resident in CPU memory."""
from pathlib import Path
import hashlib
import json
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
            raise ValueError(f"Wrong or incomplete weld5c_v1 file: {rel}")
    print("Verified scheme C: 650 train / 81 val / 82 test", flush=True)


def normalize(x, y):
    center = x.mean(1, keepdims=True, dtype=np.float64)
    radius = np.linalg.norm(x - center, axis=2).max(1)
    if not np.all(np.isfinite(radius) & (radius > 0)):
        raise ValueError("Degenerate input")
    norm = lambda a: ((a - center) / radius[:, None, None]).astype("f4")
    return norm(x), norm(y), radius


class Balanced:
    """Interleave the two streams. Each advances through shuffled cycles across restarts."""

    def __init__(self, data, seed=42):
        self.sizes = data.sizes
        self.half = min(2581, *self.sizes)
        self.seed, self.epoch = seed, 1

    def __len__(self):
        return self.half * 2

    def stream(self, i):
        n = self.sizes[i]
        cycle, pos = divmod((self.epoch - 1) * self.half, n)

        def perm(k):
            return np.random.default_rng([self.seed, i, k]).permutation(n)

        ids = perm(cycle)[pos : pos + self.half]
        if len(ids) < self.half:
            ids = np.r_[ids, perm(cycle + 1)[: self.half - len(ids)]]
        return ids + (self.sizes[0] if i else 0)

    def __iter__(self):
        order = np.column_stack((self.stream(0), self.stream(1))).reshape(-1, 2)
        rng = np.random.default_rng([self.seed, self.epoch, 102])
        # Shuffle pairs, not individual indices, so even a short smoke batch is balanced.
        rng.shuffle(order)
        return iter(order.ravel().tolist())


def check(h):
    if (
        h.attrs["manifest_sha256"] != MANIFEST
        or h.attrs["split"] != "train"
        or h.attrs["protocol"] != "weld5c_v1"
    ):
        raise ValueError("Unexpected training partition or version")


class WeldTrain:
    def __init__(self, root, model, limit=None):
        import torch

        self.model = model
        with h5py.File(root / "train/whole_4x.h5") as h:
            check(h)
            if len(h["frame"]) != 650:
                raise ValueError("Expected 650 training frames")
            ref = h["reference"][:]
            anchor = h["weight"][:]
            weak = h["weak"][:]
            est = h["code"][:] == 1
            valid = h["strong"][:].astype(bool) & ~est & ~h["risk"][:].astype(bool)
            blocked = np.logical_or.reduce(
                [h[k][:].astype(bool) for k in ("saturated", "excluded_pilot", "outside_roi")]
            )
            if (
                np.any((anchor > 0) != valid)
                or np.any((weak > 0) & ~est)
                or np.any(blocked & ((anchor + weak) > 0))
                or not np.all((weak >= 0) & (weak <= 0.1))
            ):
                raise ValueError("Invalid strong or weak supervision mask")
            if model == "PSCU":
                x = np.take_along_axis(ref[:limit], h["input_indices"][:limit][..., None], axis=1)
                # One-sided query. Never let unavailable raw coordinates enter a nearest-neighbour search.
                y = np.where(valid[:limit, ..., None], h["anchor_xyz"][:limit], ref[:limit])
                w = anchor[:limit] + weak[:limit]
                self.sizes = None
        if model != "PSCU":
            factor = json.loads((root / "policy.json").read_text())["fitted_anchor_factor"]
            with h5py.File(root / "train/local_4x.h5") as f:
                check(f)
                if len(f["frame"]) != 5162 or len(f["whole_row"]) != 5200:
                    raise ValueError("Incomplete streams")
                n = None if limit is None else limit // 2
                raw = f["poisson_1024"][:n]
                fr = f["whole_row"][:n][:, None]
                ix = f["patch_indices"][:n]
                surface = ref[fr, ix]
                weight = (anchor * factor + weak)[fr, ix]
                self.sizes = (len(raw), len(surface))
                y = np.concatenate((raw, surface))
                w = np.concatenate((np.ones(raw.shape[:2], "f4"), weight))
                inputs = np.concatenate((f["input_indices"][:n], f["patch_input_indices"][:n]))
                x = np.take_along_axis(y, inputs[..., None], axis=1)
        if not (np.isfinite(w).all() and np.all((w >= 0) & (w <= 1)) and (w.sum(1) > 0).all()):
            raise ValueError("Missing or invalid training weights")
        x, y, self.scale = normalize(x, y)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("Nonfinite sample")
        self.x, self.y, self.weight = map(torch.from_numpy, (x, y, w.astype("f4")))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        import torch

        q = torch.randn(4)
        w, x, y, z = q / q.norm()
        rot = torch.tensor(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        target = self.y[i] @ rot
        points = self.x[i] @ rot
        if self.model == "PUFM":
            points = target[torch.randperm(len(target))[:256]]
        return dict(input=points, gt=target, weight=self.weight[i], patch_index=i)


def geometry(data, seed):
    """Estimate 3h from input geometry. Fit targets only at supported training locations."""
    import torch
    from geometry_metrics import curvature

    rng = np.random.default_rng(seed)
    n = len(data)
    indices = np.full((n, 32), -1, np.int64)
    radius = np.empty(n, np.float32)
    values = []
    # A single training-only physical length unit for curvature across patches.
    length = float(np.median(data.scale))
    sample = set(np.linspace(0, n - 1, min(n, 512), dtype=int))
    for i, points in enumerate(data.y.numpy()):
        q = points.astype(np.float64)
        tree = cKDTree(q)
        # Expected area per point = pi * d8^2 / 8 on a locally flat surface.
        d8 = tree.query(q[::8], k=9)[0][:, -1]
        r = 3 * np.sqrt(np.pi / 8) * np.median(d8)
        if not np.isfinite(r) or r <= 0:
            raise ValueError(f"Cannot estimate local spacing for patch {i}")
        radius[i] = r
        eligible = np.flatnonzero(data.weight[i].numpy() > 0)
        pool = rng.choice(eligible, min(128, len(eligible)), replace=False)
        tree = cKDTree(q[eligible])
        neighbors = tree.query_ball_point(q[pool], r, return_length=True)
        ids = pool[(neighbors >= 12) & (neighbors <= 128)][:32]
        indices[i, : len(ids)] = ids
        if i in sample and len(ids):
            k = curvature(q[eligible], q[ids], r)[0]
            values.extend(k[np.isfinite(k)] * length / data.scale[i])
    if not values:
        raise ValueError("No usable training-only L3 anchors")
    quantiles = np.quantile(values, [0.2, 0.8]).tolist()
    print("L3 anchors", int((indices >= 0).sum()), "q20/q80", quantiles, flush=True)
    return dict(
        indices=torch.from_numpy(indices),
        radius=torch.from_numpy(radius),
        inv_metric_radius=torch.tensor(length / (radius * data.scale), dtype=torch.float32),
        quantiles=quantiles,
    )
