"""E2 training only: inverse patch transform and one-sided, confidence-weighted silhouette loss."""
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from weldset import WeldTrain


class ProjectionTrain(WeldTrain):
    """Keep WeldTrain's samples, normalization, indexing and random draw order intact."""

    def __init__(self, data: Path, model: str = "B", limit=None):
        if model != "B":
            raise ValueError("E2 uses the B training streams")
        super().__init__(data, model, limit)
        raw, surface = self.sizes
        with h5py.File(data / "train/whole_4x.h5") as h, h5py.File(data / "train/local_4x.h5") as f:
            frame_rows = {k: i for i, k in enumerate(h["frame"][:])}
            rows = [frame_rows[k] for k in f["frame"][:raw]]
            fr = f["whole_row"][:surface].astype(np.int64)
            self.whole_row = torch.from_numpy(np.concatenate((rows, fr)).astype(np.int64))
            # The center belongs to the 256 actual inputs, including on short smoke runs.
            points = f["poisson_1024"][:raw][np.arange(raw)[:, None], f["input_indices"][:raw]]
            ix = np.take_along_axis(f["patch_indices"][:surface], f["patch_input_indices"][:surface], axis=1)
            fitted = h["reference"][: fr.max() + 1][fr[:, None], ix]
        inputs = np.concatenate((points, fitted))
        center = inputs.mean(1, keepdims=True, dtype=np.float64)
        if not np.array_equal(((inputs - center) / self.scale[:, None, None]).astype("f4"), self.x.numpy()):
            raise ValueError("Projection metadata and WeldTrain inputs disagree")
        self.center = torch.from_numpy(center[:, 0])
        self.radius = torch.from_numpy(self.scale)

    def __getitem__(self, i):
        # Same quaternion and right multiplication as WeldTrain. Drawing a second
        # quaternion to reconstruct a rotation would also change subsequent batches.
        q = torch.randn(4)
        w, x, y, z = q / q.norm()
        rot = torch.tensor(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        return dict(
            input=self.x[i] @ rot,
            gt=self.y[i] @ rot,
            weight=self.weight[i],
            patch_index=i,
            is_surface=i >= self.sizes[0],
            whole_row=self.whole_row[i],
            center=self.center[i],
            radius=self.radius[i],
            rotation=rot,
        )


def project(pred, batch, ids):
    """Undo the exact augmented patch transform in double precision, in zero-based pixels."""
    def meta(key):
        return batch[key][ids].to(device=pred.device, dtype=torch.float64)

    xyz = pred.index_select(0, ids.to(pred.device)).double() @ meta("rotation").transpose(1, 2)
    xyz = xyz * meta("radius")[:, None, None] + meta("center")[:, None, :]
    z = xyz[..., 2:].detach()
    if not (torch.isfinite(xyz).all() & (z > 0).all()).item():
        raise FloatingPointError("Invalid E2 camera coordinates or non-positive depth")
    return xyz[..., :2] * (10357.0 / z) + xyz.new_tensor([-1172.8, 108.3695])


class ProjectionLoss:
    def __init__(self, data: Path):
        from contours import load_contours

        self.sdf, self.confidence = load_contours(data)
        for field in (self.sdf, self.confidence):
            if field.shape != (650, 512, 512) or field.dtype != np.float32:
                raise ValueError("Expected 650 float32 contour maps of size 512 x 512")

    def sample(self, uv, rows):
        """Gather only four SDF corners and one fixed confidence per point from CPU maps."""
        side = self.sdf.shape[-1]
        clipped = uv.clamp(0, side - 1)
        # Pixel ids and nearest-neighbor weights are labels. Retain gradients through
        # the interpolation fractions and extend the distance outside the image.
        pos = clipped.detach().cpu().numpy()
        ij = np.minimum(pos.astype(np.int64), side - 2)
        x, y = ij[..., 0], ij[..., 1]
        nx, ny = np.moveaxis((pos + 0.5).astype(np.int64), -1, 0)
        frame = rows[:, None]
        fields = np.stack(
            [
                self.sdf[frame, y, x],
                self.sdf[frame, y, x + 1],
                self.sdf[frame, y + 1, x],
                self.sdf[frame, y + 1, x + 1],
                self.confidence[frame, ny, nx],
            ]
        )
        tl, tr, bl, br, confidence = torch.from_numpy(fields).to(uv).unbind()
        dx, dy = (clipped - torch.from_numpy(ij).to(uv)).unbind(-1)
        dist = torch.lerp(torch.lerp(tl, tr, dx), torch.lerp(bl, br, dx), dy)
        overflow = torch.linalg.vector_norm(uv - clipped, dim=-1)
        return dist + overflow, confidence, overflow > 0

    def __call__(self, pred, batch):
        if pred.shape != (len(batch["is_surface"]), 1024, 3):
            raise ValueError("Expected the final 1,024 refined XYZ candidates per block")
        ids = torch.nonzero(batch["is_surface"], as_tuple=True)[0]
        stats = dict(proj_blocks=len(ids), proj_active=0, proj_active_blocks=0, proj_out_of_view=0)
        if not len(ids):
            return pred[:0].sum(), stats
        rows = batch["whole_row"][ids].numpy()
        if rows.min() < 0 or rows.max() >= len(self.sdf):
            raise ValueError("Unknown E2 training frame")
        dist, confidence, outside = self.sample(project(pred, batch, ids), rows)
        violation = (dist - 0.5).relu()
        penalty = F.smooth_l1_loss(violation, torch.zeros_like(violation), reduction="none")
        active = (violation > 0) & (confidence > 0)
        stats.update(
            proj_active=int(active.sum()),
            proj_active_blocks=int(active.any(dim=1).sum()),
            proj_out_of_view=int(outside.sum()),
        )
        # Fixed denominator includes all surface candidates, also inactive or ignored sites.
        return (confidence * penalty).mean().float(), stats
