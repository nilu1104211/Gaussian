"""Repaired-only B. CD, curvature, held-out coverage and silhouette use equal sites."""
from __future__ import annotations

import math
import sys
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .data19 import _PROTOCOL


def _model_paths():
    # The historic networks each supply top-level modules named "network".
    # Enter this path only inside the dedicated B worker.
    repo = Path(__file__).resolve().parents[1]
    model = repo / "our/PUCRN-Fluid"
    for p in (repo / "compare", repo / "compare/phys_liquid", repo / "weld5c", model):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from network import point_ops
    if Path(point_ops.__file__).resolve().parent != model / "network":
        raise RuntimeError("Start B in a fresh worker to isolate the PUCRN-Fluid imports")
    point_ops._cuda_ops = None


class BPatches(Dataset):
    """Normalize by the 256 inputs and retain the exact inverse camera transform."""

    def __init__(self, root, path):
        frames = (root / "train.txt").read_text(encoding="utf-8-sig").splitlines()
        with h5py.File(path, "r") as h:
            if h.attrs.get("protocol") != _PROTOCOL or h.attrs.get("split") != "train":
                raise ValueError("B requires the fluid19 repaired training patches")
            rows = h["whole_row"][:]
            if (rows.min() < 0 or rows.max() >= len(frames)
                    or not np.array_equal(h["frame"].asstr()[:], np.asarray(frames)[rows])):
                raise ValueError("Patch and training contour frame rows do not match")
            x, y = h["poisson_256"][:], h["poisson_1024"][:]
            ids = h["input_indices"][:]
            center, radius = h["center"][:], h["radius"][:]
        n = len(rows)
        if (x.shape != (n, 256, 3) or y.shape != (n, 1024, 3)
                or ids.shape != (n, 256) or ids.min() < 0 or ids.max() >= 1024
                or not np.array_equal(np.take_along_axis(y, ids[..., None], axis=1), x)
                or not np.isfinite(y).all() or not np.isfinite(center).all()
                or not np.isfinite(radius).all() or not (radius > 0).all()):
            raise ValueError("Invalid repaired patch coordinates or indices")
        self.held = torch.ones((n, 1024), dtype=torch.bool).scatter_(1, torch.from_numpy(ids).long(), False)
        if not (self.held.sum(1) == 768).all():
            raise ValueError("Expected 768 held-out target sites per patch")
        self.rows = torch.from_numpy(rows)
        self.center = torch.from_numpy(center)
        self.scale = radius
        self.radius = torch.from_numpy(radius)
        self.x, self.y = (torch.from_numpy(((a - center[:, None]) / radius[:, None, None]).astype("f4"))
                          for a in (x, y))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        # Same unit quaternion as ProjectionTrain. Use ONE draw for both clouds.
        q = torch.randn(4)
        w, x, y, z = q / q.norm()
        rot = torch.tensor([
            [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
            [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
        ])
        return dict(input=self.x[i] @ rot, gt=self.y[i] @ rot, held=self.held[i], patch_index=i,
                    whole_row=self.rows[i], center=self.center[i], radius=self.radius[i], rotation=rot)


def coverage(pred, x, y, held):
    """One nearest-candidate 3D + tangent error per non-input site."""
    from network.point_ops import nearest_indices
    from weld5c_tune.loss import tangent_info

    target = y[held].reshape(len(y), 768, 3)
    with torch.no_grad():
        # Only the tangent basis is used. Neither confidence nor gap enters the loss.
        normal = tangent_info(x, target)[0]
        ids = nearest_indices(target, pred, chunk_size=128)
    delta = pred.gather(1, ids[..., None].expand(-1, -1, 3)) - target
    sq = delta.square().sum(-1)
    tangent_sq = (sq - (delta * normal).sum(-1).square()).clamp_min(0)
    return (sq + tangent_sq).mean()


class Silhouette:
    """Training masks only. Cache signed distances on CPU as frames are encountered."""

    def __init__(self, root):
        from weld5c_proj.contours import _read, _training
        from .common import contour_root
        self.bits = _read(contour_root(root), *_training(root))["mask_bits"]
        self.sdf = {}

    def field(self, row):
        if row not in self.sdf:
            mask = np.unpackbits(self.bits[row], axis=1).astype(bool)
            inside = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            self.sdf[row] = np.where(mask, .5 - inside, distance_transform_edt(~mask) - .5).astype("f4")
        return self.sdf[row]

    def sample(self, uv, rows):
        side = self.bits.shape[1]
        clipped = uv.clamp(0, side - 1)
        ij = np.minimum(clipped.detach().cpu().numpy().astype(np.int64), side - 2)
        fields = []
        for row, coords in zip(rows, ij):
            sdf = self.field(row)
            x, y = coords.T
            fields.append(np.stack([sdf[y, x], sdf[y, x+1], sdf[y+1, x], sdf[y+1, x+1]]))
        tl, tr, bl, br = torch.from_numpy(np.stack(fields)).to(uv).unbind(1)
        dx, dy = (clipped - torch.from_numpy(ij).to(uv)).unbind(-1)
        dist = torch.lerp(torch.lerp(tl, tr, dx), torch.lerp(bl, br, dx), dy)
        return dist + torch.linalg.vector_norm(uv - clipped, dim=-1)

    def __call__(self, pred, batch):
        from weld5c_proj.projection import project
        uv = project(pred, batch, torch.arange(len(pred)))
        violation = (self.sample(uv, batch["whole_row"].tolist()) - .5).relu()
        # Include all 1,024 candidates of every patch in the denominator.
        return F.smooth_l1_loss(violation, torch.zeros_like(violation)).float()


def _grad_norm(term, params):
    grads = torch.autograd.grad(term, params, retain_graph=True)
    norm = torch.stack([g.detach().norm() for g in grads]).norm().item()
    if not math.isfinite(norm):
        raise FloatingPointError("Nonfinite B calibration gradient")
    return norm


class BEngine:
    def __init__(self, root: Path, patch: Path, device="cuda"):
        _model_paths()
        from fluid10_direction import build_net
        from train_fluid import ChamferLoss

        self.root, self.device = Path(root), torch.device(device)
        self.dataset = BPatches(self.root, patch)
        self.net = build_net("B").to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=.7)
        self.cd = ChamferLoss()
        self.geom = self.projector = None

    def _losses(self, batch, with_coverage=True):
        from train_fluid import three_stage_cd
        from fluid7_curvature import curvature_loss

        x, y = (batch[k].to(self.device) for k in ("input", "gt"))
        stages = self.net(x.transpose(1, 2))
        cd = three_stage_cd(stages, y, y.new_ones(len(y)), self.cd)
        pred = stages[-1]
        args = [self.geom[k][batch["patch_index"]].to(self.device)
                for k in ("indices", "radius", "inv_metric_radius")]
        # The original L1 arm uses equal valid curvature fits, without L3's
        # high/low-curvature multiplier. Keep the missing-neighbor penalty.
        curve, counts = curvature_loss("L1", pred, y, *args, self.geom["quantiles"])
        outside = self.projector(pred, batch)
        extra = coverage(pred, x, y, batch["held"].to(self.device)) if with_coverage else None
        return cd, curve, outside, extra, counts[1]

    def _calibrate(self, loader, needed):
        # Both terms use the same newly initialized B, and the same loader order.
        # Restore BN buffers, parameter flags and all random streams afterwards.
        from retrain_worker import isolated_rng
        initial = deepcopy(self.net.state_dict())
        flags = [(p, p.requires_grad) for p in self.net.parameters()]
        training = self.net.training
        generators = {g: g.get_state() for g in (loader.generator, getattr(loader.sampler, "generator", None))
                      if g is not None}
        ratios = [[], []]
        attempts = 0
        try:
            with isolated_rng():
                self.net.train().requires_grad_(False)
                self.net.refinement_stage.requires_grad_(True)
                params = tuple(self.net.refinement_stage.parameters())
                for batch in loader:
                    attempts += 1
                    cd, curve, outside, _, fits = self._losses(batch, with_coverage=False)
                    if not torch.isfinite(torch.stack((cd, curve, outside))).all():
                        raise FloatingPointError("Nonfinite loss in B calibration")
                    cd_norm = _grad_norm(cd, params)
                    for values, term, count, active in zip(ratios, (curve, outside), needed, (fits, outside)):
                        if len(values) < count and active.item() > 0:
                            norm = _grad_norm(term, params)
                            if min(norm, cd_norm) > 0:
                                values.append(cd_norm / norm)
                    del cd, curve, outside, term, active
                    if tuple(map(len, ratios)) == needed:
                        break
        finally:
            self.net.load_state_dict(initial)
            self.net.train(training)
            for p, flag in flags:
                p.requires_grad_(flag)
            for g, state in generators.items():
                g.set_state(state)
        if tuple(map(len, ratios)) != needed:
            raise ValueError(f"Insufficient B calibration gradients: {list(map(len, ratios))}, need {needed}")
        return dict(lambda_curve=float(.10 * np.median(ratios[0])),
                    lambda_projection=float(.05 * np.median(ratios[1])),
                    curve_batches=needed[0], projection_batches=needed[1],
                    attempted=attempts, interval=self.interval)

    def prepare(self, loader, state, smoke=False):
        from weld5.weldset import geometry

        if self.geom is None:
            self.geom = geometry(self.dataset, 42)
            self.projector = Silhouette(self.root)
        self.interval = max(1, round(50000 * len(loader) / 1171))
        needed = (1, 1) if smoke else (16, 32)
        saved = self._calibrate(loader, needed) if state is None else dict(state)
        if (saved["interval"] != self.interval
                or (saved["curve_batches"], saved["projection_batches"]) != needed
                or not max(needed) <= saved["attempted"] <= len(loader)
                or not all(0 < saved[k] < math.inf for k in ("lambda_curve", "lambda_projection"))):
            raise ValueError("Invalid B training calibration state")
        self.calibration = saved
        self.totals = np.zeros(3)
        print("B calibration", saved, flush=True)

    def extra(self):
        return dict(self.calibration)

    def step(self, batch, step, epoch):
        self.optimizer.zero_grad(set_to_none=True)
        cd, curve, outside, extra, fits = self._losses(batch)
        loss = (cd + .5 * self.calibration["lambda_curve"] * curve + .25 * extra
                + self.calibration["lambda_projection"] * outside)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite B loss at epoch {epoch}, step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), float("inf"), error_if_nonfinite=True)
        self.optimizer.step()
        if step and step % self.interval == 0:
            self.scheduler.step()
        self.totals += [fits.item(), extra.item(), outside.item()]
        return loss.item()

    def finish_epoch(self):
        if not (self.totals > 0).all():
            raise ValueError(f"Inactive B curvature fits, coverage or projection: {self.totals}")
        self.totals.fill(0.)

    @torch.inference_mode()
    def predict(self, x):
        from frame import merge_frame, patch_candidates

        self.net.eval()
        out = merge_frame(x, patch_candidates(self.net, x), "anchored")
        if (out.shape != (8192, 3) or not np.isfinite(out).all()
                or not np.array_equal(out[:2048], x)):
            raise ValueError("Invalid raw B prediction or lost input sites")
        return out
