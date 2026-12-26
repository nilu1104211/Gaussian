"""Single-GPU SPU-IMR adapter. Inputs and predictions use the same box transform.

Use the input bounding-box midpoint and one maximum side length for all axes.
The caller is responsible for applying and reversing that transform.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

SOURCE = Path(__file__).resolve().parents[1] / "n_compare" / "spu-imr-main"
PASSES = 8
TARGET = 8192


@lru_cache(maxsize=1)
def _upstream():
    # Import the network alone. The upstream CLI overrides CUDA_VISIBLE_DEVICES
    # and its dataset class reads the same directory for training and validation.
    sys.path.insert(0, str(SOURCE))
    try:
        import model4spu_imr as model
    finally:
        sys.path.pop(0)
    if (Path(model.__file__).resolve() != SOURCE / "model4spu_imr.py"
            or Path(model.utils.__file__).resolve() != SOURCE / "tools/utils.py"):
        raise ImportError("SPU-IMR module name collision. Use a separate worker.")
    return model


def build():
    cfg = yaml.safe_load((SOURCE / "cfgs/setting.yaml").read_text(encoding="utf-8"))
    return _upstream().Network_Model(cfg).cuda()


def optim(net, epochs):
    from timm.scheduler import CosineLRScheduler

    if epochs < 1:
        raise ValueError("SPU-IMR needs at least one epoch")
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    warmup = min(epochs - 1, max(1, round(epochs * 50 / 6000)))
    scheduler = CosineLRScheduler(
        optimizer, t_initial=epochs, cycle_mul=1, lr_min=1e-5, cycle_decay=0.5,
        warmup_lr_init=1e-5, warmup_t=warmup, cycle_limit=1, t_in_epochs=True,
    )
    return optimizer, scheduler


def loss(net, x, gt):
    """Reproduce Network_Model.forward's three self-supervised EMD terms.

    The supplied EMD backward ignores grad_output. Keep that behavior for
    source parity and train in FP32 without a gradient scaler. A one-sample
    tail batch can leave the transposed predictions non-contiguous.
    """
    del gt
    if x.ndim != 3 or x.shape[1:] != (2048, 3) or x.dtype != torch.float32:
        raise ValueError("Expected a float32 batch of 2048 XYZ points per frame")
    final, mid1, mid2, masked = net.model_1(x.contiguous())
    emd = _upstream().utils.get_emd_loss
    target = masked.contiguous()
    return (emd(final.contiguous(), target) + emd(mid1.contiguous(), target)
            + emd(mid2.contiguous(), target)).mean()


def _filter(points, chunk=1024):
    """Original 30-NN density filter, including self, with exact row blocking."""
    neighbors = points.new_empty((len(points), 30))
    for start in range(0, len(points), chunk):
        rows = points[start:start + chunk]
        distances = torch.cdist(rows, points, p=2)
        neighbors[start:start + len(rows)] = distances.topk(30, dim=-1, largest=False).values
        del distances
    return points[neighbors.mean(dim=1) < neighbors.mean() * 2.0]


@torch.no_grad()
def predict_with_stats(net, x, seed):
    """Run one frame with the eight official seeds, independent of frame order."""
    from .sampling import fps

    # eval/evaluation.py resets all RNGs to idxy on every pass. In particular,
    # the final FPS starts from the next CPU torch.randint after pass seven.
    del seed
    if x.shape != (2048, 3) or x.dtype != torch.float32:
        raise ValueError("Expected one float32 frame of 2048 XYZ points")
    batch = x.contiguous().unsqueeze(0)
    was_training = net.training
    numpy_state, python_state = np.random.get_state(), random.getstate()
    net.eval()
    try:
        with torch.random.fork_rng(devices=None if x.is_cuda else []):
            candidates = []
            for i in range(PASSES):
                torch.manual_seed(i)
                np.random.seed(i)
                random.seed(i)
                result = net(batch, x.device, idxy=i, vis=True)
                if result.shape != (1, 4096, 3):
                    raise ValueError(f"Unexpected SPU-IMR pass shape: {tuple(result.shape)}")
                candidates.append(result[0])
            cloud = torch.cat(candidates)
            if not torch.isfinite(cloud).all():
                raise ValueError("Non-finite SPU-IMR candidates")
            merged = _filter(cloud)
            if len(merged) < TARGET:
                raise ValueError(f"Only {len(merged)} points retained after 30-NN filtering")
            points = fps(merged, TARGET, None)
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)
        net.train(was_training)
    return points, dict(native_points=len(cloud), passes=PASSES,
                        merged_points=len(merged), guarded=0)


def predict(net, x, seed):
    return predict_with_stats(net, x, seed)[0]
