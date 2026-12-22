"""Scheme C RepKPU. Keep the Phys-Liquid native network, optimizer and frame merger."""
import os
from pathlib import Path

import numpy as np
import torch


def weighted_cd(pred, target, weight, distance):
    """RepKPU's 1000 * chamfer_sqrt, with scheme C target confidences in both directions."""
    from objectives import reduce_points

    if pred.shape != target.shape or weight.shape != target.shape[:2]:
        raise ValueError("RepKPU prediction/target/weight shape mismatch")
    forward, backward, idx, _ = distance(pred.contiguous(), target.contiguous())
    # Keep the native sqrt floor. Each prediction inherits its nearest target's weight.
    # Normalize across the entire mixed batch so weak surface patches stay weak.
    p = reduce_points(forward.clamp_min(1e-9).sqrt(), weight.gather(1, idx.long()))
    t = reduce_points(backward.clamp_min(1e-9).sqrt(), weight)
    return (p + t) * 0.5 * 1000


def _native(cfg, data, dest):
    import engines

    # Both upstream projects use the same pointops_cuda and chamfer_3D interfaces.
    engines.setup("PointPAD")
    from training_model import FluidAdapter

    params = dict(cfg, native_model="RepKPU", native_argument_profile="pu1k",
                  model_seed=cfg.get("model_seed", cfg["seed"]), epochs=cfg.get("epochs", 100),
                  patch_root=str(data / "train"), output=str(dest))
    # RepKPU's test.py sets CUDA_VISIBLE_DEVICES on import. Respect the launcher's mask.
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        adapter = FluidAdapter(params)
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous
    if Path(adapter.test_module.__file__).resolve() != (adapter.project / "test.py").resolve():
        raise RuntimeError("RepKPU requires an isolated worker with its own upstream test.py")
    if (adapter.args.num_points, adapter.args.up_rate, adapter.args.patch_rate) != (256, 4, 3):
        raise ValueError("Unexpected RepKPU native patch profile")
    return adapter


class RepEngine:
    def __init__(self, cfg, data: Path, dest: Path):
        if cfg["model"] != "RepKPU":
            raise ValueError("Expected the RepKPU arm")
        self.adapter = _native(cfg, data, dest)
        self.net = self.adapter.net
        self.optimizer = self.adapter.optimizer
        self.scheduler = self.adapter.scheduler
        self.device = next(self.net.parameters()).device

    def epoch_start(self, epoch):
        self.net.train()

    def update(self, batch, step, epoch):
        x, y, w = (batch[k].to(self.device, non_blocking=True) for k in ("input", "gt", "weight"))
        self.optimizer.zero_grad(set_to_none=True)
        pred, regularizer = self.net(x.transpose(1, 2).contiguous())
        loss = weighted_cd(pred.transpose(1, 2), y, w, self.adapter.utils.chamfer_dist)
        if regularizer is not None:
            loss = loss + regularizer
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite RepKPU loss at epoch {epoch}, step {step}")
        loss.backward()
        # FluidAdapter's optimizer hooks check gradients and count consecutive zero steps.
        self.optimizer.step()
        return loss.detach().item()

    def epoch_end(self):
        self.adapter.epoch_end()

    @torch.no_grad()
    def predict(self, x):
        self.net.eval()
        # The native routine normalizes the frame and its 24 patches, then runs ordinary FPS.
        return np.ascontiguousarray(self.adapter.infer(x), dtype=np.float32)

    def state(self):
        return dict(model=self.net.state_dict(), optimizer=self.optimizer.state_dict(),
                    scheduler=self.scheduler.state_dict(), health=dict(self.adapter.health))

    def restore(self, state):
        self.net.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.adapter.health = dict(state["health"])
