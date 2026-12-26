"""Single-GPU OUNet adapter for input-box-normalized 2048 -> 8192 frames."""
from __future__ import annotations

from functools import lru_cache
import importlib.util
from itertools import permutations, product
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import yaml

SOURCE = Path(__file__).resolve().parents[1] / "n_compare" / "upsample-clean-master"
TARGET = 8192
SCALE = 1.7


class PredictionLimit(RuntimeError):
    """No valid prediction. Invalidate the entire evaluation, never skip a frame."""


@lru_cache(maxsize=1)
def _config():
    return yaml.safe_load((SOURCE / "configs/upsample-clean.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _upstream():
    from ocnn.dataset import CollateBatch
    from ocnn.octree import Octree, Points

    # main.py uses absolute imports of the local datasets and model packages.
    # Preserve any unrelated packages a caller may already have imported.
    def local(name):
        return name.partition(".")[0] in ("datasets", "model")

    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if local(k)}
    sys.path.insert(0, str(SOURCE))
    try:
        spec = importlib.util.spec_from_file_location("_fluid22_ounet", SOURCE / "main.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from datasets.ounetdataset import Transform
    finally:
        sys.path.pop(0)
        for name in list(sys.modules):
            if local(name):
                del sys.modules[name]
        sys.modules.update(saved)

    cfg = _config()
    return SimpleNamespace(
        model=mod.OUNet, solver=object.__new__(mod.CompletionSolver),
        transform=Transform(SimpleNamespace(**cfg["DATA"]["train"])),
        collate=CollateBatch(merge_points=False), Octree=Octree, Points=Points,
    )


def build():
    return _upstream().model(SimpleNamespace(**_config()["MODEL"])).cuda()


def optim(net, epochs):
    if epochs < 1:
        raise ValueError("OUNet needs at least one epoch")
    cfg = _config()["SOLVER"]
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"],
                                  weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=epochs, power=0.9)
    return optimizer, scheduler


def loss(net, x, gt):
    """Use the official joint augmentation, octrees, split CE and signal loss."""
    if (x.ndim != 3 or x.shape[1:] != (2048, 3) or gt.shape != (len(x), TARGET, 3)
            or x.dtype != torch.float32 or gt.dtype != torch.float32):
        raise ValueError("Expected paired float32 [B,2048,3] and [B,8192,3]")
    src = _upstream()
    # RandomMirrorPoints writes in-place. Never change the caller's arrays.
    samples = [src.transform({"input": a.copy(), "gt": b.copy()}, i)
               for i, (a, b) in enumerate(zip(x.detach().cpu().numpy(), gt.detach().cpu().numpy()))]
    batch = src.collate(samples)
    tree = batch["octree"].cuda(non_blocking=True)
    target = batch["octree_gt"].cuda(non_blocking=True)
    out = net(tree, target, update_octree=False)
    return src.solver.compute_loss(target, out)["loss"]


def _node_budget(device):
    # Allow for 27-neighbor convolution buffers, features and tree indices.
    # Count reusable allocator blocks but leave headroom for fragmentation.
    free, _ = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return min(524288, (free + reusable) // (24 * 1024))


def _growth_guard(depth, budget):
    def check(_module, _args, logits):
        # Same split as argmax(1), including ties. Abort before octree_grow.
        children = int(logits.argmax(1).sum().item()) * 8
        if children > budget:
            raise PredictionLimit(
                f"OUNet depth {depth + 1} would grow {children} nodes (budget {budget})")
    return check


def _native(net, x):
    """One input-only free-growth pass. Inference uses the 2048-point task flag."""
    src = _upstream()
    cfg = _config()["MODEL"]
    p = x.detach().cpu().contiguous() * SCALE
    pts = src.Points(p, features=p.new_zeros((len(p), 1)))
    pts.clip(min=-1, max=1)
    tree = src.Octree(cfg["depth"], cfg["full_depth"])
    tree.build_octree(pts)
    tree.construct_all_neigh()
    tree = tree.cuda()
    budget = _node_budget(x.device)
    handles = []
    try:
        for depth in range(net.full_depth, net.depth):
            # A completely full next level has 8**(depth+1) nodes.
            if 8 ** (depth + 1) > budget:
                head = net.predict[depth - net.full_depth][1]
                handles.append(head.register_forward_hook(_growth_guard(depth, budget)))
        out = net(tree, update_octree=True)
        return src.solver.octree2pts(out["octree_out"])[0].float() / SCALE
    finally:
        for handle in handles:
            handle.remove()


def _rotations(seed):
    """Identity first, then 23 other cube orientations with small grid offsets."""
    yield None
    rng = np.random.default_rng(int(seed) % (1 << 64))
    eye = np.eye(3)
    rotations = []
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            r = eye[list(order)] * signs
            if np.linalg.det(r) > 0 and not np.array_equal(r, eye):
                rotations.append(r)
    rng.shuffle(rotations)
    for r in rotations:
        # A single-axis turn of <=7 degrees keeps 1.7 * [-.5,.5]^3 inside
        # the unit octree box, while moving samples relative to voxel edges.
        a = np.deg2rad(rng.uniform(2, 7) * rng.choice([-1, 1]))
        c, s = np.cos(a), np.sin(a)
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        axis = int(rng.integers(3))
        yield torch.from_numpy(r @ np.roll(turn, (axis, axis), axis=(0, 1)))


def _collect(net, x, seed):
    merged = x.new_empty((0, 3))
    for passes, rotation in enumerate(_rotations(seed), 1):
        if rotation is None:
            cloud = _native(net, x)
            native_points = len(cloud)
        else:
            # Avoid TF32 rounding in the rigid transforms.
            rotation = rotation.to(x.device)
            rotated = (x.double() @ rotation.T).float()
            cloud = (_native(net, rotated).double() @ rotation).float()
        if not torch.isfinite(cloud).all():
            raise PredictionLimit(f"Non-finite OUNet prediction on pass {passes}")
        candidates = torch.cat([merged, cloud])
        unique = torch.unique(candidates, dim=0)
        merged = candidates if len(candidates) == len(unique) else unique
        if len(merged) >= TARGET:
            points = merged
            if len(merged) > TARGET:
                from .sampling import fps
                try:
                    points = fps(merged, TARGET, seed)
                except ValueError as exc:
                    raise PredictionLimit(f"OUNet FPS failed: {exc}") from exc
            if points.shape != (TARGET, 3) or len(torch.unique(points, dim=0)) != TARGET:
                raise PredictionLimit("OUNet sampling returned invalid or duplicate points")
            return points, dict(native_points=native_points, passes=passes,
                                merged_points=len(merged), guarded=0)
    raise PredictionLimit(f"Only {len(merged)} distinct OUNet points after {passes} passes "
                          f"(native {native_points}, required {TARGET})")


@torch.no_grad()
def predict_with_stats(net, x, seed):
    if x.shape != (2048, 3) or x.dtype != torch.float32:
        raise ValueError("Expected one float32 frame of 2048 XYZ points")
    was_training = net.training
    net.eval()
    try:
        return _collect(net, x, seed)
    except torch.cuda.OutOfMemoryError:
        # Release the failed forward's traceback before raising the public error.
        pass
    finally:
        net.train(was_training)
    torch.cuda.empty_cache()
    raise PredictionLimit("CUDA out of memory during OUNet free-growth prediction")


def predict(net, x, seed):
    return predict_with_stats(net, x, seed)[0]
