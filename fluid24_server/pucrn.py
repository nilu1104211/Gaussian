"""Original PU-CRN for both domains, with the common whole-frame 8:1:1 input protocol.

Use one training/inference worker per architecture. This imports the official
CRNet, Model.optimize, ChamferLoss and pc_prediction from the tracked baseline.
Only the H5 patch sampler is replaced. The upstream joint rotation is retained.
"""
from __future__ import annotations

from functools import lru_cache
import importlib
import math
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

from . import common


SOURCE = common.ROOT / "baseline/3DVision-main/PointUpsampling/PUCRN"
TRAIN_SEED = common.SEED + 1
MODEL_SEED = 42
BATCH = 64
COUNTS = {"fluid": (6247, 810, 12), "weld": (650, 81, 8)}
LEVELS = (0., .01, .02)
WEIGHTS = (.8, .1, .1)
PROTOCOL = "fluid24-pucrn-official-811-v1"


@torch.no_grad()
def _torch_fps(points, n):
    """Reference fallback for the upstream 512-thread PointNet++ FPS kernel.

    Match the initial index, exclusion of near-zero points and reduction order
    for ties. Floating-point rounding may differ from fused CUDA arithmetic.
    """
    b, m, _ = points.shape
    if not 0 < n <= m:
        raise ValueError((m, n))
    device = points.device
    ids = torch.zeros((b, n), device=device, dtype=torch.long)
    rows = torch.arange(b, device=device)
    valid = points.square().sum(-1) > 1.e-3
    # The reduction compares lanes 0/256, then 0/128, ..., finally 0/1.
    bits = min(9, m.bit_length()-1)
    order = [int(format(i, f"0{bits}b")[::-1], 2) for i in range(1 << bits)]
    perm = torch.tensor([i for lane in order for i in range(lane, m, 1 << bits)], device=device)
    dist = points.new_full((b, m), 1.e10).masked_fill_(~valid, -1.)
    for i in range(1, n):
        delta = points - points[rows, ids[:, i-1], None]
        torch.minimum(dist, delta.square().sum(-1), out=dist)
        ids[:, i] = perm[dist.index_select(1, perm).argmax(1)]
    return ids.int()


def _torch_group(x, idx):
    rows = torch.arange(len(x), device=x.device)[:, None, None]
    return x.transpose(1, 2)[rows, idx.long()].permute(0, 3, 1, 2).contiguous()


def _torch_gather(x, idx):
    return x.gather(2, idx.long()[:, None].expand(-1, x.shape[1], -1))


def _torch_nn(x, y):
    """Bidirectional squared NN distances, matching the nmdistance return order."""
    def one(a, b):
        with torch.no_grad():
            idx = torch.cat([torch.cdist(q, b, compute_mode="donot_use_mm_for_euclid_dist").argmin(2)
                             for q in a.split(128, dim=1)], dim=1)
        delta = a - b.gather(1, idx[..., None].expand(-1, -1, 3))
        return delta.square().sum(-1), idx.int()
    return (*one(x, y), *one(y, x))


def _operators(cuda):
    """Load existing binaries only, without triggering upstream JIT compilation."""
    p2 = nearest = None
    if cuda:
        from fluid23_pair.ops import pointnet2
        try:
            p2 = pointnet2()
        except (ImportError, OSError, RuntimeError) as exc:
            print("PU-CRN torch PointNet++ fallback:", exc, flush=True)
        try:
            import chamfer_3D
            nearest = SimpleNamespace(nmdistance_forward=chamfer_3D.forward,
                                      nmdistance_backward=chamfer_3D.backward)
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            print("PU-CRN torch nearest-neighbor fallback:", exc, flush=True)
    return p2, nearest


@lru_cache(maxsize=2)
def _official(cuda):
    p2, nearest = _operators(cuda)
    # The official modules use generic absolute names and parse argv on import.
    # Temporarily isolate them from the caller and other projects.
    roots = {"main", "model", "data", "utils", "network", "losses"}
    if p2 is None:
        roots.add("pointnet2_ops")
    argv, paths = sys.argv, sys.path.copy()
    prior = {k: sys.modules.pop(k) for k in list(sys.modules) if k.partition(".")[0] in roots}
    try:
        sys.path.insert(0, str(SOURCE))
        sys.argv = [str(SOURCE / "main.py")]
        if p2 is None:
            pkg = ModuleType("pointnet2_ops")
            pkg.__path__ = []
            pkg._ext = ModuleType("pointnet2_ops._ext")
            pkg.pointnet2_utils = SimpleNamespace(furthest_point_sample=_torch_fps,
                                                   gather_operation=_torch_gather,
                                                   grouping_operation=_torch_group)
            sys.modules.update({"pointnet2_ops": pkg, "pointnet2_ops._ext": pkg._ext,
                                "pointnet2_ops.pointnet2_utils": pkg.pointnet2_utils})
        sys.modules["losses"] = nearest or ModuleType("losses")
        # Both dependencies are used only by optional visualization/PLY helpers.
        for name in ("matplotlib", "plyfile"):
            if name not in sys.modules and importlib.util.find_spec(name) is None:
                roots.add(name)
                sys.modules[name] = SimpleNamespace(cm=None)
        main = importlib.import_module("main")
        for mod in ("main", "model", "network.PUCRN", "network.operations", "network.model_loss"):
            if Path(sys.modules[mod].__file__).resolve() != SOURCE / (mod.replace(".", "/")+".py"):
                raise ImportError(f"Unexpected PU-CRN implementation for {mod}")
        if nearest is None:
            loss = sys.modules["network.model_loss"]
            loss.NmDistanceFunction = SimpleNamespace(apply=_torch_nn)
            loss.nndistance = _torch_nn
        main.backends = dict(fps="pointnet2_ops" if p2 else "torch",
                             distance="chamfer_3D" if nearest else "torch")
        return main
    finally:
        sys.argv = argv
        sys.path[:] = paths
        for name in list(sys.modules):
            if name.partition(".")[0] in roots:
                del sys.modules[name]
        sys.modules.update(prior)


def _build(device):
    main = _official(device.type == "cuda")
    common.seed(MODEL_SEED)
    args = main.args
    if (args.up_ratio, args.num_point, args.patch_num_ratio, args.lr_init,
            args.decay_iter, args.jitter, args.batch_size) != (4, 256, 3, .001, 50000, False, 64):
        raise ValueError("Upstream PU-CRN defaults changed")
    net = main.CRNet(4).to(device)
    if sum(p.numel() for p in net.parameters()) != 847145:
        raise ValueError("Unexpected official PU-CRN architecture")
    return main, net


def _draws(domain, smoke):
    n, _, factor = COUNTS[domain]
    return 20 if smoke else ((n * factor + 9) // 10) * 10


def _batches(n, draws, size, seed):
    """Concatenate complete ten-draw groups before rebatching, including the tail."""
    if draws % 10:
        raise ValueError("Expected complete ten-draw groups")
    ids, sigma = zip(*common.batches(n, draws // 10, seed))
    ids, sigma = np.concatenate(ids), np.concatenate(sigma)
    for start in range(0, draws, size):
        yield ids[start:start+size], sigma[start:start+size]


def _rotate(main, x, y):
    # Use the official rotation routine on identity matrices, keeping the full
    # clouds on device. The same right multiplication applies to each pair.
    matrices = np.tile(np.eye(3, dtype="f4"), (len(x), 1, 1))
    main.pc_utils.rotate_point_cloud_and_gt(matrices)
    rotation = torch.from_numpy(matrices).to(x.device)
    return x.bmm(rotation), y.bmm(rotation)


@torch.no_grad()
def _validate(main, net, domain, data, smoke):
    net.eval()
    n = min(10, len(data)) if smoke else len(data)
    groups = np.asarray(data.groups[:n])
    metric = main.CD_dist()
    results = []
    for level in LEVELS:
        # Each pass reuses the same pivots and Gaussian draws. No random rotation.
        rng = torch.Generator(device=data.x.device).manual_seed(TRAIN_SEED + 17)
        pieces = []
        for ids in np.array_split(np.arange(n), math.ceil(n / BATCH)):
            x, y = common.patch(data, ids, np.full(len(ids), level, dtype="f4"), rng)
            out = net(x.transpose(1, 2).contiguous())
            if out.shape != y.shape:
                raise ValueError("Wrong validation point count")
            d1, d2 = metric(out, y)
            pieces.append((d1.mean(1) + d2.mean(1)).cpu().numpy())
        scores = np.concatenate(pieces).astype("f8") * 1000
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite PU-CRN validation")
        if domain == "fluid":
            scores = np.array([scores[groups == g].mean() for g in np.unique(groups)])
        results.append(float(scores.mean()))
    return results


def _code():
    names = ["main.py", "model.py", "network/PUCRN.py", "network/operations.py",
             "network/model_loss.py", "utils/pc_utils.py"]
    files = [Path(__file__), Path(common.__file__), common.ROOT/"fluid23_pair/ops.py",
             *(SOURCE/name for name in names)]
    return {path.relative_to(common.ROOT).as_posix(): common.digest(path) for path in files}


def _epoch(main, model, train_data, cfg, epoch, step):
    seed = TRAIN_SEED + 1009 * (epoch-1)
    common.seed(seed)
    rng = torch.Generator(device=train_data.x.device).manual_seed(seed)
    counts = np.zeros(3, dtype=np.int64)
    total = 0.
    model.net.train()
    for ids, sig in _batches(len(train_data), cfg["draws"], cfg["batch"], seed):
        x, y = _rotate(main, *common.patch(train_data, ids, sig, rng))
        x = x.clamp(-1, 1).transpose(1, 2).contiguous()
        y = y.transpose(1, 2).contiguous()
        model.set_input(x, x.new_ones(len(x)), label_pc=y)
        losses, _ = model.optimize(step, epoch)
        loss = float(sum(t.detach() for t in losses))
        if not math.isfinite(loss):
            raise FloatingPointError(f"Nonfinite PU-CRN loss at {step}")
        total += len(ids) * loss
        counts += [int(np.sum(sig == np.float32(level))) for level in LEVELS]
        step += 1
        if step == 1 or step % 250 == 0:
            print("PU-CRN", cfg["domain"], "epoch", epoch, "step", step, "CD", loss, flush=True)
    if counts.tolist() != [cfg["draws"]//10 * k for k in (8,1,1)] or step != epoch*cfg["steps_per_epoch"]:
        raise ValueError("PU-CRN draw count or steps changed")
    return step, total / cfg["draws"], counts.tolist()


def train(domain, train_path: Path, val_path: Path, folder: Path, *, smoke: bool, epochs: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if epochs < 1 or (not smoke and device.type != "cuda"):
        raise ValueError("Expected positive epochs and CUDA for full PU-CRN training")
    epochs = 1 if smoke else epochs
    folder.mkdir(parents=True, exist_ok=True)
    train_data, val = common.Frames(train_path, device), common.Frames(val_path, device)
    if set(train_data.names) & set(val.names) or set(train_data.groups) & set(val.groups):
        raise ValueError("Overlapping PU-CRN training/validation data")
    if not smoke and (len(train_data), len(val)) != COUNTS[domain][:2]:
        raise ValueError("Incomplete PU-CRN split")
    main, net = _build(device)
    model = main.Model(net, "train", main.args)
    opt, sched = model.optimizer, model.lr_scheduler
    draws, size = _draws(domain, smoke), 10 if smoke else BATCH
    cfg = dict(protocol=PROTOCOL, model="PU-CRN", domain=domain, smoke=smoke,
               seed=MODEL_SEED, train_seed=TRAIN_SEED, epochs=epochs, batch=size,
               draws=draws, mix=[8,1,1], steps_per_epoch=math.ceil(draws/size),
               lr=.001, lr_decay=.7, lr_interval=50000, val_interval=5, val_weights=list(WEIGHTS),
               val_patches=min(len(val),10) if smoke else len(val), val_levels=list(LEVELS),
               train_frames=len(train_data), val_frames=len(val), sources=_code(),
               data_sha=[common.digest(train_path),common.digest(val_path)],
               operators=main.backends, torch=str(torch.__version__), device=device.type)
    common.guard(folder/"config.json", cfg)
    selected, final, last = (folder / name for name in ("selection.json", "best.pth", "last.pth"))
    if selected.exists():
        if common.json_read(selected)["sha256"] != common.digest(final):
            raise ValueError("PU-CRN selection hash changed")
        print(domain, "PU-CRN already selected", flush=True)
        return
    def check_grad(*_):
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), math.inf, error_if_nonfinite=True)
        if not norm > 0:
            raise FloatingPointError("Zero PU-CRN gradient")
    opt.register_step_pre_hook(check_grad)
    history, best, step = [], None, 0
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        history, best, step = saved["history"], saved["best"], saved["step"]
        if (saved["config"] != cfg or saved["epoch"] != len(history) or len(history)>epochs
                or step != len(history)*cfg["steps_per_epoch"]):
            raise ValueError("Incompatible PU-CRN resume checkpoint")
        net.load_state_dict(saved["model"], strict=True)
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        del saved
    print(domain, "PU-CRN", cfg["operators"], "resume", len(history), "target", epochs, flush=True)
    for epoch in range(len(history)+1, epochs+1):
        start = time.monotonic()
        step, loss, counts = _epoch(main, model, train_data, cfg, epoch, step)
        row = dict(epoch=epoch, step=step, train_loss=loss, counts=counts,
                   lr=opt.param_groups[0]["lr"], val_cd_x1000=None, score=None)
        if epoch % cfg["val_interval"] == 0 or epoch == epochs:
            scores = _validate(main, net, domain, val, smoke)
            score = sum(v*w for v,w in zip(scores, WEIGHTS))
            row.update(val_cd_x1000=scores, score=score)
            if best is None or score < best["score"]:
                best = dict(config=cfg, domain=domain, epoch=epoch, step=step, score=score,
                            val_cd_x1000=scores, model={k:v.detach().cpu().clone()
                                                       for k,v in net.state_dict().items()})
        row["seconds"] = round(time.monotonic()-start, 3)
        history.append(row)
        # Current and best live together in one atomic archive until publication.
        common.save(last, dict(config=cfg, epoch=epoch, step=step, history=history,
                               best=best, model=net.state_dict(), optimizer=opt.state_dict(),
                               scheduler=sched.state_dict()))
        common.write(folder/"history.json", history)
        print(domain, "PU-CRN", row, flush=True)
    winning = min((r for r in history if r["score"] is not None), key=lambda r:r["score"])
    if any(winning[k] != best[k] for k in ("epoch","step","score","val_cd_x1000")):
        raise ValueError("PU-CRN best checkpoint mismatch")
    common.write(folder/"history.json", history)
    common.save(final, best)
    common.write(selected, dict(domain=domain, sha256=common.digest(final), epoch=best["epoch"],
                                best_epoch=best["epoch"], step=best["step"], score=best["score"],
                                val_cd_x1000=best["val_cd_x1000"], completed_epochs=epochs,
                                counts=np.sum([r["counts"] for r in history],0).tolist(),
                                params=sum(p.numel() for p in net.parameters())))


def load(domain, folder: Path):
    sel = common.json_read(folder/"selection.json")
    if sel["domain"] != domain or common.digest(folder/"best.pth") != sel["sha256"]:
        raise ValueError("Wrong PU-CRN checkpoint")
    ck = torch.load(folder/"best.pth", map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if (cfg["protocol"] != PROTOCOL or cfg["domain"] != domain
            or cfg != common.json_read(folder/"config.json")
            or any(ck[k] != sel[k] for k in ("domain", "epoch", "step", "score", "val_cd_x1000"))):
        raise ValueError("Inconsistent PU-CRN selection")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main, net = _build(device)
    if main.backends != cfg["operators"]:
        print("PU-CRN inference backend differs from training:", main.backends, flush=True)
    net.load_state_dict(ck["model"], strict=True)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def predict(net, x: np.ndarray, seed: int) -> np.ndarray:
    """Native overlapping patches then ordinary FPS. No anchors or final geometry head."""
    if x.shape != (2048, 3) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("Expected one finite 2048 x 3 float32 PU-CRN input")
    device = next(net.parameters()).device
    main = _official(device.type == "cuda")
    common.seed(seed)
    net.eval()
    points, center, radius = main.pc_utils.normalize_point_cloud(x[None].copy())
    tensor = torch.from_numpy(points).transpose(2,1).to(device)
    _, patches, _ = main.pc_prediction(net, tensor, main.args.patch_num_ratio)
    candidates = torch.cat(patches, dim=-1)
    if candidates.shape != (1,3,24576) or not torch.isfinite(candidates).all():
        raise ValueError("Invalid PU-CRN patch candidates")
    _, pts = main.operations.fps_subsample(candidates, 8192, NCHW=True)
    result = np.ascontiguousarray((pts.transpose(2,1).cpu().numpy() * radius + center)[0])
    if result.shape != (8192,3) or not np.isfinite(result).all():
        raise ValueError("Invalid whole-frame PU-CRN output")
    return result
