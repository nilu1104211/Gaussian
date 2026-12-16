"""Phys-Liquid adapter to the unmodified Holmes-Alan/PUFM modules."""
import importlib
import math
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / "compare/.physliquid-runtime/added_networks"


def _pointops_sources(destination):
    """Stage upstream kernels without the unused cuSPARSE/cuBLAS header dependency."""
    src = HERE / "models/pointops/src"
    sources = []
    for path in sorted(src.rglob("*")):
        if path.suffix not in {".h", ".cpp", ".cu"}:
            continue
        data = path.read_bytes()
        # Pointops only needs the CUDA stream API. CUDAContext.h also pulls in
        # cusparse.h, cublas_v2.h and cusolverDn.h even for a stream-only caller.
        data = data.replace(b"<ATen/cuda/CUDAContext.h>", b"<c10/cuda/CUDAStream.h>")
        data = data.replace(b"at::cuda::getCurrentCUDAStream", b"c10::cuda::getCurrentCUDAStream")
        target = destination / path.relative_to(src)
        if not target.exists() or target.read_bytes() != data:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if path.suffix != ".h":
            sources.append(str(target))
    return sources


def _linux_extensions(training):
    from setup_added_networks import header_directories
    other = ROOT / "compare/.pugaussian-runtime/toolchain"
    prefix = RUNTIME / "toolchain"
    if not (prefix / "bin/nvcc").is_file() and (other / "bin/nvcc").is_file():
        prefix = other
    if (prefix / "bin/nvcc").is_file():
        gxx = prefix / "bin/x86_64-conda-linux-gnu-g++"
        if not gxx.exists():
            gxx = prefix / "bin/x86_64-conda-linux-gnu-c++"
        os.environ.update(CUDA_HOME=str(prefix), CUDA_PATH=str(prefix),
                          CC=str(prefix / "bin/x86_64-conda-linux-gnu-gcc"),
                          CXX=str(gxx), CUDAHOSTCXX=str(gxx),
                          PATH=str(prefix / "bin") + os.pathsep + os.environ["PATH"])
    os.environ.setdefault("MAX_JOBS", "2")
    arch = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{arch[0]}.{arch[1]}")
    from torch.utils.cpp_extension import load
    includes = list(dict.fromkeys(str(d) for base in (prefix, Path(sys.prefix), other)
                                  for d in header_directories(base)))

    def build(name, sources):
        print(f"Building {name} with CUDA_HOME={os.getenv('CUDA_HOME')}", flush=True)
        return load(name, sources, extra_include_paths=includes, extra_cuda_cflags=["-O2"])

    # Load before the upstream wrappers. Their fallback JIT omits the private
    # include paths, writes into src/ and is also reached by standalone testing.
    try:
        ops = importlib.import_module("pointops_cuda")
        if not all(hasattr(ops, name) for name in
                   ("ballquery_cuda", "furthestsampling_cuda", "knnquery_heap_cuda")):
            raise ImportError("pointops_cuda lacks the PUFM API")
    except (ImportError, OSError) as exc:
        print(f"Prebuilt pointops unavailable ({exc}). Using private PUFM build.", flush=True)
        sources = _pointops_sources(RUNTIME.parent / "pufm/pointops_src")
        sys.modules["pointops_cuda"] = build("pufm_pointops", sources)
    if training:
        source = HERE / "emd_assignment/emd_assignment"
        sys.modules["emd"] = build("pufm_emd_128", [str(source / f) for f in ("emd.cpp", "emd_cuda.cu")])
        try:
            importlib.import_module("chamfer_3D")
        except (ImportError, OSError):
            source = HERE / "Chamfer3D"
            sys.modules["chamfer_3D"] = build("pufm_chamfer", [str(source / f) for f in
                                                             ("chamfer_cuda.cpp", "chamfer3D.cu")])


def cuda_modules(training):
    """Use the existing pointops ABI. Isolate PUFM's 128-thread EMD from PU-DT's emd."""
    if not torch.cuda.is_available():
        raise RuntimeError("PUFM requires CUDA. Use the existing GPU PyTorch environment.")
    if sys.platform.startswith("linux"):
        _linux_extensions(training)
    if training:
        import emd
        print("EMD", emd.__file__, flush=True)
    from models.pointops.functions.pointops import pointops_cuda
    print("pointops", pointops_cuda.__file__, flush=True)
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), pointops=pointops_cuda.__file__,
                emd=emd.__file__ if training else None)


def model_for(variant):
    from models.diffusion import PUFM, PUFM_w_attn
    cls = {"pufm": PUFM, "pufm_w_attn": PUFM_w_attn}[variant]
    return cls(SimpleNamespace(num_points=256, up_rate=4)).cuda()


def training_set(path):
    from dataset.dataset import PUDataset
    return PUDataset(SimpleNamespace(num_points=256, up_rate=4, skip_rate=1,
                     h5_file_path=str(path), use_random_input=False))


def as_channels(points):
    return points.transpose(1, 2).contiguous().float().cuda(non_blocking=True)


@contextmanager
def _private_bn_buffers(block):
    """A recomputation must not update the live BN statistics a second time."""
    originals = []
    try:
        for module in block.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                for key in ("running_mean", "running_var", "num_batches_tracked"):
                    value = getattr(module, key)
                    originals.append((module, key, value))
                    setattr(module, key, value.clone())
        yield
    finally:
        for module, key, value in originals:
            setattr(module, key, value)


def _checkpoint_forward(block):
    from torch.utils.checkpoint import checkpoint
    original = block.forward

    def forward(xyz, points):
        if not block.training or not torch.is_grad_enabled():
            return original(xyz, points)
        return checkpoint(original, xyz, points, use_reentrant=False,
                          context_fn=lambda: (nullcontext(), _private_bn_buffers(block)))
    return forward


def reduce_activation_memory(model):
    """Recompute the four PointNet++ stages, without splitting the batch."""
    for stage in (model.sa1, model.sa2, model.sa3, model.sa4):
        stage.forward = _checkpoint_forward(stage)


def train_step(model, aligner, optimizer, batch, scaler):
    """Match train_pufm.py, including the freshly sampled 256-point input."""
    from models.utils import midpoint_interpolate_v2
    _, target, _, random_input = batch
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        mid = midpoint_interpolate_v2(4, as_channels(random_input))
        goal = as_channels(target)
        t = 1 - torch.cos(torch.rand(len(mid)).cuda() * math.pi / 2)
        a = t[:, None, None]
        noisy = mid + 0.01 * torch.randn_like(mid)
        _, indices = aligner(noisy.transpose(1, 2).contiguous(),
                             goal.transpose(1, 2).contiguous(), 0.01, 100)
        if not ((indices >= 0) & (indices < 1024)).all():
            raise ValueError("Invalid PUFM EMD assignment")
        goal = goal.gather(2, indices.long().unsqueeze(1).expand(-1, 3, -1))
        query = a * goal + (1 - a) * noisy
    loss = (model(query, mid, t) - (goal - noisy)).square().sum()
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


@torch.no_grad()
def update(model, mid):
    from models.utils import normalize_point_cloud
    patches, center, radius = normalize_point_cloud(mid)
    x = patches.clone()
    for step in range(5):
        t = torch.full((len(x),), step / 5, device=x.device)
        x = x + 0.2 * model(x, patches, t)
    return center + radius * x.clamp(-1, 1)


@torch.no_grad()
def validation_cd(model, metric, inputs, targets):
    """train_pufm.py validation runs the five updates on one entire cloud."""
    from models.utils import midpoint_interpolate_v2
    x = as_channels(inputs)
    pred = update(model, midpoint_interpolate_v2(4, x)).transpose(1, 2)
    a, b, _, _ = metric(pred, targets.float().cuda())
    return ((a + b) / 2).mean().item()


@torch.no_grad()
def predict(model, points):
    """eval_pufm.py 4X, patch_rate=3, restored to the input coordinate system."""
    from models.utils import FPS, extract_knn_patch, midpoint_interpolate_v2, normalize_point_cloud
    x = as_channels(torch.from_numpy(points).unsqueeze(0))
    x, center, radius = normalize_point_cloud(x)
    mid = midpoint_interpolate_v2(4, x)
    patches = extract_knn_patch(1024, mid, FPS(mid, 24))
    merged = update(model, patches).permute(1, 0, 2).contiguous().reshape(1, 3, -1)
    result = center + radius * FPS(merged, 8192)
    if result.shape != (1, 3, 8192) or not torch.isfinite(result).all():
        raise ValueError("Invalid 4X PUFM prediction")
    return result[0].T.contiguous().cpu().numpy()
