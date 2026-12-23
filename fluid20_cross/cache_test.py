"""Generate the frozen B50 pre- and post-FPS caches without reading any references."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from compare.phys_liquid.fluid_test_common import sample_seed, sha
from fluid18_refine.backbone import ROOT, WEIGHTS
from fluid18_refine.datasets import _csv
from fluid19.common import fluid_checkpoint, seed
from fluid19.fluid_test import _MANIFEST

DATA = ROOT.parent/"fluid_resampling/processed"
CACHE = ROOT/"tmp/fluid20/cross_test732"
DLL = ROOT/"compare/phys-liquid-reports/20261217/fluid14/upsample_full_v2/adaptive_813/exact_fps.dll"
DLL_SHA = "932872063a76a5f27bdca91086c5f4145c1fbcb2231f586cc918d16fffb5908a"
B_SHA = WEIGHTS["fluid"][1]


def manifest(root):
    folder = (root/"test_full_boundary_2048_8192_v1").resolve()
    path = folder/"sample_manifest.csv"
    if sha(path) != _MANIFEST:
        raise ValueError(f"Wrong Phys-Liquid test manifest at {path}")
    data = _csv(path)
    data.sort(key=lambda r: (r["sequence_id"], int(r["frame_id"])))
    keys = [(r["sequence_id"], int(r["frame_id"])) for r in data]
    if (len(keys) != 732 or len(set(keys)) != 732 or len({g for g, _ in keys}) != 10
            or any(r["split"] != "test" or r["status"] != "success" for r in data)):
        raise ValueError("Expected all 732 Phys-Liquid test frames")
    for (group, frame), row in zip(keys, data):
        bundle = (folder/row["bundle_path"]).resolve()
        bundle.relative_to(folder)
        with np.load(bundle, allow_pickle=False) as archive:
            x = archive["input"]
        if x.shape != (2048, 3) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid input: {bundle}")
        yield group, frame, x


def model():
    path, digest = fluid_checkpoint()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if digest != B_SHA or state["epoch"] != 50:
        raise ValueError("Wrong B50 checkpoint")
    from fluid10_direction import build_net
    from network import point_ops
    point_ops._cuda_ops = None
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = build_net("B")
    net.load_state_dict(state["model"], strict=True)
    return net.eval().requires_grad_(False).cuda()


@lru_cache(None)
def sampler():
    if not DLL.is_file() or sys.platform != "win32":
        return None
    if sha(DLL) != DLL_SHA:
        raise ValueError("Unverified exact-FPS library")
    lib = ct.CDLL(str(DLL))
    lib.sample_d.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    lib.sample_d.restype = None
    return lib


def save(path, **content):
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez(stream, **content)
    temp.replace(path)


def process(key, x, xyz, dest, check):
    from frame import anchored_fps
    lib = sampler()
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            raw, ids = z["B"], z["ids"]
            if str(z["frame"]) != key:
                raise ValueError(f"Wrong B frame at {dest}")
    elif lib is not None:
        pos = np.ascontiguousarray(xyz, dtype="f8")
        distances = np.ascontiguousarray(cKDTree(x).query(pos)[0])
        ids = np.empty(6144, dtype="i8")
        lib.sample_d(pos.ctypes.data, distances.ctypes.data, len(pos), len(ids), ids.ctypes.data)
        raw = np.concatenate([x, xyz[ids]])
    else:
        from .inference import selected_indices
        raw = anchored_fps(x, xyz, 8192)
        ids = selected_indices(raw, xyz)
    if (raw.dtype != np.float32 or raw.shape != (8192, 3) or ids.shape != (6144,)
            or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= len(xyz)
            or len(np.unique(ids)) != 6144 or not np.array_equal(raw[:2048], x)
            or not np.array_equal(raw[2048:], xyz[ids])):
        raise ValueError(f"Invalid anchored FPS for {key}")
    if check:
        if not np.array_equal(raw, anchored_fps(x, xyz, 8192)):
            raise ValueError(f"Native and accelerated FPS disagree on {key}")
        print("Native FPS verified", key, flush=True)
    if not dest.exists():
        save(dest, frame=key, B=raw, ids=ids)


def run(root, cache):
    sys.path.insert(0, str(ROOT/"our/PUCRN-Fluid"))
    from frame import patch_candidates
    torch.set_num_threads(1)
    print("Started", datetime.now().isoformat(), "exact DLL" if sampler() else "native FPS", flush=True)
    for folder in ("outputs", "candidates"):
        (cache/folder).mkdir(parents=True, exist_ok=True)
    net = None
    pending = deque()
    start = time.monotonic()
    previous = None
    with ThreadPoolExecutor(3) as pool:
        for i, (group, frame, x) in enumerate(manifest(root), 1):
            key = f"{group}_{frame:04d}"
            path = cache/"candidates"/(key+".npz")
            dest = cache/"outputs"/path.name
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    if (str(z["frame"]) != key or str(z["sha"]) != B_SHA
                            or not np.array_equal(z["observed"], x)):
                        raise ValueError(f"Invalid candidate cache {path}")
                    xyz = z["xyz"]
            else:
                if dest.exists():
                    raise ValueError(f"Missing original candidates for {key}")
                if net is None:
                    net = model()
                seed(sample_seed(group, frame))
                cloud, center, radius = patch_candidates(net, x)
                xyz = cloud[0].T.contiguous().cpu().numpy()*radius + center
            if xyz.shape != (24576, 3) or xyz.dtype != np.float32 or not np.isfinite(xyz).all():
                raise ValueError(f"Invalid patch predictions for {key}")
            if not path.exists():
                save(path, xyz=xyz, observed=x, frame=key, sha=B_SHA)
            pending.append(pool.submit(process, key, x, xyz, dest, group != previous))
            previous = group
            if len(pending) >= 8:
                pending.popleft().result()
            if i == 1 or i % 20 == 0:
                print("B50", i, "/ 732", key, round(time.monotonic()-start, 2), "s", flush=True)
        for future in pending:
            future.result()
    print("Verified 732 frozen B frames", round(time.monotonic()-start, 2), "s", cache, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    run(args.root, args.out)
