"""Build PU-CRN's two extensions without installing into the user's environment."""
from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

from fluid24_server.common import ROOT, digest, json_read, write

SOURCE = ROOT / "baseline/3DVision-main/PointUpsampling/PUCRN"
POINT = "pointnet2_ops_lib"
SUFFIXES = {".py", ".h", ".cpp", ".cu"}
# Normalized source manifest of the 32 author files in the project checkout.
EXPECTED = "273738389227d22a96aaf07ace7de88babeb6f1d180146a6f198eb4dad0a93d7"


def files():
    result = [SOURCE / n for n in ("main.py", "model.py", "data.py")]
    for folder in ("utils", "network", "losses", POINT):
        result += sorted(p for p in (SOURCE / folder).rglob("*")
                         if p.suffix in SUFFIXES and "build" not in p.parts)
    return result


def fingerprint():
    # Checkouts on Windows can have CRLF. Hash the same source on both hosts.
    sources = {p.relative_to(SOURCE).as_posix():
               hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for p in files()}
    if hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest() != EXPECTED:
        raise ValueError(f"PU-CRN author sources differ from the pinned checkout at {SOURCE}")
    return sources


def build(cache):
    from torch.utils.cpp_extension import CUDA_HOME
    if not torch.cuda.is_available() or not CUDA_HOME:
        raise RuntimeError("PU-CRN needs CUDA PyTorch and a CUDA toolkit with nvcc")
    arch = ".".join(map(str, torch.cuda.get_device_capability()))
    env = dict(os.environ)
    env["TORCH_CUDA_ARCH_LIST"] = arch
    env.setdefault("MAX_JOBS", "2")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    if os.name == "nt":
        env["PATH"] = str(Path(sys.executable).parent / "Scripts") + os.pathsep + env["PATH"]
        env["NVCC_PREPEND_FLAGS"] = "-D__PRETTY_FUNCTION__=__FUNCSIG__ -std=c++17"
        env["PYTORCH_NVCC"] = "nvcc"
        env["VSLANG"] = "1033"
    nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
    profile = dict(sources=fingerprint(), python=sys.version, torch=str(torch.__version__),
                   cuda=torch.version.cuda, sm=arch, platform=sys.platform,
                   nvcc=subprocess.check_output([str(nvcc), "--version"], text=True).strip())
    stamp = hashlib.sha256(repr(profile).encode()).hexdigest()[:20]
    cache = Path(cache).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / stamp
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            if os.name == "nt":
                env["TMP"] = env["TEMP"] = tmp
            src, lib = Path(tmp) / "src", Path(tmp) / "lib"
            for rel in profile["sources"]:
                if rel.split("/")[0] not in (POINT, "losses"):
                    continue
                target = src / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(SOURCE / rel, target)
            for project in (POINT, "losses"):
                print("PU-CRN author build", project, "sm", arch, flush=True)
                subprocess.run([sys.executable, "-B", "setup.py", "build_ext",
                                "--build-lib", str(lib)], cwd=src / project, env=env, check=True)
            bins = {}
            for key, parent, name in (("fps", lib/"pointnet2_ops", "_ext"),
                                      ("distance", lib, "losses")):
                path, = [parent / (name + s) for s in importlib.machinery.EXTENSION_SUFFIXES
                         if (parent / (name + s)).is_file()]
                bins[key] = dict(file=path.relative_to(lib).as_posix(), sha256=digest(path))
            write(lib/"build.json", dict(profile=profile, binaries=bins))
            lib.rename(dest)
    info = json_read(dest/"build.json")
    if info["profile"] != profile:
        raise RuntimeError("PU-CRN build identity mismatch")
    for entry in info["binaries"].values():
        path = dest / entry["file"]
        if digest(path) != entry["sha256"]:
            raise RuntimeError(f"Modified PU-CRN binary: {path}")
    return dest, info


def _binary(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules[name] = mod
    return mod


def load(cache):
    for key in ("pointnet2_ops", "pointnet2_ops._ext", "losses", "main", "network", "model"):
        if key in sys.modules:
            raise ImportError(f"PU-CRN requires a fresh worker, found {key}")
    dest, info = build(cache)
    bins = info["binaries"]
    fps = _binary("pointnet2_ops._ext", dest / bins["fps"]["file"])
    cd = _binary("losses", dest / bins["distance"]["file"])
    sys.path[:0] = [str(SOURCE), str(SOURCE / POINT)]
    argv = sys.argv
    try:
        sys.argv = argv[:1]
        main = importlib.import_module("main")
    finally:
        sys.argv = argv
    for key, rel in (("main", "main.py"), ("model", "model.py"), ("data", "data.py"),
                     ("network.PUCRN", "network/PUCRN.py"), ("utils.pc_utils", "utils/pc_utils.py"),
                     ("network.operations", "network/operations.py"),
                     ("network.model_loss", "network/model_loss.py"),
                     ("pointnet2_ops.pointnet2_utils", POINT+"/pointnet2_ops/pointnet2_utils.py")):
        if Path(sys.modules[key].__file__).resolve() != SOURCE / rel:
            raise ImportError(f"Shadowed author module {key}")
    utils = sys.modules["pointnet2_ops.pointnet2_utils"]
    if not (main.operations._ext is utils._ext is fps
            and sys.modules["network.model_loss"].losses is cd
            and sys.modules["model"].furthest_point_sample is utils.furthest_point_sample
            and main.operations.furthest_point_sample is utils.furthest_point_sample
            and main.args.up_ratio == 4 and main.args.num_point == 256 and not main.args.jitter):
        raise RuntimeError("PU-CRN must use author FPS, nmdistance and the 4x defaults")
    print("PU-CRN verified", fps.__file__, cd.__file__, flush=True)
    return main, info
