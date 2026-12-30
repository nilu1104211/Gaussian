"""Reuse existing PointOps libraries. Never build or install anything here."""
import importlib
import importlib.util
import os
from pathlib import Path
import sys

import torch


def cache_paths():
    if os.environ.get("TORCH_EXTENSIONS_DIR"):
        yield Path(os.environ["TORCH_EXTENSIONS_DIR"]) / "pufm_pointops/pufm_pointops.so"
    if sys.platform.startswith("linux") and torch.version.cuda:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        tag = f"py{sys.version_info.major}{sys.version_info.minor}_cu{torch.version.cuda.replace('.', '')}"
        yield base / "torch_extensions" / tag / "pufm_pointops/pufm_pointops.so"


def load_pointops():
    try:
        ops = importlib.import_module("pointops_cuda")
    except (ImportError, OSError) as exc:
        candidates = list(cache_paths())
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise ImportError(f"No installed PointOps or cached PUFM extension in {candidates}. "
                              "Automatic compilation is disabled.") from exc
        spec = importlib.util.spec_from_file_location("pufm_pointops", path)
        ops = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ops)
    for name in ("knnquery_heap_cuda", "furthestsampling_cuda"):
        if not hasattr(ops, name):
            raise ImportError(f"{ops.__file__} lacks {name}")
    return ops
