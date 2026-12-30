"""Build a minimal, inspectable LiGAPU runtime from the local upstream tree."""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "upstream"
OUT = ROOT / "outputs/fluid25_ligapu"
RUNTIME = OUT / "source"
DEPS = OUT / "deps"
FILES = """
args/pu1k_args.py args/utils.py dataset/dataset.py dataset/utils.py
models/__init__.py models/FeatureExtractor.py models/CSARegressor.py
models/ligapu.py models/utils.py
models/pointops/functions/pointops.py models/deltatools/__init__.py
models/deltatools/geometry/__init__.py models/deltatools/geometry/operators.py
models/deltatools/geometry/connection.py models/deltatools/geometry/utils.py
models/deltatools/geometry/grad_div_mls.py test.py
""".split()


def replace_one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected upstream revision at {old!r}")
    return text.replace(old, new)


def adapt(name, text):
    if name == "models/utils.py":
        # The local geometric integrity loss uses KNN only. Do not import the
        # unused Chamfer wrapper, whose import can start a CUDA compilation.
        text = replace_one(text, "from models.Chamfer3D.dist_chamfer_3D import chamfer_3DDist\n", "")
        text = replace_one(text, "chamfer_dist = chamfer_3DDist()\n", "")
    elif name == "models/pointops/functions/pointops.py":
        # Replace only the import/JIT block. Keep the original CUDA wrappers.
        start = text.index("try:\n    import pointops_cuda\nexcept ImportError:")
        end = text.index("class FurthestSampling(Function):", start)
        text = (text[:start] + "from fluid25_ligapu.runtime import load_pointops\n"
                "pointops_cuda = load_pointops()\n\n\n" + text[end:])
    elif name == "models/deltatools/geometry/__init__.py":
        # geodesicFPS needs an unrelated extension. The paper code calls PointOps FPS.
        text = replace_one(text, "from .fps import *", "")
    elif name == "models/ligapu.py":
        text = replace_one(text, "int(query_pts.shape[-1] / agg_feats.shape[0] * 10 - 4)",
                           "self.csa_regressor.mlp_0.in_channels")
    elif name == "test.py":
        text = replace_one(text, "from models.LiGAPU import", "from models.ligapu import")
        text = replace_one(text, "P2PNet(args)", "LiGAPU(args)")
        # The local runner only uses the author's pcd_upsample and pcd_update.
        text = replace_one(text, "import open3d as o3d", "")
        text = replace_one(text, "def test(args):", "def test(args):\n    import open3d as o3d")
    ast.parse(text, filename=name)
    return text


def prepare(out=OUT, *, local_deps=True):
    runtime = out / "source"
    manifest, diff = {}, []
    for name in FILES:
        src = SOURCE / name
        original = src.read_text(encoding="utf-8-sig")
        result = adapt(name, original)
        target = runtime / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(result.encode("utf-8"))
        manifest[name] = hashlib.sha256(src.read_bytes()).hexdigest()
        block = difflib.unified_diff(original.splitlines(True), result.splitlines(True),
                                     "a/" + name, "b/" + name)
        diff.extend(line if line.endswith("\n") else line + "\n" for line in block)
    (out / "changes.diff").write_bytes("".join(diff).encode("utf-8"))
    (out / "upstream.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sys.path[:0] = ([str(DEPS)] if local_deps else []) + [str(runtime), str(ROOT)]
    return runtime


def model_args():
    """Read the published defaults without consuming the launcher's arguments."""
    from args.pu1k_args import parse_pu1k_args
    old = sys.argv
    try:
        sys.argv = [old[0]]
        args = parse_pu1k_args()
    finally:
        sys.argv = old
    args.num_points = 256
    args.up_rate = 4
    args.double_4X = False
    return args


if __name__ == "__main__":
    prepare()
    print(RUNTIME)
