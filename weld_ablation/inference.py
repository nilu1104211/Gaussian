"""Frozen PU25, B75 and Refine23 plus the newly selected CD-only control."""
from __future__ import annotations

import math
import numpy as np
import torch

from compare.phys_liquid.fluid_test_common import sample_seed
from fluid19.common import (OUTPUT, PROTOCOL, ROOT, digest, guard_config, read, save_json,
                            seed, stamp)
from fluid19.data19 import read_frames
from refine23.head import load_head
from weld21 import backbone
from .evaluation import ARMS, evaluate
from .training import B_SOURCE, load_checkpoint

PU_PATH = OUTPUT/"weld/PU-CRN/best.pth"
HEAD_PATH = OUTPUT.parent/"refine23-v1/weld/refine/best.pth"
PU_SHA = "19c8d34299514512530e72a4a37375e085fcb25e7803fd9f80855fe3b66f1f72"
HEAD_SHA = "803a51d8e5d8960d7de359d3e21b47d2fe752a6f84c55cf0407069b89b69b10f"
TABLES = ("summary.csv", "per_frame.csv", "per_group.csv", "changes.csv", "errors.npz")


def references():
    for path, sha in ((PU_PATH, PU_SHA), (HEAD_PATH, HEAD_SHA)):
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f"Missing or changed reference checkpoint: {path}")
    b = backbone.load_backbone()  # includes the B75 digest check and the original kernel settings
    from network.PUCRN import CRNet
    pu_state = load_checkpoint(PU_PATH)
    cfg = pu_state["config"]
    if (cfg["protocol"] != PROTOCOL or cfg["dataset"] != "weld" or cfg["smoke"]
            or cfg["model"] != "PU-CRN" or pu_state["epoch"] != 25):
        raise ValueError("Expected the Fluid19 weld PU-CRN epoch 25")
    pu = CRNet("crn")
    pu.load_state_dict(pu_state["model"], strict=True)
    head = load_head(HEAD_PATH, "weld")
    print("Loaded frozen PU25, B75, Refine23 (weld epoch 1 with frozen Weld21)", flush=True)
    return pu.eval().requires_grad_(False).cuda(), b, head


@torch.inference_mode()
def predictions(frames, refs, selected):
    from fluid10_direction import build_net
    from frame import patch_candidates, merge_frame

    pu, b, head = refs
    cd = build_net("B")
    cd.load_state_dict(selected["model"], strict=True)
    cd.eval().requires_grad_(False).cuda()
    x, _, keys = frames
    clouds = {arm: np.empty((len(keys), 8192, 3), dtype=np.float32) for arm in ARMS}
    for i, key in enumerate(keys):
        frame_seed = sample_seed("weld_new", int(key))
        for name, net in (("PU-CRN", pu), ("B_CD", cd)):
            seed(frame_seed)
            candidates = patch_candidates(net, x[i])
            if candidates[0].shape != (1, 3, 24576):
                raise ValueError("Expected 24 overlapping patches of 1024 candidates")
            clouds[name][i] = merge_frame(x[i], candidates, "anchored")
        seed(frame_seed)
        triple = backbone.predict(b, x[i])
        clouds["B"][i] = triple[0]
        clouds["Refine23"][i] = head(head.prepare(*triple)).numpy()
        if (i+1) % 10 == 0 or i+1 == len(keys):
            print("predicted all four arms", i+1, "/", len(keys), flush=True)
    return clouds


def evaluate_split(root, out, split, refs, selected, rec, workers, check=False):
    if split not in ("val", "test") or (check and split != "val") or selected["config"]["smoke"] != check:
        raise ValueError("Invalid partition or checkpoint mode")
    frames = read_frames(root, split)
    if check:
        frames = tuple(x[:2] for x in frames)
    code = stamp([ROOT/p for p in (
        "weld_ablation/evaluation.py", "weld_ablation/inference.py", "fluid19/evaluate.py",
        "fluid19/refinement.py", "fluid18_refine/metrics.py", "fluid18_refine/datasets.py",
        "compare/phys_liquid/geometry_metrics.py", "weld21/backbone.py", "refine23/head.py",
        "refine22/head.py", "fluid21/head.py", "fluid20_cross/inference.py", "fluid20_cross/refine.py",
        "fluid20/refine.py", "fluid20/features.py", "fluid20/simple.py",
        "weld5c_tune/post.py", "weld5c_tune/surface_post.py")])
    cfg = dict(protocol="weld-four-arms-v1", dataset="weld", split=split, smoke=check, code=code,
               frames=len(frames[2]), roster=frames[2], surface=digest(root/split/"eval_4x.h5"),
               epochs={"PU-CRN":25, "B_CD":rec["best_epoch"], "B":75, "Refine23":1},
               checkpoints={"PU-CRN":PU_SHA, "B_CD":rec["sha256"], "B":backbone.B_SHA, "Refine23":HEAD_SHA},
               b_source=B_SOURCE, merge="anchored FPS, 2048 observed + 6144 new, no Half",
               pu_selection="historical validation with native FPS, frozen before anchored inference",
               aggregation="equal frames", mcfe="original mask intersected with all four arms at 4h/5h/8h")
    guard_config(out, cfg)
    protocol = out/"protocol.json"
    if protocol.is_file():
        saved = read(protocol)
        if saved["config"] != cfg or any(saved["tables"][p] != digest(out/p) for p in TABLES):
            raise ValueError(f"Previously finished table changed: {out}")
        print(split, "already verified", flush=True)
        return
    print("Joint evaluation", split, cfg["frames"], flush=True)
    clouds = predictions(frames, refs, selected)
    summary = evaluate(root, out, clouds, workers, check, split=split)
    for row in summary:
        print(split, row, flush=True)
    if split == "val":
        score = next(r["CD_x1000"] for r in summary if r["model"] == "B_CD")
        if not math.isclose(score, rec["best_cd"], abs_tol=1e-7, rel_tol=1e-6):
            raise ValueError(f"Reloaded B_CD validation CD {score} differs from selection {rec['best_cd']}")
    save_json(protocol, dict(config=cfg, summary=summary, tables={p:digest(out/p) for p in TABLES}))
