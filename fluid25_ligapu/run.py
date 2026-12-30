"""Small local GPU checks. Each domain starts with a fresh LiGAPU model."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

from .prepare import OUT, ROOT, RUNTIME, SOURCE, prepare, model_args as config

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
prepare()

import h5py
import numpy as np
import torch
import torch_geometric
import torch_cluster
import torch_sparse
import torch_scatter
from dataset.dataset import PUDataset
from models.ligapu import LiGAPU
from models.pointops.functions.pointops import pointops_cuda
from models.utils import (get_query_points, local_geometric_integrity_loss,
                          midpoint_interpolate, normalize_point_cloud, set_seed)
import test as inference

TRAIN = {
    "weld": ROOT / "compare/phys-liquid-runs/fluid19-v1/prepared/train.h5",
    "fluid": ROOT / "tmp/pufm_fluid12_diagnostic/fullbatch/train.h5",
}


def check(condition, what):
    if not condition:
        raise RuntimeError(what)


def stats(values):
    flat = torch.cat([p.detach().reshape(-1) for p in values])
    check(torch.isfinite(flat).all(), "nonfinite weight or gradient")
    return flat


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")


def upstream(args):
    spec = importlib.util.spec_from_file_location("upstream_ligapu", SOURCE / "models/ligapu.py")
    orig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)
    return orig.LiGAPU(args).cuda()


def parity(args):
    # Use the same extracted features so GPU scatter does not affect the test.
    a, b = upstream(args).eval(), LiGAPU(args).cuda().eval()
    b.load_state_dict(a.state_dict(), strict=True)
    for model in (a, b):
        model.requires_grad_(False)
    pts = torch.randn(2, 3, 64, device="cuda")
    features = a.extract_feature(pts)
    query = (pts + 0.02 * torch.randn_like(pts)).requires_grad_(True)
    def evaluate(model):
        pred = model.regress_distance(pts, query, *features)
        return pred, torch.autograd.grad(pred.sum(), query)[0]
    p, g = evaluate(a)
    q, h = evaluate(b)
    torch.testing.assert_close(p, q, rtol=0, atol=0)
    torch.testing.assert_close(g, h, rtol=1e-5, atol=1e-7)
    check(g.abs().max() > 0, "zero query gradient")
    return dict(batch=2, queries=64, channels=b.csa_regressor.mlp_0.in_channels,
                params=sum(x.numel() for x in b.parameters()), state_dict_strict=True,
                distance_max_error=float((p-q).detach().abs().max()),
                gradient_max_error=float((g-h).abs().max()))


def train_steps(model, args, batches):
    dataset = PUDataset(args)
    check(sum(batches) <= len(dataset), "too few training patches")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    model.train()
    rows, start = [], 0
    for batch in batches:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        x, gt, _ = torch.utils.data.default_collate([dataset[i] for i in range(start, start+batch)])
        start += batch
        x, gt = [p.transpose(1, 2).contiguous().float().cuda() for p in (x, gt)]
        opt.zero_grad(set_to_none=True)
        before = stats(model.parameters())
        mid = midpoint_interpolate(args, x)
        query = get_query_points(mid, args)
        pred = model(mid, query)
        check(pred.shape == (batch, 1, 1024), str(pred.shape))
        loss = local_geometric_integrity_loss(args, pred, query, gt)
        check(torch.isfinite(loss), "nonfinite loss")
        loss.backward()
        grads = {k:p.grad for k,p in model.named_parameters() if p.grad is not None}
        grad_norm = stats(grads.values()).norm().item()
        for key in ("v_mlp.", "glu_scalar.", "glu_vector.", "channel_attention.", "spatial_attention."):
            check(stats(v for k,v in grads.items() if key in k).abs().max() > 0,
                  f"no signal in {key}")
        opt.step()
        change = (stats(model.parameters()) - before).abs().max().item()
        check(change > 0, "optimizer did not update weights")
        row = dict(batch=batch, loss=loss.item(), grad_norm=grad_norm, max_update=change,
                   peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1),
                   seconds=round(time.perf_counter()-t0, 3))
        rows.append(row)
        print("train", row, flush=True)
    unused = {k:p.numel() for k,p in model.named_parameters() if p.grad is None}
    for name in unused:
        check(any(s in name for s in (".conv_bottle.", ".convs.2.attn_vector.",
                                       ".convs.2.glu_vector.")), f"unexpected missing gradient {name}")
    return rows, unused


def cascade(domain, model, args, folder):
    inputs = ROOT / "outputs/fluid25_x16" / domain / "inputs"
    row = json.loads((inputs / "index.json").read_text(encoding="utf-8"))["rows"][0]
    with np.load(inputs / "00000.npz", allow_pickle=False) as f:
        points = f["x"]
    check(hashlib.sha256(points.tobytes()).hexdigest() == row["subset_sha"], "wrong 512 input")
    arrays, results = {"x":points}, []
    x = torch.from_numpy(points).T[None].contiguous().cuda()
    model.eval()
    for rate in (4, 16):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        patch, center, scale = normalize_point_cloud(x)
        # The author differentiates through query coordinates for 10 updates.
        y = inference.pcd_upsample(args, model, patch)
        x = (center + y * scale).detach()
        array = x[0].T.contiguous().cpu().numpy()
        check(array.shape == (512*rate, 3) and np.isfinite(array).all(), "bad prediction")
        unique = len(np.unique(array, axis=0))
        check(unique == len(array), f"unexpected duplicate points {unique}/{len(array)}")
        arrays[f"x{rate}"] = array
        record = dict(frame=row["id"], rate=rate, count=len(array), unique=unique,
                      peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1),
                      seconds=round(time.perf_counter()-t0, 3))
        results.append(record)
        print("inference", record, flush=True)
    np.savez(folder / "diagnostic.npz", **arrays)
    return results


def run(domain, batches, seed):
    args = config()
    args.seed = seed
    args.h5_file_path = str(TRAIN[domain])
    folder = OUT / domain
    folder.mkdir(exist_ok=True)
    with h5py.File(args.h5_file_path) as h:
        check(h.attrs["split"] == "train", "expected training-only data")
        size = len(h["poisson_256"])
    set_seed(seed)
    print(domain, size, "training patches available", flush=True)
    model = LiGAPU(args).cuda()
    steps, unused = train_steps(model, args, batches)
    write_json(folder / "unused.json", unused)
    checkpoint = folder / "smoke_only.pth"
    torch.save(model.state_dict(), checkpoint)
    loaded = LiGAPU(args).cuda()
    loaded.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    loaded_state = loaded.state_dict()
    for k, v in model.state_dict().items():
        check(torch.equal(loaded_state[k], v), f"checkpoint mismatch at {k}")
    del model
    result = dict(domain=domain, smoke_only=True, seed=seed, h5=args.h5_file_path, steps=steps,
                  num_points=args.num_points, lr=args.lr, iterations=args.num_iterations,
                  params=sum(p.numel() for p in loaded.parameters()), no_grad_params=sum(unused.values()),
                  strict_reload=True, inference=cascade(domain, loaded, args, folder))
    write_json(folder / "result.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["weld", "fluid", "both"], default="both")
    parser.add_argument("--batches", nargs="+", type=int, default=[2, 8, 2, 8])
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    check(min(options.batches) >= 2, "SEBlock training requires at least two patches")
    check(Path(inference.__file__).resolve() == RUNTIME / "test.py", "wrong inference module")
    set_seed(options.seed)
    info = dict(python=sys.version, exe=sys.executable, gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda, pointops=pointops_cuda.__file__,
                pyg=torch_geometric.__version__, knn_graph="torch_geometric.nn.knn_graph",
                cluster=torch_cluster.__version__, scatter=torch_scatter.__version__,
                sparse=torch_sparse.__version__, parity=parity(config()))
    print(info["parity"], flush=True)
    write_json(OUT / "environment.json", info)
    for domain in (TRAIN if options.domain == "both" else [options.domain]):
        run(domain, options.batches, options.seed)
    print("PASS", OUT, flush=True)


if __name__ == "__main__":
    main()
