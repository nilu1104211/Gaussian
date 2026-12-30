"""Audit the channel fix against upstream using a matching real query count."""
import hashlib
import json
import numpy as np
import torch

from .run import (OUT, SOURCE, TRAIN, LiGAPU, PUDataset, check, config, get_query_points,
                  local_geometric_integrity_loss, midpoint_interpolate, set_seed, upstream,
                  write_json)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    set_seed(42)
    for name, digest in read(OUT / "upstream.json").items():
        check(hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == digest, name)
    for domain in TRAIN:
        d = OUT / domain
        r = read(d / "result.json")
        check(r["strict_reload"] and r["smoke_only"], domain)
        with np.load(d / "diagnostic.npz", allow_pickle=False) as data:
            for key, n in (("x", 512), ("x4", 2048), ("x16", 8192)):
                y = data[key]
                check(y.shape == (n, 3) and y.dtype == np.float32 and np.isfinite(y).all(), key)
                check(len(np.unique(y, axis=0)) == n, key)
    args = config()
    args.h5_file_path = str(TRAIN["weld"])
    data = PUDataset(args)
    state = torch.load(OUT / "weld/smoke_only.pth", weights_only=True, map_location="cpu")
    original, adapted = upstream(args), LiGAPU(args).cuda()
    for model in (original, adapted):
        model.load_state_dict(state, strict=True)
        model.eval()
    batch = torch.utils.data.default_collate([data[i] for i in range(32)])
    x, y = [z.transpose(1, 2).contiguous().float().cuda() for z in batch[:2]]
    with torch.no_grad():
        pts = midpoint_interpolate(args, x)
        query = get_query_points(pts, args)
        features = original.extract_feature(pts)
        ref = original.regress_distance(pts, query, *features)
        pred = adapted.regress_distance(pts, query, *features)
        torch.testing.assert_close(ref, pred, atol=0, rtol=0)
    # Check whether any missing gradients were introduced by adapting the width.
    # M=64 and B=2 also give exactly 316 channels with upstream's formula.
    original.train()
    small_query = query[:2, :, :64].contiguous()
    dist = original(pts[:2], small_query)
    loss = local_geometric_integrity_loss(args, dist, small_query, y[:2])
    loss.backward()
    absent = {name:p.numel() for name,p in original.named_parameters() if p.grad is None}
    for domain in TRAIN:
        check(absent == read(OUT / domain / "unused.json"), "missing gradients differ")
    result = dict(batch=32, queries=1024, shared_features=True, strict_original_load=True,
                  max_abs_error=float((pred-ref).abs().max()), upstream_no_grad=sum(absent.values()),
                  no_grad_identical=True, both_saved_cascades_valid=True)
    write_json(OUT / "verification.json", result)
    print("PASS", result)


if __name__ == "__main__":
    main()
