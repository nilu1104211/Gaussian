"""One pass per split. All arms share observations, merge, sites and aggregation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np
import torch

from fluid19.common import ROOT, atomic, digest, guard_config, save_json, save_rows, seed, stamp
from fluid19.evaluate import FIELDS, score
from fluid20_cross.inference import selected_indices
from .training import HERE, new_net, point_ops
from frame import anchored_fps, patch_candidates

BLOCK = 20
ARMS = ("PU-CRN", "B_CD", "B", "Refine23")


def load_model(name, path, epoch):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["epoch"] != epoch:
        raise ValueError(f"Unexpected {name} epoch at {path}")
    net = new_net(name)
    net.load_state_dict(record["model"], strict=True)
    return net.eval().requires_grad_(False).cuda()


@torch.inference_mode()
def predict(row, nets, head):
    x = row["x"]
    clouds = {}
    for name, net in nets.items():
        seed(row["seed"])
        cloud, center, radius = patch_candidates(net, x)
        # Retain the B candidates for the complete frozen geometry and direction head.
        xyz = cloud[0].T.contiguous().cpu().numpy()*radius + center
        if xyz.shape != (24576, 3) or not np.isfinite(xyz).all():
            raise ValueError(f"Bad candidates at {name}/{row['id']}")
        clouds[name] = anchored_fps(x, xyz, 8192)
        if name == "B":
            prep = head.prepare(clouds[name], xyz, selected_indices(clouds[name], xyz))
            clouds["Refine23"] = head(prep).numpy()
    if any(not np.array_equal(y[:2048], x) for y in clouds.values()):
        raise ValueError(f"Observed points changed at {row['id']}")
    return clouds


def summarize(data, groups, frames, masks, names, dest):
    seq = np.unique(groups)
    counts = masks.sum(1)
    means = np.stack([data[groups == g].mean(0) for g in seq])
    overall = means.mean(0)
    frame_rows, seq_rows, summary, gains = [], [], [], []
    for j, name in enumerate(names):
        for i, key in enumerate(frames):
            frame_rows.append(dict(model=name, group=groups[i], frame=key, sites=int(counts[i]),
                                   **dict(zip(FIELDS, data[i, j]))))
        for i, group in enumerate(seq):
            seq_rows.append(dict(model=name, group=group, frames=int((groups == group).sum()),
                                 **dict(zip(FIELDS, means[i, j]))))
        summary.append(dict(model=name, frames=len(frames), sequences=len(seq),
                            min_sites=int(counts.min()), total_sites=int(counts.sum()),
                            **dict(zip(FIELDS, overall[j].tolist()))))
        print(dest.name, summary[-1], flush=True)
    for i, j in ((0, 1), (1, 2), (2, 3), (0, 3)):
        a, b = names[i], names[j]
        for k, metric in enumerate(FIELDS):
            delta = means[:, j, k] - means[:, i, k]
            base = overall[i, k]
            gains.append(dict(before=a, after=b, metric=metric, delta_after_minus_before=delta.mean(),
                              percent_reduction=100*(-delta.mean())/base if base else None,
                              better_sequences=int((delta < 0).sum()), sequences=len(seq)))
    for file, rows in (("summary", summary), ("per_frame", frame_rows),
                       ("per_sequence", seq_rows), ("changes", gains)):
        save_rows(dest/f"{file}.csv", rows)


def evaluate(split, rows, dest, models, head, hashes, epochs, workers, check):
    # Write blocks atomically so a restart need not predict already scored frames.
    point_ops._cuda_ops = None
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    names = list(ARMS)
    if (list(models) != names[:-1] or set(hashes) != set(names) or set(epochs) != set(names)
            or split not in ("val", "test") or (check and split != "val")):
        raise ValueError("Invalid four-arm configuration or partition")
    expected = 2 if check else {"val": 810, "test": 732}[split]
    code = stamp([HERE/"frame.py", ROOT/"fluid19/evaluate.py", ROOT/"fluid19/fluid_test.py",
                  ROOT/"fluid18_refine/datasets.py", ROOT/"fluid18_refine/metrics.py",
                  ROOT/"compare/evaluate_pugaussian_protocol.py", ROOT/"fluid20_cross/inference.py",
                  ROOT/"compare/phys_liquid/fluid_test_common.py", ROOT/"compare/phys_liquid/geometry_metrics.py",
                  ROOT/"weld5c_tune/post.py", ROOT/"weld5c_tune/surface_post.py",
                  ROOT/"fluid20_cross/refine.py", ROOT/"fluid21/head.py", ROOT/"refine22/head.py",
                  ROOT/"refine23/head.py", *sorted((ROOT/"fluid_ablation").glob("*.py")),
                  *sorted((ROOT/"fluid20").glob("*.py"))])
    cfg = dict(protocol="fluid-four-arms-v1", dataset="fluid", split=split, frames=expected, check=check,
               merge="anchored 2048+6144 from 24576, no Half", model_order=names,
               aggregation="equal sequences", weights=hashes, epochs=epochs, evaluation_code=code,
               B_CD_selection="fixed epoch matching the frozen B backbone",
               curvature="1024 seeded sites per frame, joint finite mask at three radii")
    guard_config(dest, cfg)
    blocks = dest/"blocks"
    blocks.mkdir(exist_ok=True)
    frames, groups, masks, values = [], [], [], []
    parts = {}
    stream = iter(rows)
    with ThreadPoolExecutor(workers) as pool:
        while True:
            chunk = list(islice(stream, BLOCK))
            if not chunk:
                break
            keys = [r["id"] for r in chunk]
            path = blocks/f"{len(frames):04d}.npz"
            if not path.exists():
                jobs = [pool.submit(score, r, predict(r, models, head)) for r in chunk]
                scores, valid, errors = zip(*(job.result() for job in jobs))
                if any([item["model"] for item in group] != names for group in scores):
                    raise ValueError("Unexpected model order")
                data = np.array([[[item[k] for k in FIELDS] for item in group] for group in scores])
                # Preserve test-site errors for later comparisons without saving point clouds.
                extra = {n: np.stack([e[n] for e in errors]) for n in names} if split == "test" else {}

                def write(tmp):
                    with tmp.open("wb") as f:
                        np.savez_compressed(f, frame=keys, models=names, mask=valid, data=data, **extra)
                atomic(path, write)
            with np.load(path, allow_pickle=False) as z:
                m, v = z["mask"], z["data"]
                if (not np.array_equal(z["frame"], keys) or not np.array_equal(z["models"], names)
                        or m.dtype != np.bool_ or m.shape != (len(chunk), 1024) or m.sum(1).min() < 717
                        or v.shape != (len(chunk), len(names), len(FIELDS)) or not np.isfinite(v).all()):
                    raise ValueError(f"Invalid score block {path}")
                if split == "test":
                    for j, name in enumerate(names):
                        e = z[name]
                        if e.shape != (len(chunk), 3, 1024):
                            raise ValueError(f"Wrong curvature array at {path}")
                        mcfe = [err[:, mask].mean() for err, mask in zip(e, m)]
                        if not np.allclose(mcfe, v[:, j, FIELDS.index("MCFE")], atol=1e-12, rtol=0):
                            raise ValueError(f"Site errors disagree at {path}")
            frames.extend(keys)
            groups.extend(r["group"] for r in chunk)
            values.append(v)
            masks.append(m)
            parts[path.name] = digest(path)
            print(split, len(frames), "/", expected, flush=True)
    if (len(frames) != expected or len(set(frames)) != expected
            or (not check and len(set(groups)) != 10)):
        raise ValueError(f"Incomplete {split} evaluation")
    summarize(np.concatenate(values), np.asarray(groups), frames, np.concatenate(masks), names, dest)
    save_json(dest/"protocol.json", dict(cfg, blocks=parts,
              tables={p.name: digest(p) for p in sorted(dest.glob("*.csv"))}))
