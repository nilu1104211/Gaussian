"""Evaluate selected weights on immutable original test splits and 1,024 GT sites."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from fluid18_refine.metrics import curves, point_scores
from fluid24_server import common as io
from fluid24_server.data import FLUID_ROOT, WELD_ROOT
from fluid24_server.evaluate import reference_rows, table
from .protocol import DOMAINS, LEVELS, average, inputs

METRICS = ("CD_x1000", "MCFE", "extent_RMSE_percent")


def fixed_sites(row):
    # Fluid25 fixed153. Replace failed reference fits using only the reference.
    rng = np.random.default_rng(row["seed"])
    ids = np.sort(rng.choice(8192, 1024, replace=False))
    sr, radii = row["sr"], row["radii"]
    truth = curves(sr, sr[ids], radii)
    bad = ~np.isfinite(truth).all(0)
    if bad.any():
        reserve = rng.permutation(np.setdiff1d(np.arange(len(sr)), ids))
        more = reserve[:max(32, 2 * int(bad.sum()))]
        alt = curves(sr, sr[more], radii)
        good = np.flatnonzero(np.isfinite(alt).all(0))[:bad.sum()]
        if len(good) != bad.sum():
            raise ValueError(f"Cannot fill fixed reference sites for {row['id']}")
        ids[bad], truth[:, bad] = more[good], alt[:, good]
    return sr[ids], truth


def supplement(tree, centers, radius):
    """Fluid25 fallback for a failed predicted fit. Keep the same site."""
    values = np.full(len(centers), np.nan)
    counts = tree.query_ball_point(centers, radius, return_length=True)
    for k in (12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048):
        ix = np.flatnonzero(~np.isfinite(values) & ((counts < k) | ((counts > 2048) & (k == 2048))))
        if not len(ix):
            continue
        distances, ids = tree.query(centers[ix], k=k)
        rad = distances[:, -1]
        valid = rad > 0
        ix, rad, ids = ix[valid], rad[valid], ids[valid]
        if not len(ix):
            continue
        delta = (tree.data[ids] - centers[ix, None, :]) / rad[:, None, None]
        c = delta - delta.mean(1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", c, c) / k
        _, vectors = np.linalg.eigh(cov)
        x, y, z = np.einsum("nki,nij->nkj", delta, vectors[:, :, [1, 2, 0]]).transpose(2, 0, 1)
        a = np.stack([np.ones_like(x), x, y, x*x/2, x*y, y*y/2], axis=2)
        gram = np.einsum("nki,nkj->nij", a, a)
        rhs = np.einsum("nki,nk->ni", a, z)
        e = np.linalg.eigvalsh(gram)
        ok = (e[:, 0] > 0) & (np.sqrt(e[:, -1] / np.maximum(e[:, 0], 1e-30)) < 1e4)
        if not ok.any():
            continue
        _, dx, dy, dxx, dxy, dyy = np.linalg.solve(gram[ok], rhs[ok, :, None])[:, :, 0].T
        h = ((1+dy*dy)*dxx - 2*dx*dy*dxy + (1+dx*dx)*dyy) / (2*(1+dx*dx+dy*dy)**1.5) / rad[ok]
        values[ix[ok]] = abs(h)
    if not np.isfinite(values).all():
        raise ValueError("Unresolved predicted curvature at a fixed site")
    return values


def score(row, sites, truth, cloud):
    xyz = cloud.astype("f8") * row["factor"] + row["offset"]
    tree = cKDTree(xyz)
    near = xyz[tree.query(sites)[1]]
    estimate = curves(xyz, near, row["radii"])
    failed = ~np.isfinite(estimate)
    for j, radius in enumerate(row["radii"]):
        if failed[j].any():
            estimate[j, failed[j]] = supplement(tree, near[failed[j]], radius)
    return dict(CD_x1000=float(point_scores(cloud, row["gt"])["CD"] * 1000),
                MCFE=float(np.abs(estimate - truth).mean()),
                extent_RMSE_percent=float(100 * np.sqrt(np.mean((np.ptp(xyz, axis=0) - row["span"])**2))),
                fallback_fits=int(failed.sum()))


def signature(row, checkpoint):
    h = sha256(checkpoint.encode())
    for k in ("id", "group", "seed", "x", "gt", "sr", "radii", "span", "factor", "offset"):
        h.update(np.ascontiguousarray(row[k]).tobytes())
    return h.hexdigest()


def display_rows():
    root = Path(__file__).parent / "display82"
    if not root.is_dir():
        root = io.ROOT/"fluid26_noise8/display82"
    if not root.is_dir():
        root = io.ROOT/"outputs/fluid25_fixed153"
    geo, anchors = root/"weld_geometry.npz", root/"weld_sites.npz"
    if (io.digest(geo) != "9ecb1f510f18df88e1c037dde6b2a9207eb3939fa45f8a8a0a38c1f74b84cb0f"
            or io.digest(anchors) != "b263aee5480417cc98dc2de4621d206b4f39c49d322927954ffc9f42ec7c1e6e"):
        raise ValueError("Wrong post-hoc reference files")
    with np.load(geo, allow_pickle=False) as g, np.load(anchors, allow_pickle=False) as a:
        if not np.array_equal(g["frame"], a["frame"]):
            raise ValueError("Mismatched display frames")
        arrays = {k: g[k] for k in ("x", "gt", "span")}
        arrays.update({k: a[k] for k in ("sites", "truth", "radii", "factor", "offset", "seed")})
        for i, key in enumerate(g["frame"].tolist()):
            yield dict(id=key, group="posthoc_display82", **{k: v[i] for k, v in arrays.items()})


def evaluate(engine, cfg, folder, checkpoint, display=False):
    domain = cfg["domain"]
    root = FLUID_ROOT if domain == "fluid" else WELD_ROOT
    if display:
        if domain != "weld":
            raise ValueError("Post-hoc display is weld only")
        folder = folder/"display82"
    split = "posthoc_display82" if display else "test"
    refs = display_rows() if display else reference_rows(domain, root)
    rows, seen = [], set()
    for i, row in enumerate(refs):
        key = row["id"]
        if key in seen:
            raise ValueError(f"Duplicate test frame {key}")
        seen.add(key)
        stamp = signature(row, checkpoint) if not display else sha256((key+checkpoint).encode()).hexdigest()
        cache = folder/"scores"/f"{i:04d}.json"
        if cache.exists():
            saved = io.json_read(cache)
            if saved["stamp"] != stamp or list(saved["results"]) != list(LEVELS):
                raise ValueError(f"Changed test reference or weights at {cache}")
            results = saved["results"]
        else:
            sites, truth = (row["sites"], row["truth"]) if display else fixed_sites(row)
            results = {}
            for label, x in inputs(domain, key, row["x"], "test").items():
                pred = engine.infer(x, int(row["seed"]))
                results[label] = score(row, sites, truth, pred)
            io.write(cache, dict(stamp=stamp, frame=key, results=results))
        for label, metrics in results.items():
            rows.append(dict(domain=domain, split=split, model=cfg["model"], frame=key, group=row["group"],
                             noise=label, **metrics))
        if (i+1) % 25 == 0:
            print("test frames", i+1, flush=True)
    if len(seen) != DOMAINS[domain][2] or (domain == "fluid" and len({r["group"] for r in rows}) != 10):
        raise ValueError("Incomplete test set")
    summary = []
    for level in LEVELS:
        part = [r for r in rows if r["noise"] == level]
        means = average(domain, [r["group"] for r in part], [[r[k] for k in METRICS] for r in part])
        summary.append(dict(domain=domain, split=split, model=cfg["model"], scale=4, frames=len(part), noise=level,
                            **dict(zip(METRICS, means.tolist())), fallback_fits=sum(r["fallback_fits"] for r in part)))
    table(folder/"frames.csv", rows)
    table(folder/"summary.csv", summary)
    io.write(folder/"test.json", dict(sha256=checkpoint, summary=summary))
    print("TEST OK", summary, flush=True)
