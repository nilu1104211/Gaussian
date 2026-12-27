"""Joint post-selection evaluation at the original Fluid19 curvature sites."""
from __future__ import annotations

import argparse
import csv
import numpy as np

from fluid19.common import atomic, digest, read, save_json, save_rows, stamp, ROOT
from fluid19.evaluate import score
from fluid19.fluid_test import load_test
from fluid19.refinement import weld_rows
from fluid22_pair.report import summarize
from .worker import MODELS, PROTOCOL, OUT, ROOTS, Frames, space, HERE

TABLES = ("errors.npz", "per_frame.csv", "summary.csv")


def load_result(folder, model, data):
    cfg = read(folder/"config.json")
    selected = read(folder/"selection.json")
    record = read(folder/"test.json")
    # The pair fits in CPU memory (under 140 MiB). Do not keep file handles
    # open across score failures or prevent atomic replacements on Windows.
    pred = np.load(folder/"test.npy", allow_pickle=False)
    with (folder/"test_frames.csv").open(encoding="utf-8-sig") as f:
        detail = list(csv.DictReader(f))
    if (cfg["protocol"] != PROTOCOL or cfg["model"] != model or cfg["dataset"] != data.domain
            or selected["completed_epochs"] != cfg["epochs"] or cfg["train"]["smoke"]
            or record["frames"] != data.ids or record["source"] != data.fingerprint
            or [r["frame"] for r in detail] != data.ids or [r["group"] for r in detail] != data.groups
            or record["epoch"] != selected["best_epoch"] or record["checkpoint"] != selected["sha256"]
            or digest(folder/"best.pth") != selected["sha256"]
            or digest(folder/"test.npy") != record["prediction"]
            or digest(folder/"test_frames.csv") != record["scores"]
            or pred.shape != (len(data), 8192, 3) or pred.dtype != np.float32):
        raise ValueError(f"Inconsistent test results for {model}")
    return pred, detail, record["prediction"]


def run(domain):
    dest = OUT/domain
    space(dest, 120)
    root = ROOTS[domain]
    data = Frames(domain, "test", root)
    arrays, cds, hashes = {}, {}, {}
    for name in MODELS:
        arrays[name], cds[name], hashes[name] = load_result(dest/name, name, data)
    code = stamp([HERE/"report.py", ROOT/"fluid19/evaluate.py", ROOT/"fluid19/fluid_test.py",
                  ROOT/"fluid19/refinement.py", ROOT/"fluid22_pair/report.py",
                  ROOT/"fluid18_refine/metrics.py", ROOT/"compare/phys_liquid/geometry_metrics.py"])
    meta = dest/"protocol.json"
    identity = dict(domain=domain, protocol=PROTOCOL, code=code, predictions=hashes,
                    frames=len(data), source=data.fingerprint)
    if meta.exists():
        rec = read(meta)
        if (rec.get("complete") and all(rec.get(k) == v for k,v in identity.items())
                and all((dest/k).is_file() and digest(dest/k) == rec["tables"].get(k) for k in TABLES)):
            print("Joint report already complete", domain)
            return
    save_json(meta, dict(**identity, complete=False))
    rows = load_test(root) if domain == "fluid" else weld_rows(root, "test")
    detail, masks, problems = [], [], []
    errors = {name: [] for name in arrays}
    for i, row in enumerate(rows):
        if row["id"] != data.ids[i] or row["group"] != data.groups[i]:
            raise ValueError(f"Unexpected geometry order at frame {i}")
        try:
            result, mask, err = score(row, {name: arr[i] for name, arr in arrays.items()})
        except ValueError as exc:
            if not str(exc).startswith("Fewer than 717 joint curvature sites"):
                raise
            problems.append(row["id"])
            print("Insufficient joint sites:", row["id"], flush=True)
            continue
        for entry in result:
            name = entry["model"]
            if not np.isclose(float(cds[name][i]["CD_x1000"]), entry["CD_x1000"], rtol=1e-7, atol=1e-9):
                raise ValueError("Frame-level CD mismatch")
            errors[name].append(err[name])
        detail.extend(result)
        masks.append(mask)
        if (i+1) % 50 == 0:
            print(domain, "scored", i+1, "/", len(data), flush=True)
    if problems or len(masks) != len(data):
        save_json(meta, dict(**identity, complete=False, below_717=problems, valid_frames=len(masks)))
        raise ValueError(f"Incomplete test coverage, no partial means. Inspect {meta}")
    summary = summarize(domain, detail, arrays)
    def write(path):
        with path.open("wb") as f:
            np.savez_compressed(f, frame=data.ids, mask=np.stack(masks), **errors)
    atomic(dest/"errors.npz", write)
    save_rows(dest/"per_frame.csv", detail)
    save_rows(dest/"summary.csv", summary)
    save_json(meta, dict(**identity, complete=True, common_sites=int(np.sum(masks)),
                         mcfe="Fluid19 joint valid sites for these two networks",
                         tables={k: digest(dest/k) for k in TABLES}))
    for row in summary:
        print(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("domain", choices=ROOTS)
    run(p.parse_args().domain)
