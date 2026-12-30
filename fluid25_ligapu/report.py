"""Post-selection CD, extent and multi-scale curvature, using the frozen sites."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from fluid19.common import ROOT, atomic, digest, read, save_json, save_rows, stamp
from fluid19.evaluate import score
from fluid19.fluid_test import load_test
from fluid19.refinement import weld_rows
from fluid22_pair.report import summarize
from .worker import HERE, MODEL, PROTOCOL, prior


def run(domain, out):
    dest, root = out / domain, prior.ROOTS[domain]
    folder = dest / MODEL
    prior.space(dest, 64)
    cfg = read(folder / "config.json")
    selected = read(folder / "selection.json")
    record = read(folder / "test.json")
    frames = prior.Frames(domain, "test", root)
    # At most 69 MiB. Close the file immediately, even on failed integrity checks.
    pred = np.load(folder / "test.npy", allow_pickle=False)
    with (folder / "test_frames.csv").open(encoding="utf-8-sig", newline="") as f:
        detail = list(csv.DictReader(f))
    if (cfg["dataset"] != domain or cfg["model"] != MODEL or cfg["protocol"] != PROTOCOL
            or cfg["train"]["smoke"] or selected["completed_epochs"] != cfg["epochs"]
            or selected["best_epoch"] != record["epoch"]
            or not (digest(folder/"best.pth") == selected["sha256"] == record["checkpoint"])
            or digest(folder/"test.npy") != record["prediction"]
            or digest(folder/"test_frames.csv") != record["scores"]
            or record["frames"] != frames.ids or record["source"] != frames.fingerprint
            or [r["frame"] for r in detail] != frames.ids or [r["group"] for r in detail] != frames.groups
            or pred.shape != (len(frames), 8192, 3) or pred.dtype != np.float32):
        raise ValueError(f"Inconsistent {domain} test records")
    code = stamp([HERE/"report.py", ROOT/"fluid19/evaluate.py", ROOT/"fluid19/fluid_test.py",
                  ROOT/"fluid19/refinement.py", ROOT/"fluid22_pair/report.py",
                  ROOT/"fluid18_refine/metrics.py", ROOT/"compare/phys_liquid/geometry_metrics.py"])
    identity = dict(domain=domain, protocol=PROTOCOL, code=code, frames=len(frames),
                    source=frames.fingerprint, predictions={MODEL:record["prediction"]})
    tables = ("errors.npz", "summary.csv", "per_frame.csv")
    meta = dest / "protocol.json"
    if meta.exists():
        old = read(meta)
        if (old.get("complete") and all(old.get(k) == v for k,v in identity.items())
                and all((dest/f).is_file() and digest(dest/f) == old["tables"].get(f) for f in tables)):
            print(domain, "verified existing metrics")
            return
    save_json(meta, dict(**identity, complete=False))
    rows = load_test(root) if domain == "fluid" else weld_rows(root, "test")
    results, masks, errors, invalid = [], [], [], []
    for i, row in enumerate(rows):
        if (row["id"], row["group"]) != (frames.ids[i], frames.groups[i]):
            raise ValueError("Test geometry order changed")
        try:
            measurement, mask, error = score(row, {MODEL:pred[i]})
        except ValueError as exc:
            if not str(exc).startswith("Fewer than 717 joint curvature sites"):
                raise
            invalid.append(row["id"])
            continue
        if not np.isclose(measurement[0]["CD_x1000"], float(detail[i]["CD_x1000"]), rtol=1e-7, atol=1e-9):
            raise ValueError("CD mismatch at " + row["id"])
        results.extend(measurement)
        masks.append(mask)
        errors.append(error[MODEL])
        if (i+1) % 50 == 0:
            print(domain, "scored", i+1, "/", len(frames), flush=True)
    if invalid or len(results) != len(frames):
        save_json(meta, dict(**identity, complete=False, valid_frames=len(results), below_717=invalid))
        raise ValueError(f"Incomplete geometry coverage. Inspect {meta}")
    summary = summarize(domain, results, [MODEL])
    def write(path):
        with path.open("wb") as f:
            np.savez_compressed(f, frame=frames.ids, mask=np.stack(masks), **{MODEL:np.stack(errors)})
    atomic(dest/"errors.npz", write)
    save_rows(dest/"per_frame.csv", results)
    save_rows(dest/"summary.csv", summary)
    save_json(meta, dict(**identity, complete=True, common_sites=int(np.sum(masks)),
                         mcfe="LiGAPU valid sites only; recompute joint mask for cross-model comparisons",
                         tables={f:digest(dest/f) for f in tables}))
    print(summary[0], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domain", choices=prior.ROOTS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.domain, args.out)
