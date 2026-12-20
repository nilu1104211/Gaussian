"""Post-selection test comparison, one fixed 4h/5h/8h anchor mask per frame."""
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from weldset import ROOT, BATCH, digest

sys.path[:0] = [str(ROOT / "compare/phys_liquid"), str(ROOT / "compare")]
from evaluate_pugaussian_protocol import point_scores
from fluid_test_common import sample_seed
from geometry_metrics import curvature


def write(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def compare_frame(h, i, predictions):
    key = h["frame"].asstr()[i]
    subset = h["subset"].asstr()[i]
    length = float(h.attrs["L"])
    origin = h.attrs["origin"]
    scale, center = h["scale"][i], h["center"][i]
    area = json.loads(h["row"][i])["area"]
    spacing = np.sqrt(area / 8192) / length
    index = np.sort(
        np.random.default_rng(sample_seed("weld_new", int(key))).choice(8192, 1024, replace=False)
    )

    def physical(points):
        return (points.astype("f8") * scale + center - origin) / length

    def curves(points, sites):
        return np.stack([curvature(points, sites, spacing * factor)[0] for factor in (4, 5, 8)])

    ref = physical(h["scr_reference"][i])
    anchors = ref[index]
    truth = curves(ref, anchors)
    # Preserve comparability with the original 15-model study wherever all new fits exist.
    original = h["original_common_mask"][i].astype(bool)
    mask = original & np.isfinite(truth).all(axis=0)
    values = {}
    rows = []
    for model, y in predictions.items():
        metrics = point_scores(y, h["reference"][i])
        support = physical(y)
        nearest = support[cKDTree(support).query(anchors)[1]]
        values[model] = curves(support, nearest)
        mask &= np.isfinite(values[model]).all(axis=0)
        delta = (np.ptp(support, axis=0) - h["span"][i] / length) * 100
        rows.append(
            dict(
                frame=key,
                subset=subset,
                model=model,
                CD_x1000=metrics["CD"] * 1000,
                HD_x1000=metrics["HD"] * 1000,
                extent_RMSE_percent=np.sqrt(np.mean(delta**2)),
                abs_X_percent=abs(delta[0]),
                abs_Y_percent=abs(delta[1]),
                abs_Z_percent=abs(delta[2]),
                signed_X_percent=delta[0],
                signed_Y_percent=delta[1],
                signed_Z_percent=delta[2],
            )
        )
    n = int(mask.sum())
    for row in rows:
        diff = np.abs(values[row["model"]][:, mask] - truth[:, mask])
        row.update(
            MCFE=float(diff.mean()) if n >= 717 else None,
            common_anchors=n,
            original_anchors=int(original.sum()),
        )
    return rows, mask


def summaries(rows):
    for subset in ("all", "test_selected", "test_related"):
        for model in BATCH:
            part = [r for r in rows if r["model"] == model and (subset == "all" or r["subset"] == subset)]
            valid = [r["MCFE"] for r in part if r["MCFE"] is not None]
            result = dict(
                subset=subset,
                model=model,
                frames=len(part),
                MCFE_valid_frames=len(valid),
                MCFE=float(np.mean(valid)) if valid else None,
            )
            for col in (
                "CD_x1000",
                "HD_x1000",
                "extent_RMSE_percent",
                "abs_X_percent",
                "abs_Y_percent",
                "abs_Z_percent",
            ):
                result[col] = float(np.mean([r[col] for r in part]))
            yield result


def report(data, out, split="test"):
    checkpoints = out
    if split == "test_v2":
        out = out / "v2_replay"
    arrays, orders = {}, {}
    for name in BATCH:
        folder = out / name
        meta = json.loads((folder / "test.json").read_text())
        if (
            meta["split"] != split
            or meta["prediction"] != digest(folder / "predictions.npy")
            or meta["checkpoint"] != digest(checkpoints / name / "best.pth")
        ):
            raise ValueError(f"{name} prediction/checkpoint changed")
        arrays[name] = np.load(folder / "predictions.npy", mmap_mode="r")
        orders[name] = meta["fortran"]
    rows, masks = [], []
    with h5py.File(data / split / "eval_4x.h5") as h:
        for i in range(len(h["frame"])):
            # Match the native prediction's reduction order in the float32 CD calculation.
            preds = {
                name: np.asfortranarray(a[i]) if orders[name][i] else np.ascontiguousarray(a[i])
                for name, a in arrays.items()
            }
            part, mask = compare_frame(h, i, preds)
            rows.extend(part)
            masks.append(mask)
            if (i + 1) % 10 == 0:
                print(f"Scored {i+1}/82", flush=True)
        np.savez_compressed(out / "test_masks.npz", frame=h["frame"][:], mask=masks)
    write(out / "per_frame.csv", rows)
    write(out / "summary.csv", list(summaries(rows)))


if __name__ == "__main__":
    for split in ("test", "test_v2"):
        report(Path(sys.argv[1]), Path(sys.argv[2]), split)
