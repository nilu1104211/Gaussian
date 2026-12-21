"""Score all four predictions on identical sites, separately for each surface and panel."""
import numpy as np
import h5py
from scipy.spatial import cKDTree

from plan import GROUPS, SPLITS, checkpoint, read
from weldset import digest
from score import compare_frame, write

METRICS = (
    "MCFE",
    "CD_x1000",
    "extent_RMSE_percent",
    "HD_x1000",
    "shared_CD_x1000",
    "unseen_x1000",
    "abs_Z_percent",
)
PAIRS = (
    ("L3_on_PU-CRN", "PU-CRN", "PU-CRN_L3"),
    ("L3_on_B", "B_noL3", "B"),
    ("structure_without_L3", "PU-CRN", "B_noL3"),
    ("structure_with_L3", "PU-CRN_L3", "B"),
    ("full_vs_baseline", "PU-CRN", "B"),
)


def frame_rows(h, i, predictions):
    ref = h["reference"][i]
    holdout = np.ones(len(ref), dtype=bool)
    holdout[h["input_indices"][i]] = False
    if holdout.sum() != 6144:
        raise ValueError("Invalid input/reference indices")
    for name, y in predictions.items():
        if not np.isfinite(y).all() or not np.array_equal(y[:2048], h["input"][i]):
            raise ValueError(f"Lost input points or invalid prediction for {name}, row {i}")
    rows, mask = compare_frame(h, i, predictions)
    if mask.sum() < 717:
        raise ValueError(f"Insufficient common sites at row {i}: {mask.sum()}")
    tree = cKDTree(ref)
    for row in rows:
        y = predictions[row["model"]]
        back = cKDTree(y).query(ref)[0] ** 2
        row.update(
            group=h["split_group"].asstr()[i],
            shared_CD_x1000=float(((tree.query(y)[0] ** 2).mean() + back.mean()) * 1000),
            unseen_x1000=float(back[holdout].mean() * 1000),
        )
    return rows, mask


def summarize(rows, epochs):
    by_key = {(r["frame"], r["model"]): r for r in rows}
    frames = sorted({r["frame"] for r in rows})
    if len(frames) != 82 or len(by_key) != len(rows) or len(rows) != 82 * len(GROUPS):
        raise ValueError("Expected one complete paired 82-frame comparison")
    summary, effects = [], []
    for subset in ("all", "test_selected", "test_related"):
        keys = [f for f in frames if subset == "all" or by_key[f, "B"]["subset"] == subset]
        if len(keys) != {"all": 82, "test_selected": 18, "test_related": 64}[subset]:
            raise ValueError("Unexpected test subsets")
        values = {}
        for name, (backbone, l3) in GROUPS.items():
            x = np.array([[by_key[f, name][m] for m in METRICS] for f in keys], dtype=float)
            if not np.isfinite(x).all():
                raise ValueError("Invalid metrics")
            values[name] = x
            summary.append(
                dict(
                    subset=subset,
                    model=name,
                    backbone=backbone,
                    L3=int(l3),
                    epoch=epochs[name],
                    frames=len(keys),
                    **dict(zip(METRICS, x.mean(0))),
                )
            )
        for contrast, old, new in PAIRS:
            a, b = values[old], values[new]
            for i, metric in enumerate(METRICS):
                base, changed = a[:, i].mean(), b[:, i].mean()
                effects.append(
                    dict(
                        subset=subset,
                        contrast=contrast,
                        baseline=old,
                        variant=new,
                        metric=metric,
                        baseline_mean=base,
                        variant_mean=changed,
                        gain_percent=100 * (1 - changed / base) if base else None,
                        wins=int((b[:, i] < a[:, i]).sum()),
                        frames=len(keys),
                    )
                )
    return summary, effects


def report(data, out, fresh, panel, split):
    dest = out / panel / SPLITS[split]
    arrays, epochs = {}, {}
    for name in GROUPS:
        meta = read(dest / name / "test.json")
        path = dest / name / "predictions.npy"
        ckpt = checkpoint(out, name, panel, fresh)
        if (
            meta["split"] != split
            or meta["checkpoint"] != digest(ckpt)
            or meta["prediction"] != digest(path)
            or (panel == "final" and meta["epoch"] != 100)
        ):
            raise ValueError(f"Checkpoint/prediction mismatch in {path}")
        arrays[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        if arrays[name].shape != (82, 8192, 3):
            raise ValueError(f"Wrong shape in {path}")
        epochs[name] = meta["epoch"]
    rows, masks = [], []
    with h5py.File(data / split / "eval_4x.h5") as h:
        for i in range(len(h["frame"])):
            part, mask = frame_rows(h, i, {name: a[i] for name, a in arrays.items()})
            rows.extend(part)
            masks.append(mask)
            if (i + 1) % 10 == 0:
                print(panel, split, f"scored {i+1}/82", flush=True)
        np.savez_compressed(dest / "test_masks.npz", frame=h["frame"].asstr()[:].astype(str), mask=masks)
    summary, effects = summarize(rows, epochs)
    write(dest / "per_frame.csv", rows)
    write(dest / "effects.csv", effects)
    write(dest / "summary.csv", summary)
    for r in summary[:4]:
        print(panel, split, r["model"], "epoch", r["epoch"], "MCFE", round(r["MCFE"], 6))
