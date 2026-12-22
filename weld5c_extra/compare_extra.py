"""Re-score 82 complete weld frames on one common curvature mask per comparison."""
import argparse
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial import cKDTree

from extra_plan import DEFAULTS, OUT, RUNS, add_models, data_root, read, selected
from weldset import digest, verify
from score import compare_frame, write

OLD = ("PU-CRN", "PointPAD", "PSCU", "PUFM", "B")
VARIANTS = ("B_half", "B_half_cover", "B_half_cover_proj")
METRICS = ("CD_x1000", "HD_x1000", "extent_RMSE_percent", "unseen_x1000",
           "abs_X_percent", "abs_Y_percent", "abs_Z_percent")


def sources(names, split, existing):
    specs = {}
    for name in (OLD if existing else ()) + tuple(names):
        base = RUNS / "weld5c-v1" if name in OLD else OUT
        arm = base / name
        folder = arm if split == "test" else base / "v2_replay" / name
        status = read(arm / "status.json")
        meta = read(folder / "test.json")
        checkpoint = digest(arm / "best.pth")
        if (status["state"] != "completed" or status["epoch"] != 100
                or status["best_epoch"] != meta["epoch"] or checkpoint != meta["checkpoint"]):
            raise ValueError(f"Unverified checkpoint for {name}")
        if name not in OLD:
            pick = read(arm / "selection.json")
            if pick["epoch"] != meta["epoch"] or pick["checkpoint"] != checkpoint:
                raise ValueError(f"Selection changed for {name}")
        specs[name] = (folder / "predictions.npy", meta, meta["epoch"])
    if existing:
        if split != "test":
            raise ValueError("The archived projected B comparison is available only for test")
        for name in VARIANTS:
            tune = name == "B_half_cover"
            base = RUNS / ("weld5c-tune-v1" if tune else "weld5c-proj-v1")
            folder = base / "predictions/test" if tune else RUNS / "weld5c-proj-v1-review/test82/predictions"
            path = folder / (name + "_cd.npy")
            meta = read(path.with_suffix(".json"))
            pick = read(base / name / "selection.json")["cd"]
            if (meta["merge"] != "anchored" or meta["half"] or pick["sha256"] != meta["checkpoint"]
                    or digest(base / name / pick["checkpoint"]) != pick["sha256"]):
                raise ValueError(f"Changed B configuration for {name}")
            specs[name] = (path, dict(meta, fortran=[False] * 82), pick["epoch"])
    for path, meta, epoch in specs.values():
        if (meta["split"] != split or len(meta["fortran"]) != 82 or not 1 <= epoch <= 100
                or digest(path) != meta["prediction"]):
            raise ValueError(f"Changed prediction in {path}")
    return specs


def open_arrays(specs):
    arrays = {}
    for name, (path, meta, epoch) in specs.items():
        y = np.load(path, mmap_mode="r")
        if y.shape != (82, 8192, 3) or y.dtype != np.float32 or not np.isfinite(y).all():
            raise ValueError(f"Invalid 82-frame output for {name}")
        arrays[name] = (y, meta["fortran"], epoch)
    return arrays


def one(h, i, arrays):
    predictions = {name: np.asfortranarray(y[i]) if order[i] else np.ascontiguousarray(y[i])
                   for name, (y, order, _) in arrays.items()}
    rows, mask = compare_frame(h, i, predictions)
    ref = h["reference"][i]
    held = np.ones(8192, dtype=bool)
    held[h["input_indices"][i]] = False
    if held.sum() != 6144:
        raise ValueError("Expected 6144 held-out points")
    for r in rows:
        name = r["model"]
        y = predictions[name]
        if name in VARIANTS + ("B",) and not np.array_equal(y[:2048], h["input"][i]):
            raise ValueError(f"Missing original observations in {name}")
        unseen = cKDTree(y).query(ref[held])[0]
        r.update(epoch=arrays[name][2], group=h["split_group"].asstr()[i],
                 unseen_x1000=1000 * (unseen ** 2).mean())
    return rows, mask


def summaries(rows, names):
    for subset in ("all", "test_selected", "test_related"):
        for name in names:
            part = [r for r in rows if r["model"] == name and (subset == "all" or r["subset"] == subset)]
            valid = [r["MCFE"] for r in part if r["MCFE"] is not None]
            yield dict(subset=subset, model=name, epoch=part[0]["epoch"], frames=len(part),
                       MCFE_valid_frames=len(valid), min_sites=min(r["common_anchors"] for r in part),
                       MCFE=float(np.mean(valid)) if valid else None,
                       **{k: float(np.mean([r[k] for r in part])) for k in METRICS})


def report(data, names, split="test", existing=False):
    specs = sources(names, split, existing)
    arrays = open_arrays(specs)
    folder = OUT if split == "test" else OUT / "v2_replay"
    if existing:
        folder = folder / "combined"
    if tuple(names) != DEFAULTS:
        folder = folder / ("subset_" + "_".join(names))
    rows, masks = [], []
    with h5py.File(data / split / "eval_4x.h5") as h:
        frames = h["frame"][:]
        if len(frames) != 82 or len(set(frames)) != 82:
            raise ValueError("Incomplete evaluation set")
        for i in range(82):
            part, mask = one(h, i, arrays)
            rows.extend(part)
            masks.append(mask)
            if (i + 1) % 10 == 0:
                print(split, "scored", i + 1, "/82", flush=True)
    table = list(summaries(rows, arrays))
    for row in table:
        if row["subset"] == "all":
            print(row, flush=True)
            if row["MCFE_valid_frames"] != 82:
                print("WARNING: MCFE excludes frames with fewer than 717 common sites.", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "test_masks.npz", frame=frames, mask=masks)
    write(folder / "per_frame.csv", rows)
    write(folder / "summary.csv", table)
    print("Results", folder / "summary.csv", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--with-existing", action="store_true",
                   help="Use local test archives for the original five and all three CD-selected B variants")
    add_models(p)
    args = p.parse_args()
    data = data_root(args.data)
    verify(data)
    report(data, selected(args), existing=args.with_existing)


if __name__ == "__main__":
    main()
