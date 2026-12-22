"""Validation only. Score all 40 candidates and five frozen controls on one mask per frame."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import os
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import h5py
import numpy as np

import experiment as exp
import assess
from picks import CHOICES
from report import METRICS, frame_rows
from score import write


VAL_SHA = "8b79dc216f81148b68980c3695468dc93a6686932bb839b7afaefde36c9d83d2"
REF_FILE = "weld18_refs.npz"
# Historical choices are frozen, never eligible for re-selection. Hash the original .npy
# bytes inside the zip, so the server can authenticate them without any old checkpoints.
REFS = {
    "B60": (60, "d0d8b9ca3bbe7ca60b679f5e3232b90e092aa242c14dfd63801ff92f215240cf"),
    "PU25": (25, "26961ac891f33dfb689ee1f0de783152bbd216fca10c829211186366c72d5734"),
    "E0_joint": (40, "9b280745cfbeaf6b56f9f93d58a15362fc4dc37606f7e4c581ff3aaa8e77b480"),
    "E0_cd": (50, "6d36694264267599f0867446379a93e01649173030a5e453761911ddde01425d"),
    "E0_100": (100, "0ca6aee569054b2a20eeec074cdcede7ad017d60593405faafd977a66e876eef"),
}
SHAPE = (81, 8192, 3)
EXTENT = ("abs_X_percent", "abs_Y_percent", "signed_X_percent", "signed_Y_percent", "signed_Z_percent")


def _validate_archive(path):
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(f"{tag}.npy" for tag in REFS):
            raise ValueError(f"Unexpected validation references in {path}")
        for tag, (_, expected) in REFS.items():
            if hashlib.sha256(archive.read(f"{tag}.npy")).hexdigest() != expected:
                raise ValueError(f"Changed historical validation prediction: {tag}")


def verify_refs(data):
    path = data / "val" / REF_FILE
    if exp.digest(data / "val/eval_4x.h5") != VAL_SHA:
        raise ValueError("Wrong scheme C validation data")
    if not path.is_file():
        raise FileNotFoundError(f"Copy the frozen validation references to {path}")
    _validate_archive(path)
    return path


def _prediction(path, checkpoint_hash):
    meta = exp.read(path.with_suffix(".json"))
    if (
        meta["split"] != "val" or meta["merge"] != "anchored" or meta["half"] is not False
        or meta["checkpoint"] != checkpoint_hash or meta["prediction"] != exp.digest(path)
        or not np.isfinite(meta["CD_x1000"])
    ):
        raise ValueError(f"Stale prediction or nonstandard evaluation: {path}")
    points = np.load(path, mmap_mode="r")
    if points.shape != SHAPE or points.dtype != np.float32:
        raise ValueError(f"Unexpected prediction shape or dtype: {path}")
    return meta


def export_refs(data):
    """Run once on the machine holding the original validation archive."""
    if exp.digest(data / "val/eval_4x.h5") != VAL_SHA:
        raise ValueError("Wrong scheme C validation data")
    history = exp.plan.RUNS / "weld5c-tune-v1"
    old = history / "B_half_cover"
    chosen = exp.read(old / "selection.json")
    path = data / "val" / REF_FILE
    temp = path.with_suffix(".tmp")
    with h5py.File(data / "val/eval_4x.h5") as h, ZipFile(temp, "w") as archive:
        x = h["input"][:]
        for tag, (epoch, expected) in REFS.items():
            if tag in ("B60", "PU25"):
                model = "B" if tag == "B60" else "PU-CRN"
                src = history / "predictions/val" / f"{tag}.npy"
                ck_hash = exp.plan.PINNED[model]["best"]
            else:
                src = old / "val" / f"e{epoch:03d}.npy"
                item = chosen[{"E0_cd": "cd", "E0_joint": "joint", "E0_100": "final"}[tag]]
                if item["epoch"] != epoch:
                    raise ValueError(f"Unexpected historical epoch for {tag}")
                ck_hash = item["sha256"]
            meta = _prediction(src, ck_hash)
            y = np.load(src, mmap_mode="r")
            if meta["prediction"] != expected or not np.array_equal(y[:, :2048], x) or not np.isfinite(y).all():
                raise ValueError(f"Unexpected or unanchored historical output: {tag}")
            archive.writestr(ZipInfo(f"{tag}.npy"), src.read_bytes(), compress_type=ZIP_DEFLATED)
    _validate_archive(temp)
    os.replace(temp, path)
    return path


def check_candidates(name):
    import torch

    dest = exp.OUT / name
    cfg = exp.read(dest / "config.json")
    if cfg != exp.config(name):
        raise ValueError(f"Wrong training configuration or source in {dest}")
    with (dest / "epochs.csv").open(encoding="utf-8-sig", newline="") as f:
        history = list(csv.DictReader(f))
    if [(int(r["epoch"]), int(r["step"])) for r in history] != [
        (e, 80 * e) for e in range(1, cfg["epochs"] + 1)
    ]:
        raise ValueError(f"Incomplete training history in {dest}")
    files = {}
    for e in exp.EPOCHS:
        ck = dest / "epochs" / f"e{e:03d}.pth"
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["epoch"] != e or state["config"] != cfg or not state["model"]:
            raise ValueError(f"Invalid candidate: {ck}")
        path = dest / "val" / f"e{e:03d}.npy"
        meta = _prediction(path, exp.digest(ck))
        if "val_CD_x1000" in history[e - 1] and float(history[e - 1]["val_CD_x1000"]) != meta["CD_x1000"]:
            raise ValueError(f"Validation CD disagrees with epoch log: {path}")
        files[f"{name}_e{e:03d}"] = (path, meta)
    return files


def _init(data, refs, paths):
    # Open once per worker. Passing file paths works with spawn as well as fork.
    global _dataset, _outputs
    _dataset = h5py.File(data / "val/eval_4x.h5", "r")
    with np.load(refs) as archive:
        _outputs = {tag: archive[tag] for tag in REFS}
    _outputs.update({tag: np.load(path, mmap_mode="r") for tag, path in paths.items()})


def _one(i):
    # frame_rows enforces exact input retention and >=717 common anchors across ALL models.
    return frame_rows(_dataset, i, {tag: y[i] for tag, y in _outputs.items()})


def score_validation(data, refs, paths, workers):
    rows, frames, masks = [], [], []
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(data, refs, paths)) as pool:
        for part, mask in pool.map(_one, range(SHAPE[0])):
            frames.append(part[0]["frame"])
            masks.append(mask)
            rows.extend(part)
            if len(frames) % 10 == 0:
                print("val scored", len(frames), "/", SHAPE[0], flush=True)
    if len(set(frames)) != SHAPE[0]:
        raise ValueError("Duplicate validation frame IDs")
    summary = {}
    for tag in (*REFS, *paths):
        part = [row for row in rows if row["model"] == tag]
        if [r["frame"] for r in part] != frames:
            raise ValueError(f"Incomplete validation predictions for {tag}")
        metrics = {k: float(np.mean([r[k] for r in part])) for k in METRICS + EXTENT}
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError(f"Non-finite validation metrics for {tag}")
        summary[tag] = metrics
    return summary, rows, frames, np.stack(masks)


def _choose(name, summary):
    arm = {f"e{e:03d}": summary[f"{name}_e{e:03d}"] for e in exp.EPOCHS}
    arm["B60"] = summary["B60"]
    pick = assess.choose(arm)
    epochs = dict(cd=assess.choose_cd(arm), joint=pick["epoch"], final=100)
    pick.update(
        primary="cd", same_epoch=epochs["cd"] == epochs["joint"],
        recommendation=name if pick["passes"] else "B60",
        last5_extent_median_percent=float(np.median([
            arm[f"e{e:03d}"]["extent_RMSE_percent"] for e in exp.EPOCHS[-5:]
        ])),
    )
    return pick, epochs


def _save(name, pick, epochs, summary, files):
    dest = exp.OUT / name
    for _, stem, rule in CHOICES:
        epoch = epochs[rule]
        tag = f"{name}_e{epoch:03d}"
        path = dest / f"{stem}.pth"
        temp = path.with_suffix(".tmp")
        shutil.copyfile(dest / "epochs" / f"e{epoch:03d}.pth", temp)
        ck_hash = files[tag][1]["checkpoint"]
        if exp.digest(temp) != ck_hash:
            raise ValueError(f"Checkpoint changed while selecting {tag}")
        os.replace(temp, path)
        pick[rule] = dict(epoch=epoch, checkpoint=path.name, sha256=ck_hash, selected=summary[tag])
    shutil.copyfile(dest / "best_joint.pth", dest / "best.tmp")
    os.replace(dest / "best.tmp", dest / "best.pth")
    pick.update(best_sha256=pick["joint"]["sha256"], final_sha256=pick["final"]["sha256"])
    exp.record(dest / "selection.json", pick)
    print(name, "validation selections", epochs, "joint passes", pick["passes"], flush=True)


def _by_source(data, rows):
    """Diagnostic breakdown only. The selection rules always use all 81 frames."""
    with (data / "frames.csv").open(encoding="utf-8-sig") as f:
        family = {r["frame"]: r["family"] for r in csv.DictReader(f) if r["split"] == "val"}
    parts = {}
    for r in rows:
        r["family"] = family[r["frame"]]
        key = "template" if r["family"].startswith("template_") else r["family"]
        parts.setdefault((r["model"], key), []).append(r)
    return [
        dict(model=tag, source=source, frames=len(part), epoch=part[0]["epoch"],
             selection=part[0]["selection"],
             **{k: float(np.mean([r[k] for r in part])) for k in METRICS + EXTENT})
        for (tag, source), part in parts.items()
    ]


def select(data, workers):
    refs = verify_refs(data)
    files = {k: v for arm in exp.ARMS for k, v in check_candidates(arm).items()}
    paths = {tag: path for tag, (path, _) in files.items()}
    summary, rows, frames, masks = score_validation(data, refs, paths, workers)
    for tag, (path, meta) in files.items():
        if not np.isclose(summary[tag]["CD_x1000"], meta["CD_x1000"], rtol=1e-6, atol=1e-9):
            raise ValueError(f"Recomputed validation CD differs for {path}")
    choices = {name: _choose(name, summary) for name in exp.ARMS}
    labels = {tag: dict(epoch=e, selection="frozen_historical") for tag, (e, _) in REFS.items()}
    for name, (_, epochs) in choices.items():
        for e in exp.EPOCHS:
            rules = [k for k, v in epochs.items() if v == e]
            labels[f"{name}_e{e:03d}"] = dict(epoch=e, selection="+".join(rules) or "candidate")
    for r in rows:
        r.update(labels[r["model"]])
    dest = exp.OUT / "validation"
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "by_source.csv", _by_source(data, rows))
    write(dest / "per_frame.csv", rows)
    write(dest / "summary.csv", [
        dict(model=k, frames=len(frames), **labels[k], **v,
             min_common_anchors=int(masks.sum(axis=1).min()),
             within_limits=all(v[m] <= summary["B60"][m] * f for m, f in exp.LIMITS.items()))
        for k, v in summary.items()
    ])
    np.savez_compressed(dest / "masks.npz", frame=frames, mask=masks)
    for name, (pick, epochs) in choices.items():
        _save(name, pick, epochs, summary, files)
    return {name: pick for name, (pick, _) in choices.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "verify", "select"))
    parser.add_argument("--data", type=Path, default=exp.ROOT / "data/weld5c_v1")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "select":
        select(args.data, args.workers)
    else:
        print((export_refs if args.action == "export" else verify_refs)(args.data))
