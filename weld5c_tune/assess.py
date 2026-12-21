"""CPU scoring on paired sites. Model selection uses validation predictions only."""
from concurrent.futures import ProcessPoolExecutor
import os
import shutil

import h5py
import numpy as np

from settings import EPOCHS, LIMITS, OUT, REFERENCES, digest, plan, read, record, reference
from report import METRICS, frame_rows
from post import adjust
from picks import CHOICES, checkpoints
from score import write


def read_predictions(split, models):
    for tag, (path, ck) in models.items():
        meta = read(path.with_suffix(".json"))
        if (
            meta["split"] != split
            or meta["prediction"] != digest(path)
            or meta["checkpoint"] != digest(ck)
            or meta["merge"] != "anchored"
            or meta["half"]
        ):
            raise ValueError(f"Stale prediction or checkpoint: {tag} {path}")
        if np.load(path, mmap_mode="r").shape != ((81 if split == "val" else 82), 8192, 3):
            raise ValueError(f"Incomplete prediction: {tag} {path}")


def init(data, split, models):
    global dataset, outputs, add_t5
    dataset = h5py.File(data / split / "eval_4x.h5", "r")
    outputs = {k: np.load(v[0], mmap_mode="r") for k, v in models.items()}
    add_t5 = split != "val"


def one(i):
    pred = {tag: value[i] for tag, value in outputs.items()}
    if add_t5:
        pred.update({tag + "_T5": adjust(y) for tag, y in list(pred.items())})
    return frame_rows(dataset, i, pred)


def score_set(data, split, models, dest, workers, epochs=None):
    read_predictions(split, models)
    dest.mkdir(parents=True, exist_ok=True)
    n = 81 if split == "val" else 82
    rows, masks, frames = [], [], []
    with ProcessPoolExecutor(workers, initializer=init, initargs=(data, split, models)) as pool:
        for part, mask in pool.map(one, range(n)):
            frames.append(part[0]["frame"])
            masks.append(mask)
            rows.extend(part)
            if len(frames) % 10 == 0:
                print(split, "scored", len(frames), "/", n, flush=True)
    if len(set(frames)) != n:
        raise ValueError("Duplicate frame IDs")
    summary = {}
    for tag in dict.fromkeys(r["model"] for r in rows):
        part = [r for r in rows if r["model"] == tag]
        values = np.array([[r[k] for k in METRICS] for r in part], dtype=float)
        if values.shape != (n, len(METRICS)) or not np.isfinite(values).all():
            raise ValueError(f"Incomplete metrics for {tag}")
        summary[tag] = {k: float(np.mean([r[k] for r in part])) for k in METRICS}

    def info(tag):
        if epochs is None:
            return {}
        model = tag.removesuffix("_T5")
        return dict(
            epoch=epochs[model],
            selection="reference"
            if model in REFERENCES
            else next(rule for suffix, _, rule in CHOICES if model.endswith(suffix)),
        )

    for row in rows:
        row.update(info(row["model"]))
    write(dest / "per_frame.csv", rows)
    write(dest / "summary.csv", [dict(model=k, frames=n, **info(k), **v) for k, v in summary.items()])
    np.savez_compressed(dest / "masks.npz", frame=frames, mask=masks)
    return summary, rows


def choose(summary):
    """Only the selected candidate and B60 can be recommended. Keep a diagnostic fallback."""
    ref = summary["B60"]
    ranking = []
    for epoch in EPOCHS:
        row = summary[f"e{epoch:03d}"]
        excess = max(0.0, max(row[k] / (ref[k] * factor) - 1 for k, factor in LIMITS.items()))
        ranking.append((excess, row["MCFE"], row["CD_x1000"], epoch))
    excess, mcfe, _, epoch = min(ranking)
    return dict(
        epoch=epoch,
        eligible_epochs=sum(x[0] == 0 for x in ranking),
        limits=LIMITS,
        max_excess_percent=100 * excess,
        reference=ref,
        selected=summary[f"e{epoch:03d}"],
        passes=bool(excess == 0 and mcfe < ref["MCFE"]),
    )


def choose_cd(summary):
    # Match the old strict "<" update on the validation mean, including earliest tie.
    return min(EPOCHS, key=lambda e: (summary[f"e{e:03d}"]["CD_x1000"], e))


def refs(split):
    return {k: (OUT / "predictions" / split / (k + ".npy"), reference(k)) for k in REFERENCES}


def select(data, name, workers):
    dest = OUT / name
    models = refs("val")
    for epoch in EPOCHS:
        tag = f"e{epoch:03d}"
        models[tag] = dest / "val" / (tag + ".npy"), dest / "epochs" / (tag + ".pth")
    summary, _ = score_set(data, "val", models, dest / "validation", workers)
    pick = choose(summary)
    epochs = {"cd": choose_cd(summary), "joint": pick["epoch"], "final": 100}
    for _, stem, rule in CHOICES:
        epoch = epochs[rule]
        path = dest / (stem + ".pth")
        temp = path.with_suffix(".tmp")
        shutil.copyfile(models[f"e{epoch:03d}"][1], temp)
        os.replace(temp, path)
        pick[rule] = dict(
            epoch=epoch, checkpoint=path.name, sha256=digest(path), selected=summary[f"e{epoch:03d}"]
        )
    # Keep the original single-selection API for existing readers of best.pth.
    shutil.copyfile(dest / "best_joint.pth", dest / "best.tmp")
    os.replace(dest / "best.tmp", dest / "best.pth")
    pick["best_sha256"] = pick["joint"]["sha256"]
    pick["final_sha256"] = pick["final"]["sha256"]
    pick["primary"] = "cd"
    pick["same_epoch"] = epochs["cd"] == epochs["joint"]
    pick["recommendation"] = name if pick["passes"] else "B60"
    record(dest / "selection.json", pick)
    print(name, "validation selections", epochs, "joint passes", pick["passes"], flush=True)


def compare(data, arms, split, workers):
    models = refs(split)
    epochs = {name: ep for name, (_, ep) in REFERENCES.items()}
    for arm in arms:
        for tag, ck, epoch in checkpoints(OUT / arm, arm):
            models[tag] = OUT / "predictions" / split / (tag + ".npy"), ck
            epochs[tag] = epoch
    dest = OUT / ("comparison" if len(arms) == 1 else "comparison_grid") / plan.SPLITS[split]
    avg, rows = score_set(data, split, models, dest, workers, epochs)
    paired = {(r["model"], r["frame"]): r for r in rows}
    keys = sorted({r["frame"] for r in rows})
    pairs = [(n, n + "_T5") for n in models]
    for tag in models:
        if tag not in REFERENCES:
            pairs.extend((base + suffix, tag + suffix) for base in REFERENCES for suffix in ("", "_T5"))
    for arm in arms:
        for post in ("", "_T5"):
            pairs.append((arm + "_cd" + post, arm + "_joint" + post))
    if len(arms) > 1:
        for suffix in (s + p for s, _, _ in CHOICES for p in ("", "_T5")):
            pairs.extend(
                (a + suffix, b + suffix)
                for a, b in (("B_half", "B_half_cover"), ("B_half_cover", "B_quarter_cover"))
            )
    effects = []
    for old, new in pairs:
        for metric in METRICS:
            x, y = avg[old][metric], avg[new][metric]
            effects.append(
                dict(
                    baseline=old,
                    variant=new,
                    metric=metric,
                    baseline_mean=x,
                    variant_mean=y,
                    gain_pct=100 * (1 - y / x) if x else None,
                    wins=sum(paired[new, f][metric] < paired[old, f][metric] for f in keys),
                    frames=len(keys),
                )
            )
    write(dest / "effects.csv", effects)
    for tag, row in avg.items():
        print(split, tag, "MCFE", row["MCFE"], "CD", row["CD_x1000"], flush=True)
