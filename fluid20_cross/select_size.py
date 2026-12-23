"""Select a Half-constrained refinement using only the 810 validation CD scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fluid20.proposals import CACHE, ROOT, B_SHA
from fluid20.validate import np, point_scores, records, VAL, read_obj
from fluid19.common import save_json, save_rows, stamp

from .boundary import estimates, MODES
from .inference import HEAD_SHA, load_cache, load_weights

DEST = ROOT / "tmp/fluid20/cross810/size"
NAMES = (*MODES, "support_rank", "t5_gain_best")


def code_id():
    return stamp([Path(__file__).resolve().with_name(name+".py")
                  for name in ("select_size", "boundary", "refine", "inference")] +
                 [ROOT/"fluid20"/name for name in ("simple.py", "refine.py")] +
                 [ROOT/"weld5c_tune"/name for name in ("post.py", "surface_post.py")])


def inputs(cache, key):
    return load_cache(cache/"outputs"/(key+".npz"), cache/"candidates"/(key+".npz"))


def evaluate(job, weights):
    key, _, row, (length, _, _) = job
    raw, xyz, ids = inputs(CACHE, key)
    outputs = estimates(raw, xyz, ids, weights, controls=True)
    with np.load(VAL/row["bundle_path"], allow_pickle=False) as f:
        if not np.array_equal(raw[:2048], f["input"]):
            raise ValueError(f"Input mismatch {key}")
        gt, factor = f["gt"], float(f["scale"])/length
    vertices, faces = read_obj(VAL/row["reference_mesh_path"])
    target = np.ptp(vertices[np.unique(faces)], axis=0)/length
    scores = []
    for name in NAMES:
        y = outputs[name]
        cd = point_scores(y, gt)["CD"]*1000
        err = np.sqrt(np.mean((np.ptp(y.astype("f8"), axis=0)*factor-target)**2))*100
        scores.append([cd, err])
    return np.array(scores)


def run(workers):
    weights = load_weights()
    jobs = list(records())
    groups = np.array([r[2]["sequence_id"] for r in jobs])
    values = []
    with ThreadPoolExecutor(workers) as pool:
        for i, score in enumerate(pool.map(lambda j: evaluate(j, weights), jobs), 1):
            values.append(score)
            if i == 1 or i % 60 == 0 or i == len(jobs):
                print("validation", i, "/", len(jobs), flush=True)
    values = np.asarray(values)
    if (values.shape != (810, len(NAMES), 2) or len(np.unique(groups)) != 10
            or not np.isfinite(values).all() or np.ptp(values[:, :len(MODES), 1], axis=1).max() > 1.e-10):
        raise ValueError("Incomplete validation or inconsistent boundary")
    seq = np.unique(groups)
    by_seq = np.stack([values[groups == g].mean(0) for g in seq])
    mean = by_seq.mean(0)
    winner = int(np.argmin(mean[:len(MODES), 0]))
    detail = [dict(frame=job[0], group=groups[i], model=name, CD_x1000=values[i, j, 0],
                   extent_RMSE_percent=values[i, j, 1]) for i, job in enumerate(jobs)
              for j, name in enumerate(NAMES)]
    summary = [dict(model=NAMES[i], constrained=NAMES[i] in MODES, frames=len(jobs),
                    CD_x1000=mean[i, 0], extent_RMSE_percent=mean[i, 1])
               for i in np.argsort(mean[:, 0], kind="stable")]
    DEST.mkdir(parents=True, exist_ok=True)
    save_rows(DEST/"per_frame.csv", detail)
    save_rows(DEST/"summary.csv", summary)
    save_json(DEST/"selection.json", dict(split="val", frames=len(jobs), sequences=len(seq),
              rule="Minimum sequence-averaged CD_x1000 among modes preserving all six Half limits",
              candidates=MODES, selected=MODES[winner], validation_CD_x1000=float(mean[winner, 0]),
              best_including_controls=summary[0]["model"], code=code_id(),
              backbone_sha256=B_SHA, head_sha256=HEAD_SHA))
    for row in summary:
        print(row, flush=True)
    print("Selected", MODES[winner], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    run(parser.parse_args().workers)
