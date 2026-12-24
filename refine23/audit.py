"""Post-selection counts for the six face decisions and their actual effects."""
from pathlib import Path

import numpy as np
import torch

from fluid19.common import save_json, save_rows

FACES = ("X-", "Y-", "Z-", "X+", "Y+", "Z+")
ACTIONS = ("hold", "retract", "expand")


def _counts(records):
    active = [r for r in records if r["movable"]]
    return dict(
        face_decisions={a: sum(r["decision"] == a for r in records) for a in ACTIONS},
        active_face_decisions={a: sum(r["decision"] == a for r in active) for a in ACTIONS},
        coordinate_motion={a: sum(r["actual_"+a] for r in records) for a in ACTIONS},
        blocked_coordinates=sum(r["blocked"] for r in records))


def _spans(before, after):
    result = {}
    for name, mask in (("over", before > 0), ("under", before < 0), ("exact", before == 0)):
        b, a = before[mask], after[mask]
        result[name] = dict(
            count=int(b.size), smaller=int((a < b).sum()), larger=int((a > b).sum()),
            unchanged=int((a == b).sum()), improved=int((abs(a) < abs(b)).sum()),
            worsened=int((abs(a) > abs(b)).sum()))
    return result


@torch.inference_mode()
def audit(domain, root, split, rows, head, out):
    """Use existing frame spans only. Each axis contributes once, even if both faces move."""
    if domain not in ("weld", "fluid") or split not in ("val", "test") or not rows:
        raise ValueError("Expected nonempty evaluation rows")
    records, errors = [], []
    for row in rows:
        prep = row["prep"]
        previous, idx, face, steps = (prep[k].cpu().numpy() for k in (0, 1, 3, 4))
        decisions = head.actions(prep).cpu().numpy()
        current = head(prep).cpu().numpy()
        if (decisions.shape != (6,) or not np.isin(decisions, range(3)).all()
                or not np.isin(face, range(6)).all() or np.any(idx % 3 != face % 3)
                or not np.isfinite(steps).all() or not np.isfinite(current).all()
                or not np.array_equal(current[:2048], row["x"])):
            raise ValueError(f"Invalid boundary prediction at {row['id']}")

        # A decreasing coordinate on the negative side is outward motion.
        delta = current.ravel()[idx] - previous.ravel()[idx]
        outward = np.where(face < 3, -delta, delta)
        movable = steps != 0
        if np.any(delta[~movable] != 0):
            raise ValueError(f"A blocked coordinate moved at {row['id']}")
        spans = np.array([np.ptp(v.astype(np.float64), axis=0) for v in (previous, current)])
        err = (spans * row["factor"] - row["span"]) * 100.
        errors.append(err)
        for j, side in enumerate(FACES):
            selected = face == j
            movement = outward[selected & movable]
            records.append(dict(
                frame=row["id"], group=row["group"], face=side, decision=ACTIONS[int(decisions[j])],
                movable=int(movement.size), blocked=int((selected & ~movable).sum()),
                actual_hold=int((movement == 0).sum()), actual_retract=int((movement < 0).sum()),
                actual_expand=int((movement > 0).sum()), axis_before_error_pct=err[0, j % 3],
                axis_after_error_pct=err[1, j % 3]))

    before, after = np.stack(errors, axis=1)
    summary = dict(dataset=domain, split=split, frames=len(rows), **_counts(records),
                   by_face={s: _counts(records[i::6]) for i, s in enumerate(FACES)},
                   axis_spans=dict(all=_spans(before, after),
                                   **{a: _spans(before[:, j], after[:, j]) for j, a in enumerate("XYZ")}))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_rows(out/"directions.csv", records)
    save_json(out/"direction_summary.json", summary)
    return summary
