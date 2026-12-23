import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from fluid19.common import digest, MODELS, PROTOCOL, read, save_json, save_rows
from fluid19.evaluate import REFINED
from .backbone import B_SHA
from .evaluation import evaluate


def _rows(n):
    raw = np.zeros((8192, 3), dtype="f4")
    return [dict(id=f"{i:04d}", group="a" if i < 2 else "b", x=raw[:2048], raw=raw,
                 prep=(torch.from_numpy(raw),), mask=np.ones(1024, bool)) for i in range(n)]


def _score(row, clouds):
    mask = row["mask"].copy()
    mask[1] = False
    e = np.full((3, 1024), 2.)
    e[:, 0] = 100.
    e[:, 1] = np.nan
    items = [dict(model=n, sites=int(mask.sum()), MCFE=e[:, mask].mean(),
                  CD_x1000=float(row["id"]), extent_RMSE_percent=1.) for n in clouds]
    return items, mask, dict.fromkeys(clouds, e)


def _archive(path, rows):
    path.mkdir()
    names = (*MODELS, REFINED)
    e = np.full((len(rows), 3, 1024), 3.)
    e[:, :, 0] = np.nan
    e[:, :, 1] = 100.
    mask = np.isfinite(e).all(1)
    np.savez_compressed(path/"errors.npz", frame=[r["id"] for r in rows],
                        mask=mask, **dict.fromkeys(names, e))
    save_rows(path/"per_frame.csv", [
        dict(model=n, frame=r["id"], group=r["group"], sites=1023,
             MCFE=e[0][:, mask[0]].mean(), CD_x1000=float(r["id"]), extent_RMSE_percent=1.)
        for r in rows for n in names])
    save_json(path/"protocol.json", dict(
        protocol=PROTOCOL, dataset="weld", frames=len(rows), common_sites=int(mask.sum()),
        backbone_sha256=B_SHA, model_checksums={"B": B_SHA},
        tables={f: digest(path/f) for f in ("per_frame.csv", "errors.npz")}))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)/"result"
        self.archive = Path(temp.name)/"old"

    @patch("weld21.evaluation.score", _score)
    def test_equal_frame_weight_and_anchors(self):
        rows = _rows(3)
        summary = evaluate(rows, self.out, lambda p: p[0], 2)
        self.assertEqual([r["model"] for r in summary], ["B", "initial", "best"])
        self.assertEqual(summary[-1]["CD_x1000"], 1.)
        self.assertFalse((self.out/"best.npy").exists())
        with self.assertRaisesRegex(ValueError, "Moved observed"):
            evaluate(rows, self.out, lambda p: p[0]+1., 1)

    @patch("weld21.evaluation.score", _score)
    def test_joint_sites_and_archive_integrity(self):
        rows = _rows(82)
        _archive(self.archive, rows)
        def run():
            return evaluate(rows, self.out, lambda p: p[0], 2, archive=self.archive)
        results = {r["model"]: r for r in run()}
        self.assertEqual(len(results), 13)
        self.assertEqual(results["B_fluid19"]["MCFE"], 3.)
        self.assertEqual(results["best"]["MCFE"], 2.)
        self.assertEqual(results[REFINED]["min_sites"], 1022)
        meta = read(self.out/"protocol.json")
        self.assertEqual(meta["prediction_sha256"], digest(self.out/"best.npy"))
        self.assertFalse(meta["B_comparison"]["identical_per_frame"])
        self.assertEqual(meta["B_comparison"]["max_abs_delta"]["MCFE"], 1.)
        with np.load(self.out/"errors.npz", allow_pickle=False) as z:
            self.assertEqual(z["mask"].sum(), 82 * 1022)
            self.assertFalse(z["mask"][:, :2].any())
        rows.reverse()
        with self.assertRaisesRegex(ValueError, "frame order"):
            run()
        rows.reverse()
        (self.archive/"per_frame.csv").write_text("damaged", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "verified Fluid19"):
            run()
