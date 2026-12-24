"""Exercise both evaluation protocols using only synthetic clouds and curvature errors."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fluid19.common import digest, read
from weld21.test_evaluation import _archive, _rows, _score
from . import evaluation as ev


@patch.object(ev, "score", _score)
class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)/"results"
        self.archive = Path(tmp.name)/"synthetic"
        self.head = lambda p: p[0]

    def test_unequal_groups_and_no_test_access(self):
        rows = _rows(3)
        with patch.object(ev, "_archive", side_effect=AssertionError("Read test during validation")):
            for domain, expected in [("fluid", 1.25), ("weld", 1.)]:
                s = ev.evaluate(domain, rows, self.out, self.head, 2)
                self.assertEqual([r["model"] for r in s], ["B", "previous", "best"])
                self.assertEqual(s[-1]["CD_x1000"], expected)
                self.assertFalse((self.out/"best.npy").exists())
                self.assertFalse((self.out/"protocol.json").exists())

    def test_invalid_and_moved_observations(self):
        rows = _rows(3)
        with self.assertRaisesRegex(ValueError, "Moved observations"):
            ev.evaluate("fluid", rows, self.out, lambda p: p[0]+1., 1)
        with self.assertRaisesRegex(ValueError, "distinct"):
            ev.evaluate("weld", rows + [rows[0]], self.out, self.head, 1)
        with self.assertRaisesRegex(ValueError, "732"):
            ev.evaluate("fluid", rows, self.out, self.head, 1, test=True)

    def test_joint_weld_archive_and_prediction_provenance(self):
        rows = _rows(82)
        _archive(self.archive, rows)
        with patch.object(ev, "ARCHIVE", self.archive):
            s = ev.evaluate("weld", rows, self.out, self.head, 2, test=True)
        result = {r["model"]: r for r in s}
        self.assertEqual(len(result), 13)
        self.assertEqual(result["best"]["MCFE"], 2.)
        self.assertEqual(result["B_fluid19"]["MCFE"], 3.)
        meta = read(self.out/"protocol.json")
        self.assertEqual(meta["common_sites"], 82*1022)
        self.assertEqual(meta["B_comparison"]["max_abs_delta"]["MCFE"], 1.)
        self.assertEqual(meta["prediction_sha256"], digest(self.out/"best.npy"))
        for name, value in meta["tables"].items():
            self.assertEqual(digest(self.out/name), value)
        with np.load(self.out/"errors.npz", allow_pickle=False) as z:
            self.assertEqual(z["frame"].tolist(), [r["id"] for r in rows])
            self.assertFalse(z["mask"][:, :2].any())
            self.assertEqual(z["previous"].shape, (82, 3, 1024))
