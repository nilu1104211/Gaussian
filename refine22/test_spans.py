"""Training-only weld label checks, including the short validation run's train prefix."""
import unittest
from unittest.mock import patch

import numpy as np

from . import spans


class WeldSpanTests(unittest.TestCase):
    def test_prefix_and_units(self):
        rows = [dict(id=f"{k:04d}", span=None) for k in range(5)]
        self.assertIs(spans.apply_spans(rows), rows)
        xyz = np.array([7.704948425292969, 8.876160860061646, 9.494384765625])
        np.testing.assert_array_equal(rows[0]["span"], xyz / spans.WELD_L)
        self.assertEqual(rows[0]["span"].dtype, np.float64)
        self.assertTrue(all(np.all(r["span"] > 0) for r in rows))

    def test_wrong_order_and_foreign_splits_are_rejected_before_mutation(self):
        for wrong in [dict(id="0002"), dict(id="0001", sr=True), dict(id="0001", mask=True),
                      dict(id="0001", split="test"), dict(id="0001", split="val")]:
            row = dict(id="0000", span=None)
            with self.assertRaisesRegex(ValueError, "order"):
                spans.apply_spans([row, wrong])
            self.assertIsNone(row["span"])

    def test_changed_csv_is_rejected(self):
        with patch.object(spans, "SPAN_SHA", "invalid"), self.assertRaisesRegex(ValueError, "span table"):
            spans.apply_spans([dict(id="0000")])

    @unittest.skipUnless((spans.DATA/"train/whole_4x.h5").exists(), "requires original train split")
    def test_real_weld_training_frames(self):
        from fluid19.refinement import weld_rows
        rows = weld_rows(spans.DATA, "train")
        sampled = np.stack([r["span"] for r in rows])
        spans.apply_spans(rows)
        full = np.stack([r["span"] for r in rows])
        self.assertEqual(full.shape, (650, 3))
        self.assertTrue(np.isfinite(full).all())
        # H5 training targets undergo float32 normalization before returning.
        self.assertTrue((full + 1.e-6 >= sampled).all())
        self.assertTrue((full > sampled + 1.e-6).any())
