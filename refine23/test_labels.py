"""Boundary targets share each input's center and radius and remain training-only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import labels


class LabelTests(unittest.TestCase):
    def test_train_box_identity_and_integrity(self):
        frames = [line.split(",")[0] for line in labels.TABLE.read_text().splitlines()[1:]]
        boxes = labels._weld_boxes(frames)
        self.assertEqual(boxes.shape, (650, 2, 3))
        self.assertTrue(np.isfinite(boxes).all())
        self.assertTrue((boxes[:, 0] < boxes[:, 1]).all())
        with self.assertRaisesRegex(ValueError, "order"):
            labels._weld_boxes(frames[::-1])
        with patch.object(labels, "BOUNDS_SHA", "bad"), self.assertRaisesRegex(ValueError, "table"):
            labels._weld_boxes(frames)

    def test_fluid_bounds_include_used_vertices_only(self):
        with TemporaryDirectory() as tmp:
            mesh = Path(tmp)/"frame.obj"
            bundle = Path(tmp)/"frame.npz"
            mesh.write_text("v 8 20 30\nv 10 18 30\nv 12 22 32\nv -50 150 99\nf 1 2 3\n")
            gt = np.zeros((8192, 3), dtype="f4")
            center = np.array([10., 20., 30.])
            np.savez(bundle, input=gt[:2048], gt=gt, input_indices=np.arange(2048), center=center, scale=2.)
            dataset = SimpleNamespace(train=True, frames=[("synthetic", 17, bundle, mesh)],
                                      calibration={"synthetic": (8., None, None)}, fingerprint="id")
            val = [dict(id="val_frame")]
            with patch.object(labels, "load_previous", return_value=(dataset, val, {})):
                train, unchanged, _ = labels.load_data("fluid", tmp, True)
            self.assertIs(unchanged, val)
            self.assertNotIn("bounds", unchanged[0])
            self.assertEqual(len(train), 1)
            row = train[0]
            self.assertEqual(row["bounds"].dtype, np.float64)
            np.testing.assert_array_equal(row["bounds"], [[-1., -1., 0.], [1., 1., 1.]])
            np.testing.assert_array_equal(row["span"], [.5, .5, .25])
            np.testing.assert_array_equal(np.ptp(row["bounds"], axis=0), row["span"]/row["factor"])
            dataset.train = False
            with self.assertRaisesRegex(ValueError, "training"):
                labels._FluidTrain(dataset)
            np.savez(bundle, input=gt[:2048], gt=gt, input_indices=np.arange(2048), center=center, scale=0.)
            with self.assertRaisesRegex(ValueError, "normalization"):
                _ = train[0]

    @unittest.skipUnless((labels.DATA/"train/whole_4x.h5").exists(), "requires original local weld split")
    def test_weld_alignment_on_all_650_frames(self):
        from fluid19.refinement import weld_rows
        from refine22.spans import apply_spans
        frames = (labels.DATA/"train.txt").read_text(encoding="utf-8-sig").splitlines()
        expected = apply_spans(weld_rows(labels.DATA, "train"))
        actual = labels.weld_train(labels.DATA)
        self.assertEqual([r["id"] for r in actual], frames)
        for row, ref in zip(actual, expected):
            self.assertEqual(row["factor"], ref["factor"])
            for key in ("x", "gt", "span"):
                np.testing.assert_array_equal(row[key], ref[key])
            b = row["bounds"]
            self.assertEqual(b.dtype, np.float64)
            np.testing.assert_allclose(b[1]-b[0], ref["span"]/ref["factor"], rtol=1.e-12)
            self.assertTrue((b[0]-1.e-6 <= row["gt"].min(0)).all())
            self.assertTrue((b[1]+1.e-6 >= row["gt"].max(0)).all())
