"""CPU data/metric checks using the unmodified local package, no model weights."""
import os
from pathlib import Path
import unittest

import h5py
import numpy as np

from weldset import ROOT, WeldTrain, geometry, verify
from score import compare_frame

DATA = Path(os.environ.get("WELD_DATA", ROOT / "data/weld_split_811_v2"))


@unittest.skipUnless((DATA/"split.json").is_file(), "Set WELD_DATA to the v2 folder")
class WeldTests(unittest.TestCase):
    def test_package(self):
        verify(DATA)
        ids = [set((DATA / f"{k}.txt").read_text().splitlines()) for k in ("train","val","test")]
        self.assertEqual([len(s) for s in ids], [650,81,82])
        self.assertEqual(len(set.union(*ids)), 813)

    def test_patch_indices(self):
        data = WeldTrain(DATA, "B", 4)
        geom = geometry(data, 42)
        self.assertTrue((geom["indices"] >= 0).all())
        with h5py.File(DATA / "train/local_4x.h5") as f:
            for i in range(len(data)):
                pair = data[i]
                ix = f["input_indices"][i].astype("i8")
                np.testing.assert_allclose(pair["input"], pair["gt"][ix], atol=1e-6)

    def test_stereo_only(self):
        data = WeldTrain(DATA, "PSCU", 4)
        with h5py.File(DATA / "train/whole_4x.h5") as f:
            for i in range(len(data)):
                pair = data[i]
                valid = pair["weight"].numpy() > 0
                self.assertTrue(valid.any())
                self.assertFalse(valid.all())
                self.assertTrue(np.isfinite(pair["gt"].numpy()).all())
                self.assertFalse(pair["gt"].numpy()[~valid].any())
                np.testing.assert_array_equal(valid, f["strong"][i].astype(bool))

    def test_metric_masks(self):
        with h5py.File(DATA / "test/eval_4x.h5") as h:
            y = h["reference"][0]
            identical = h["scr_reference"][0]
            result, mask = compare_frame(h, 0, {"exact": y, "smooth": identical})
            self.assertEqual(result[0]["CD_x1000"], 0.)
            self.assertTrue(np.all(mask <= h["original_common_mask"][0]))
            self.assertAlmostEqual(result[1]["MCFE"], 0., places=10)
            result, mask = compare_frame(h, 0, {"exact": y, "bad": y * 100})
            self.assertLess(int(mask.sum()), 717)
            self.assertIsNone(result[0]["MCFE"])


if __name__ == "__main__":
    unittest.main()
