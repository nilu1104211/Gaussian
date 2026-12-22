"""CPU checks. Set WELD5C_DATA to include the exported training package on another host."""
import hashlib
import os
from pathlib import Path
import unittest

import h5py
import numpy as np

if __package__:
    from . import contours as c
else:
    import contours as c


DATA = Path(os.environ.get("WELD5C_DATA", c.ROOT / "data/weld5c_v1"))


class ContourTests(unittest.TestCase):
    def test_exterior_only_and_hole_fill(self):
        y, x = np.mgrid[10:21, 10:21].reshape(2, -1)
        keep = (x != 15) | (y != 15)
        x, y = x[keep], y[keep]
        distance = np.full(len(x), 12, np.float16)
        distance[x == 20] = 30
        distance[y == 20] = 31
        distance[(x == 15) & (y == 10)] = np.nan
        distance[(x == 16) & (y == 10)] = -1
        excluded = (x == 14) & (y == 10)
        bits, edge = c._labels(x, y, distance, excluded)
        sdf, conf, n = c._maps(np.unpackbits(bits, axis=1).astype(bool), edge)
        self.assertEqual(n, 40)
        self.assertEqual(sdf[15, 15], -5.5)
        self.assertEqual(sdf[15, 10], -0.5)
        self.assertEqual(sdf[15, 9], 0.5)
        self.assertEqual(sdf[15, 8], 1.5)
        self.assertAlmostEqual(sdf[9, 9], np.sqrt(2) - 0.5, places=6)
        self.assertAlmostEqual(conf[15, 6], np.exp(-1), places=3)
        self.assertAlmostEqual(conf[15, 26], np.exp(-2.5), places=3)
        self.assertEqual(conf[23, 15], 0)
        self.assertFalse(conf[7, 14:17].any())
        self.assertFalse(conf[sdf < 0].any())

    def test_crop_is_ignored(self):
        y, x = np.mgrid[:5, 10:21].reshape(2, -1)
        bits, edge = c._labels(x, y, np.zeros_like(x, dtype="f2"), np.zeros_like(x, dtype=bool))
        sdf, conf, n = c._maps(np.unpackbits(bits, axis=1).astype(bool), edge)
        self.assertEqual(n - np.count_nonzero(edge), 11)
        self.assertEqual(sdf[0, 15], -0.5)
        self.assertEqual(conf[0, 7], 0)
        self.assertEqual(conf[1, 7], 1)

    @unittest.skipUnless((DATA / c.FILE).exists(), "no local contour package")
    def test_export(self):
        rows, manifest = c._training(DATA)
        with self.assertRaisesRegex(ValueError, "frame order"):
            c._read(DATA, rows[::-1], manifest)
        arrays = c._read(DATA, rows, manifest)
        self.assertEqual(len(arrays["edge_confidence"]), 451713)
        self.assertEqual(np.count_nonzero(arrays["edge_confidence"]), 361795)
        self.assertEqual(np.count_nonzero(arrays["family"] == b"morph"), 422)
        arrays["edge_confidence"][0] += 1
        self.assertNotEqual(c._digest(arrays), c.CONTENT_SHA256)
        sdf, confidence = c.load_contours(DATA)
        for a in (sdf, confidence):
            self.assertEqual(a.shape, (650, 512, 512))
            self.assertEqual(a.dtype, np.float32)
        with h5py.File(DATA / "train/whole_4x.h5", "r") as h:
            pixels = h["pixels"][:]
        for i, (d, w) in enumerate(zip(sdf, confidence)):
            self.assertTrue(np.isfinite(d).all())
            self.assertTrue(0 <= w.min() <= w.max() <= 1)
            self.assertFalse(w[d < 0].any())
            x, y = pixels[i].T
            self.assertTrue((d[y, x] <= -0.5).all())
            mask_hash = hashlib.sha256(np.packbits(d < 0, axis=1)).hexdigest()
            self.assertEqual(mask_hash.encode(), arrays["mask_sha256"][i])


if __name__ == "__main__":
    unittest.main()
