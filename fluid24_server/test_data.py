"""Small CPU-only tests. No server or local experiment archives required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import data


class PreparationTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "out"
        self.source = {}
        for i, split in enumerate(("train", "val")):
            rng = np.random.default_rng(i)
            idx = rng.choice(8192, 2048, replace=False).astype("i4")
            gt = rng.standard_normal((8192, 3)).astype("f4")
            x, y, _ = data.normalize(gt[idx][None], gt[None])
            path = self.root / (split + ".npz")
            np.savez(path, input=x[0], gt=y[0], input_indices=idx, scale=1.)
            self.source[split] = ([split + "_0001"], [split], [path], "digest")
        loader = patch.object(data, "_fluid", side_effect=lambda root, s: self.source[s])
        counts = patch.dict(data.COUNTS, fluid={"train": (1, 1), "val": (1, 1)})
        for mock in (loader, counts):
            mock.start()
            self.addCleanup(mock.stop)

    def prepare(self):
        return data.prepare("fluid", self.out, self.root, self.root)

    def test_repeated_preparation_preserves_indices_and_files(self):
        paths = self.prepare()
        self.assertEqual(paths, self.prepare())
        for split, path in zip(("train", "val"), paths):
            with np.load(path, allow_pickle=False) as z:
                self.assertEqual(z["frame"].tolist(), [split + "_0001"])
                self.assertEqual(z["idx"].dtype, np.int64)
                np.testing.assert_array_equal(z["x"][0], z["y"][0][z["idx"][0]])
                np.testing.assert_array_equal(z["w"], np.ones((1, 2048), dtype="f4"))

    def test_overlap_stops_before_publishing(self):
        self.source["val"][1][0] = "train"
        with self.assertRaisesRegex(ValueError, "group overlap"):
            self.prepare()
        self.assertFalse(self.out.exists())

    def test_invalid_correspondences_and_supervision(self):
        for issue in ("repeat", "coordinate", "weight", "scale"):
            with self.subTest(issue=issue):
                arrays = data._fluid_frames(self.root, "train")
                if issue == "repeat":
                    arrays["idx"][0, 1] = arrays["idx"][0, 0]
                elif issue == "coordinate":
                    arrays["x"][0, 0] += 0.1
                elif issue == "weight":
                    arrays["w"][0] = 0
                else:
                    arrays["x"] *= 2
                    arrays["y"] *= 2
                with self.assertRaises(ValueError):
                    data._validate(arrays, "fluid", "train", False)


if __name__ == "__main__":
    unittest.main()
