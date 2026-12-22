"""CPU checks with synthetic clouds. The real benchmark files are not required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import h5py
import numpy as np

from fluid19 import data19, fluid_test, join_fluid


class RepairedPatches(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "prepared"
        self.names = ["0007", "0428"]
        self.gt = np.random.default_rng(5).normal(size=(2, 8192, 3)).astype("f4")
        self.gt += [80, 0, 570]
        self.ids = np.tile(np.arange(0, 8192, 4), (2, 1))
        self.file = self.root / "train/whole_4x.h5"
        self.file.parent.mkdir()
        (self.root / "train.txt").write_text("\n".join(self.names), encoding="ascii")
        with h5py.File(self.file, "w") as h:
            h.attrs.update(protocol="weld5c_v1", split="train", manifest_sha256="fixture")
            h["frame"] = np.asarray(self.names, dtype="S4")
            h["reference"], h["input_indices"] = self.gt, self.ids
            # All points must remain eligible, irrespective of legacy labels.
            h["anchor_xyz"] = np.full_like(self.gt, np.nan)
            h["weight"] = h["weak"] = np.zeros(self.gt.shape[:2], dtype="f4")
        checks = self.root / "checksums.txt"
        lines = [f"{data19._sha256(self.root / name)}  {name}" for name in
                 ("train/whole_4x.h5", "train.txt")]
        checks.write_text("\n".join(["fixture  frames.csv", *lines]), encoding="ascii")
        for mock in (patch.object(data19, "_CHECKSUMS", checks), patch.dict(data19._COUNTS, train=2)):
            mock.start()
            self.addCleanup(mock.stop)

    def test_only_repaired_surface(self):
        x, y, frames = data19.read_frames(self.root, "train")
        self.assertEqual(frames, self.names)
        np.testing.assert_array_equal(y, self.gt)
        np.testing.assert_array_equal(x, self.gt[:, ::4])
        result = data19.prepare(self.root, self.cache)
        self.assertEqual(result, self.cache / "train.h5")
        with h5py.File(result, "r") as h:
            px, py = h["poisson_256"][:], h["poisson_1024"][:]
            self.assertEqual(px.shape, (16, 256, 3))
            self.assertEqual(py.shape, (16, 1024, 3))
            self.assertFalse({"weight", "weak", "anchor_xyz"} & set(h))
            rows = h["whole_row"][:]
            np.testing.assert_array_equal(rows, np.repeat([0, 1], 8))
            np.testing.assert_array_equal(h["frame"].asstr()[:], np.repeat(frames, 8))
            np.testing.assert_array_equal(py, self.gt[rows[:, None], h["patch_indices"][:]])
            np.testing.assert_array_equal(px, np.take_along_axis(py, h["input_indices"][:][..., None], 1))
            self.assertTrue((np.diff(np.sort(h["input_indices"][:], axis=1)) > 0).all())
            np.testing.assert_array_equal(h["center"][:], px.mean(axis=1, dtype=np.float64))
            scaled = (px - h["center"][:][:, None]) / h["radius"][:][:, None, None]
            np.testing.assert_allclose(np.linalg.norm(scaled, axis=2).max(axis=1), 1)
            # Validate greedy farthest centers and unordered nearest-neighbor sets independently.
            for row in range(2):
                points = self.gt[row].astype("f8")
                distances = np.full(8192, np.inf)
                for k in np.flatnonzero(rows == row):
                    index = int(h["center_index"][k])
                    if np.isfinite(distances).all():
                        self.assertEqual(index, int(distances.argmax()))
                    d = np.linalg.norm(points - points[index], axis=1)
                    ids = h["patch_indices"][k]
                    self.assertEqual(set(ids), set(d.argsort()[:1024]))
                    self.assertFalse(np.all(np.diff(d[ids]) >= 0))
                    distances = np.minimum(d, distances)

    def test_reuse_rejects_corrupt_data(self):
        first = data19.prepare(self.root, self.cache)
        self.assertEqual(first, data19.prepare(self.root, self.cache))
        other = data19.prepare(self.root, self.root / "repeat")
        with h5py.File(first, "r+") as h, h5py.File(other, "r") as copy:
            self.assertEqual(h.attrs["content_sha256"], copy.attrs["content_sha256"])
            h["poisson_256"][0, 0, 0] = -999
        with self.assertRaisesRegex(ValueError, "patch cache"):
            data19.prepare(self.root, self.cache)

    def test_source_and_split_guards(self):
        data19.prepare(self.root, self.cache)
        with self.assertRaises(ValueError):
            data19.read_frames(self.root, "test_v2")
        with h5py.File(self.file, "r+") as h:
            h["reference"][0, 0, 0] += 1
        with self.assertRaisesRegex(ValueError, "whole_4x"):
            data19.prepare(self.root, self.cache)
        (self.root / "train.txt").write_text("0428\n0007", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "train.txt"):
            data19.read_frames(self.root, "train")

    def test_fluid_refuses_substituted_manifest(self):
        directory = self.root / "test_full_boundary_2048_8192_v1"
        directory.mkdir()
        (directory / "sample_manifest.csv").write_text("split\nval", encoding="ascii")
        with self.assertRaisesRegex(ValueError, "Phys-Liquid test manifest"):
            list(fluid_test.load_test(self.root))


class CommonCurvatureSites(unittest.TestCase):
    @staticmethod
    def source(name, err):
        mask = np.isfinite(err).all(0)
        row = dict(CD_x1000=0.4, extent_RMSE_percent=0.2,
                   MCFE=err[:, mask].mean(), sites=mask.sum())
        return {name: row}, mask, {name: err}

    def test_rescore_on_joint_sites(self):
        old = np.ones((3, 1024))
        new = np.full((3, 1024), 2.0)
        old[0, :2] = [np.nan, 4]
        new[1, :2] = [5, np.nan]
        a, b = self.source("PU-CRN", old), self.source("B_refine20", new)
        result, count = join_fluid._frame("fixture", a, b)
        self.assertEqual(count, 1022)
        self.assertEqual(result["PU-CRN"], (0.4, 1.0, 0.2))
        self.assertEqual(result["B_refine20"], (0.4, 2.0, 0.2))
        b[0]["B_refine20"]["MCFE"] = 99
        with self.assertRaisesRegex(ValueError, "MCFE mismatch"):
            join_fluid._frame("fixture", a, b)
        new[0, 1:308] = np.nan
        with self.assertRaisesRegex(ValueError, "717"):
            join_fluid._frame("fixture", a, self.source("B_refine20", new))


if __name__ == "__main__":
    unittest.main()
