"""CPU-only checks for split identity, ordering and coordinate conventions."""
from contextlib import nullcontext
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from . import data


class FramesTest(unittest.TestCase):
    def test_fluid_order_lazy_loading_and_indices(self):
        rows = [dict(sequence_id="seq", frame_id=i, split="test", status="success",
                     bundle_path=f"{i}.npz") for i in (11, 2)]
        with patch.object(data, "_csv", return_value=rows), \
                patch.object(data, "digest", return_value=data._MANIFEST), \
                patch.object(Path, "is_file", return_value=True), \
                patch.object(np, "load", side_effect=AssertionError("eager sample read")):
            frames = data.Frames("fluid", "test", Path("."))
        self.assertEqual(frames.ids, ["seq_0002", "seq_0011"])
        self.assertEqual(frames.groups, ["seq", "seq"])
        self.assertEqual(frames.fingerprint, data._MANIFEST)
        y = np.arange(8192 * 3, dtype=np.float32).reshape(-1, 3)
        ix = np.arange(0, 8192, 4)
        bundle = dict(input=y[ix], gt=y, input_indices=ix, scale=np.array(12.5))
        with patch.object(np, "load", side_effect=lambda *a, **k: nullcontext(bundle)):
            key, x, gt = frames[0]
            self.assertEqual(key, frames.ids[0])
            np.testing.assert_array_equal(x, y[ix])
            np.testing.assert_array_equal(gt, y)
            ix[0] = ix[1]
            with self.assertRaises(ValueError):
                frames[0]

    def test_unexpected_test_manifest_fails_before_reading_frames(self):
        with patch.object(data, "digest", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "manifest"):
                data.Frames("fluid", "test", Path("."))

    def test_weld_matches_fluid19_at_chunk_boundaries(self):
        from fluid19.data19 import read_frames

        root = Path(__file__).resolve().parents[1] / "data/weld5c_v1"
        if not (root / "train/whole_4x.h5").is_file():
            self.skipTest("No local weld5c_v1 data")
        for split in ("train", "val", "test"):
            with self.subTest(split=split):
                frames = data.Frames("weld", split, root)
                x, gt, ids = read_frames(root, split)
                if split == "train":
                    x, gt, _ = data.normalize(x, gt)
                self.assertEqual(frames.ids, ids)
                for i in (0, 15, 16, -1, 0):
                    name, actual_x, actual_gt = frames[i]
                    self.assertEqual(name, ids[i])
                    np.testing.assert_array_equal(actual_x, x[i])
                    np.testing.assert_array_equal(actual_gt, gt[i])
                    actual_gt.fill(0)
                    np.testing.assert_array_equal(frames[i][2], gt[i])
