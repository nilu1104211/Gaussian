"""CPU-only tests for the two frozen training patch sources."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from . import patches


class FluidPatches(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        folder = self.root / "training_patches_256_1024_v1"
        folder.mkdir()
        self.h5 = folder / "train.h5"
        self.manifest = folder / "manifest.json"
        # Exercise the actual gzip layout, including a partial final read.
        n = 45
        total = n * 12
        self.y = np.arange(total * 1024 * 3, dtype="f4").reshape(total, 1024, 3)
        self.x = self.y[:, ::4]
        with h5py.File(self.h5, "w") as h:
            h.attrs.update(split="train", patches_per_frame=12, source_sha256="source")
            for k, a in (("poisson_256", self.x), ("poisson_1024", self.y)):
                h.create_dataset(k, data=a, chunks=(1, *a.shape[1:]),
                                 compression="gzip", compression_opts=1, shuffle=True)
        info = dict(frames=[dict(sequence_id="seq", frame_id=i) for i in range(n)],
                    patch_count=total, patches_per_frame=12, file=self.h5.name,
                    bytes=self.h5.stat().st_size, sha256=patches.data19._sha256(self.h5))
        meta = dict(config=dict(diagnostic=False, source_sha256="source"), train=info)
        raw = json.dumps(meta).encode()
        self.manifest.write_bytes(raw)
        mock = patch.multiple(patches, _FLUID_FRAMES=n, _FLUID_MANIFEST=sha256(raw).hexdigest())
        mock.start()
        self.addCleanup(mock.stop)

    def test_raw_coordinates_and_batches(self):
        p = patches.Patches("fluid", self.root)
        self.assertEqual(len(p), 540)
        self.assertEqual(p.ids[-1], "seq_0044")
        self.assertEqual(p.groups[0], "seq")
        self.assertEqual(p.fingerprint, json.loads(json.dumps(p.fingerprint)))
        indices = np.array([539, 511, 7, 512, 7], dtype=np.int64)
        x, y = p.batch(indices)
        for a, expected in ((x, self.x), (y, self.y)):
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_array_equal(a, expected[indices])
            a.fill(-1)
        np.testing.assert_array_equal(p.batch([7])[0], self.x[[7]])
        for invalid in ([len(p)], [-1], [[1]], [0.0], [True]):
            with self.assertRaises((IndexError, ValueError)):
                p.batch(invalid)
        p.close()
        with self.assertRaises(RuntimeError):
            p.batch([0])

    def test_smoke_reads_prefix_and_no_full_scan(self):
        with patch.object(patches.data19, "_sha256", side_effect=AssertionError("full scan")):
            p = patches.Patches("fluid", self.root, smoke=True)
        self.assertEqual(len(p), 64)
        self.assertTrue(p.fingerprint["smoke"])
        np.testing.assert_array_equal(p.batch([63, 0])[1], self.y[[63, 0]])
        with self.assertRaises(IndexError):
            p.batch([64])

    def test_reject_modified_manifest_or_training_file(self):
        with self.h5.open("ab") as stream:
            stream.write(b"bad")
        with self.assertRaisesRegex(ValueError, "training data"):
            patches.Patches("fluid", self.root)
        self.manifest.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "manifest"):
            patches.Patches("fluid", self.root, smoke=True)

    def test_verify_h5_even_when_size_is_unchanged(self):
        with self.h5.open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)[0]
            stream.seek(-1, 2)
            stream.write(bytes([byte ^ 1]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            patches.Patches("fluid", self.root)


class WeldPatches(unittest.TestCase):
    def test_cache_and_memory_generation_are_interchangeable(self):
        root = Path(__file__).resolve().parents[1] / "data/weld5c_v1"
        old = patches._RUNS / "fluid19-v1/prepared/train.h5"
        if not (root / "train/whole_4x.h5").is_file() or not old.is_file():
            self.skipTest("Needs the local Fluid19 cache and weld training frames")
        original = patches.Patches("weld", root)
        self.assertEqual(len(original), 5200)
        self.assertEqual(len(original.ids), 650)
        with TemporaryDirectory() as tmp, patch.object(patches, "_RUNS", Path(tmp)):
            rebuilt = patches.Patches("weld", root)
            smoke = patches.Patches("weld", root, smoke=True)
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(original.fingerprint, rebuilt.fingerprint)
        self.assertEqual(len(smoke), 64)
        for start in range(0, len(original), 128):
            ix = np.arange(start, min(start + 128, len(original)))
            for a, b in zip(original.batch(ix), rebuilt.batch(ix)):
                np.testing.assert_array_equal(a, b)
        ix = np.arange(len(smoke))
        for a, b in zip(original.batch(ix), smoke.batch(ix)):
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
