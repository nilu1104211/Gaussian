"""Exercise read-only cache reuse, split checks and incremental CUDA fallback on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from compare.phys_liquid.fluid_test_common import sample_seed
from . import data


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        previous = patch.dict(data.PREVIOUS, {d: self.root/d for d in data.B_SHA})
        previous.start()
        self.addCleanup(previous.stop)
        self.dest = self.root/"new"
        rng = np.random.default_rng(22)
        self.x = rng.normal(size=(2048, 3)).astype("f4")
        self.xyz = rng.normal(size=(24576, 3)).astype("f4")
        self.ids = rng.choice(len(self.xyz), 6144, replace=False)
        self.pred = (np.concatenate((self.x, self.xyz[self.ids])), self.xyz, self.ids)

    def test_read_only_previous_and_partial_resume(self):
        for domain in ("weld", "fluid"):
            with self.subTest(domain=domain):
                folder = data.PREVIOUS[domain]/"refine/cache/test"
                folder.mkdir(parents=True)
                samples = [dict(x=self.x, id=f"{i:04d}" if domain == "weld" else f"s_{i:04d}",
                                group="s") for i in [1, 2]]
                meta = data._CACHE[domain]._metadata("test", samples[0])
                source = folder/"00000.npz"
                data.fluid._save(source, samples[0], meta, self.pred)
                original = source.read_bytes()
                dest = self.dest/domain
                seeds = []

                def run(*args):
                    seeds.append(torch.initial_seed())
                    return self.pred

                with patch.object(data.fluid, "build_backbone", return_value=run), \
                        patch.object(data.weld, "load_backbone"), patch.object(data.weld, "predict", run):
                    for _ in range(2):
                        previous, created = data.iter_cached(domain, "test", iter(samples), dest)
                        self.assertEqual(previous[0]["cache_path"], source)
                        self.assertEqual(created[0]["cache_path"], dest/"cache/test/00001.npz")
                        np.testing.assert_array_equal(created[0]["raw"], self.pred[0])
                        for a, b in zip(created[1], self.pred):
                            np.testing.assert_array_equal(a, b)
                        self.assertNotIn("raw", samples[0])
                self.assertEqual(seeds, [sample_seed("weld_new" if domain == "weld" else "s", 2)])
                self.assertEqual(list(folder.iterdir()), [source])
                self.assertEqual(source.read_bytes(), original)
                with self.assertRaises(ValueError):
                    next(data.iter_cached(domain, "test", samples[::-1], dest))
                with self.assertRaises(ValueError):
                    next(data.iter_cached(domain, "val", samples, data.PREVIOUS[domain]/"refine"))

    def test_invalid_split(self):
        for domain, split in [("weld", "unknown"), ("unknown", "val")]:
            with self.assertRaises(ValueError):
                next(data.iter_cached(domain, split, [], self.dest))

    def test_fluid_rejects_overlap_and_fingerprint_changes(self):
        train = SimpleNamespace(fingerprint="train", calibration={"one": None})
        val = SimpleNamespace(fingerprint="val", calibration={"two": None})
        cfg = dict(dataset="fluid", smoke=False, backbone_sha256=data.B_SHA["fluid"],
                   splits={"train": "train", "val": "val"})
        with patch.object(data, "read", return_value=cfg), \
                patch.object(data, "load_split", side_effect=[train, val]*3) as load:
            self.assertEqual(data.load_data("fluid", self.root, False), (train, val, cfg["splits"]))
            val.fingerprint = "changed"
            with self.assertRaisesRegex(ValueError, "partition"):
                data.load_data("fluid", self.root, False)
            val.calibration = train.calibration
            with self.assertRaisesRegex(ValueError, "Overlapping"):
                data.load_data("fluid", self.root, True)
            self.assertEqual([c.args[1] for c in load.call_args_list], ["train", "val"]*3)

    def test_weld_full_spans_only_on_training(self):
        train, val = [dict(id="0000")], [dict(id="0005")]
        cfg = dict(dataset="weld", smoke=False, backbone_sha256=data.B_SHA["weld"],
                   splits={"train": "train", "val": "val"})
        with patch.object(data, "read", return_value=cfg), \
                patch.object(data, "digest", side_effect=["train", "val"]), \
                patch.object(data, "weld_rows", side_effect=[train, val]) as rows:
            data.load_data("weld", self.root, True)
            self.assertEqual([c.args[1:] for c in rows.call_args_list], [("train", 8), ("val", 2)])
            self.assertEqual(train[0]["span"].shape, (3,))
            self.assertNotIn("span", val[0])
