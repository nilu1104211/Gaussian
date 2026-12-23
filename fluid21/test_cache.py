import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from compare.phys_liquid.fluid_test_common import sample_seed
from .cache import materialize, read_inputs


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        rng = np.random.default_rng(31)
        self.samples = [dict(id=f"synthetic_{i:04d}", group="synthetic",
                             x=rng.normal(size=(2048, 3)).astype("f4")) for i in (1, 2)]
        self.xyz = rng.normal(size=(24576, 3)).astype("f4")
        self.ids = rng.choice(len(self.xyz), 6144, replace=False)
        self.seeds = []

    def predict(self, x):
        self.seeds.append(torch.initial_seed())
        return np.vstack((x, self.xyz[self.ids])), self.xyz, self.ids

    def test_resume_and_alignment(self):
        with patch("fluid21.cache.build_backbone", return_value=self.predict) as build:
            materialize("train", self.samples[:1], self.dest)
            materialize("train", self.samples, self.dest)
            rows = materialize("train", self.samples, self.dest)
        self.assertEqual(build.call_count, 2)
        self.assertEqual(self.seeds, [sample_seed("synthetic", i) for i in (1, 2)])
        for row in rows:
            raw, xyz, ids = read_inputs(row)
            np.testing.assert_array_equal(raw, np.vstack((row["x"], self.xyz[self.ids])))
            np.testing.assert_array_equal(xyz, self.xyz)
            np.testing.assert_array_equal(ids, self.ids)
            self.assertNotIn("xyz", row)
        with self.assertRaises(ValueError):
            read_inputs(dict(rows[0], id=rows[1]["id"]))
        with self.assertRaises(ValueError):
            read_inputs(dict(rows[0], x=rows[1]["x"]))

    def test_misaligned_prediction_and_corrupted_cache(self):
        def wrong(x):
            raw, xyz, ids = self.predict(x)
            return raw, xyz, ids[::-1]
        with self.assertRaises(ValueError):
            materialize("val", self.samples[:1], self.dest, generator=wrong)
        row, = materialize("val", self.samples[:1], self.dest, generator=self.predict)
        with np.load(row["cache_path"], allow_pickle=False) as z:
            data = dict(z)
        data["xyz"][0, 0] += 1
        np.savez(row["cache_path"], **data)
        with self.assertRaises(ValueError):
            read_inputs(row)
