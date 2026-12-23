import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from compare.phys_liquid.fluid_test_common import sample_seed
from fluid19.common import PROTOCOL, digest
from weld21 import backbone as b


class WeldBackboneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        rng = np.random.default_rng(17)
        self.samples = [dict(id=f"{i:04d}", x=rng.normal(size=(2048, 3)).astype("f4"))
                        for i in (0, 23)]
        self.xyz = rng.normal(size=(24576, 3)).astype("f4")
        self.ids = rng.choice(len(self.xyz), 6144, replace=False)

    def test_prior_uses_only_weld_gains(self):
        path = self.dest / "refine/best.pth"
        path.parent.mkdir()
        w = torch.arange(50, dtype=torch.float32).reshape(5, 10)
        bias = torch.arange(5, dtype=torch.float32)
        cfg = dict(protocol=PROTOCOL, dataset="weld", smoke=False, backbone_sha256=b.B_SHA)
        state = dict(config=cfg, epoch=3, head={"gates.weight": w, "gates.bias": bias})
        torch.save(state, path)
        with patch.object(b, "BASE", self.dest):
            with self.assertRaises(ValueError):
                b.load_prior()
            with patch.object(b, "PRIOR_SHA", digest(path)):
                actual = b.load_prior()
                np.testing.assert_array_equal(actual[0], w[3:].numpy())
                np.testing.assert_array_equal(actual[1], bias[3:].numpy())
            for key, bad in (("dataset", "fluid"), ("backbone_sha256", "wrong")):
                torch.save(dict(state, config={**cfg, key: bad}), path)
                with patch.object(b, "PRIOR_SHA", digest(path)), self.assertRaises(ValueError):
                    b.load_prior()

    def test_resume_seeds_and_alignment(self):
        seeds = []

        def fake(net, x):
            seeds.append(torch.initial_seed())
            return np.vstack((x, self.xyz[self.ids])), self.xyz, self.ids

        with patch.object(b, "load_backbone") as build, patch.object(b, "predict", side_effect=fake):
            b.materialize("train", self.samples[:1], self.dest)
            b.materialize("train", self.samples, self.dest)
            rows = b.materialize("train", self.samples, self.dest)
        self.assertEqual(build.call_count, 2)
        self.assertEqual(seeds, [sample_seed("weld_new", i) for i in (0, 23)])
        for row in rows:
            raw, xyz, ids = b.read_inputs(row)
            np.testing.assert_array_equal(raw[:2048], row["x"])
            np.testing.assert_array_equal(raw[2048:], self.xyz[self.ids])
            np.testing.assert_array_equal(xyz, self.xyz)
            np.testing.assert_array_equal(ids, self.ids)
        for field in ("id", "x", "raw"):
            with self.assertRaises(ValueError):
                b.read_inputs({**rows[0], field: rows[1][field]})

    def test_invalid_candidates_and_damaged_cache(self):
        x = self.samples[0]["x"]
        raw = np.vstack((x, self.xyz[self.ids]))
        with patch.object(b, "load_backbone"), patch.object(b, "predict") as pred:
            pred.return_value = raw, self.xyz, self.ids[::-1]
            with self.assertRaises(ValueError):
                b.materialize("val", self.samples[:1], self.dest)
            pred.return_value = raw, self.xyz, self.ids
            row, = b.materialize("test", self.samples[:1], self.dest)
        with np.load(row["cache_path"], allow_pickle=False) as z:
            data = dict(z)
        for key, bad in (("sha", "unrelated"), ("split", "val"), ("xyz", data["xyz"] + 1)):
            np.savez(row["cache_path"], **{**data, key: bad})
            with self.assertRaises(ValueError):
                b.read_inputs(row)
        with self.assertRaises(ValueError):
            b.materialize("unknown", [], self.dest)
