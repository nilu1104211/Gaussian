"""Check CPU cache replay, raw input dispatch and checkpoint domain isolation."""
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fluid21.head import GeometryHead
from . import inference as api
from .head import BoundaryHead, FORMAT, PARENTS


class InferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = np.random.default_rng(22)
        p = rng.normal(size=(2048+24576, 3))
        p = (p / np.linalg.norm(p, axis=1, keepdims=True)).astype("f4")
        self.raw, self.xyz, self.ids = p[:8192], p[2048:], np.arange(6144)
        prior = GeometryHead((np.zeros((2, 10), "f4"), np.zeros(2, "f4")))
        self.head = BoundaryHead(prior).eval().requires_grad_(False)
        self.head.coeff[:, 0] = .25

    def snapshot(self, domain):
        path = self.root/"refine22-v1"/domain/"refine/best.pth"
        path.parent.mkdir(parents=True)
        cfg = dict(dataset=domain, protocol=FORMAT, backbone_sha256=api.B_SHA[domain],
                   parent_sha256=PARENTS[domain][1])
        torch.save(dict(config=cfg, format=FORMAT, epoch=1, metrics={"epoch": 1},
                        head=self.head.state_dict()), path)
        return path

    def cli(self, *args):
        with patch.object(api, "RUNS", self.root), patch.object(sys, "argv", ["inference", *map(str, args)]):
            api.main()

    def test_standalone_cache_and_existing_output(self):
        expected = api.apply(self.head, self.raw, self.xyz, self.ids)
        for domain, cache, key in (("fluid", api.fluid, "group_0007"), ("weld", api.weld, "0007")):
            self.snapshot(domain)
            source, out = self.root/(domain+".npz"), self.root/(domain+".npy")
            row = dict(id=key, group="group", x=self.raw[:2048])
            cache._save(source, row, cache._metadata("val", row), (self.raw, self.xyz, self.ids))
            with patch.object(api.fluid, "build_backbone", side_effect=AssertionError), \
                    patch.object(api.weld, "load_backbone", side_effect=AssertionError):
                self.cli(domain, source, out)
            np.testing.assert_array_equal(np.load(out), expected)
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                self.cli(domain, source, out)
            with np.load(source) as z:
                values = dict(z)
            values["xyz"][0, 0] += 1
            np.savez(source, **values)
            with self.assertRaises(ValueError):
                api.cached_inputs(domain, source)

    def test_raw_and_wrong_head(self):
        path = self.snapshot("weld")
        source, out = self.root/"x.npy", self.root/"y.npy"
        np.save(source, self.raw[:2048])
        with self.assertRaises(ValueError):
            self.cli("fluid", source, out, "--head", path)
        self.assertFalse(out.exists())
        with patch.object(api.weld, "load_backbone"), \
                patch.object(api.weld, "predict", return_value=(self.raw, self.xyz, self.ids)) as pred:
            self.cli("weld", source, out, "--head", path)
        np.testing.assert_array_equal(pred.call_args.args[1], self.raw[:2048])
        np.testing.assert_array_equal(np.load(out)[:2048], self.raw[:2048])
