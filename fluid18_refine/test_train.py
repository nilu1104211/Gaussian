"""CPU checks, independent of the two server datasets and checkpoints."""
from argparse import Namespace
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from . import train
from .datasets import load_split
from .head import FullFrameRefine
from .metrics import summarize, training_loss
from weld5c_tune.surface_post import adjust_surface


def example(seed=0):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(8192, 3))
    points /= np.linalg.norm(points, axis=1)[:, None]
    gt = points.astype("f4")
    raw = gt.copy()
    raw[2048:] += rng.normal(0, .005, (6144, 3)).astype("f4")
    raw[2048, 0] = 1.04
    return dict(id=f"row-{seed}", group="g", gt=gt, x=gt[:2048], raw=raw, factor=1.,
                span=np.ptp(gt, axis=0), weight=np.ones(8192, dtype="f4"),
                offset=np.zeros(3), sr=gt.astype("f8"), radii=[.14, .19, .28], seed=seed)


class Checks(TestCase):
    def test_no_test_split(self):
        for dataset in ("weld", "fluid"):
            with self.assertRaises(ValueError):
                load_split(dataset, "test", Path("."))

    def test_head(self):
        row = example()
        head = FullFrameRefine()
        self.assertEqual(sum(p.numel() for p in head.parameters()), 55)
        before = torch.from_numpy(row["raw"])
        result = head(before).detach().numpy()
        np.testing.assert_array_equal(result, adjust_surface(row["raw"]))
        training_loss(head, row).sum().backward()
        self.assertTrue(torch.isfinite(head.gates.weight.grad).all())
        self.assertTrue((head.gates.weight.grad.norm(dim=1) > 0).all())
        with torch.no_grad():
            head.gates.bias.fill_(.2)
            new = head(before).numpy()
        self.assertFalse(np.array_equal(result, new))
        np.testing.assert_array_equal(new[:2048], row["x"])

    def test_aggregation(self):
        rows = []
        for g, m in [("g1", 1), ("g1", 3), ("g2", 8)]:
            r = dict(group=g, sites=1000)
            for k in ["CD_x1000", "MCFE", "extent_RMSE_percent"]:
                r[k] = r["fixed_"+k] = m
            rows.append(r)
        self.assertEqual(summarize("weld", rows)["MCFE"], 4)
        self.assertEqual(summarize("fluid", rows)["MCFE"], 5)

    def test_resume(self):
        class Split(list):
            fingerprint = "synthetic"

        rows = [example(i) for i in range(3)]
        def data(dataset, split, root, limit):
            return Split(rows[:2] if split == "train" else rows[2:])

        def predictor(x):
            return next(r["raw"] for r in rows if np.array_equal(x, r["x"]))

        cfg = Namespace(weld_root=Path("."), workers=2, batch=2, lr=.001, span_weight=1.,
                        seed=42, epochs=1, smoke=False)
        with TemporaryDirectory() as tmp, patch.object(train, "load_split", data), \
                patch.object(train, "checkpoint", return_value=(None, "abc")), \
                patch.object(train, "build_predictor", return_value=predictor) as build:
            out = Path(tmp)
            train.run(cfg, "weld", out)
            cfg.epochs = 2
            train.run(cfg, "weld", out)
            train.run(cfg, "weld", out)
            self.assertEqual(build.call_count, 1)
            with (out/"epochs.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual([int(r["epoch"]) for r in csv.DictReader(f)], [0, 1, 2])
            ck = torch.load(out/"last.pth", map_location="cpu", weights_only=True)
            self.assertEqual(len(ck["history"]), 3)
            self.assertEqual(ck["best"]["metrics"]["CD_x1000"],
                             min(r["CD_x1000"] for r in ck["history"][1:]))
            cfg.lr *= 2
            with self.assertRaises(ValueError):
                train.run(cfg, "weld", out)
