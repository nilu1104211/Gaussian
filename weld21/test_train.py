"""Weld-specific selection, original masks and interrupted training."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fluid19.common import read
from .train import check_state, fit, validate


class TrainingTests(unittest.TestCase):
    def test_validation_uses_original_mask_and_frame_means(self):
        rows = []
        for i, g in enumerate(("short", "long", "long")):
            mask = np.arange(1024) < 900
            err = np.full((3, 1024), i, dtype=float)
            err[:, ~mask] = 100.
            rows.append(dict(group=g, mask=mask, baseline=(float(i), float(i), err)))
        with ThreadPoolExecutor(2) as pool:
            result = validate(None, rows, pool)
            self.assertEqual(result["min_sites"], 900)
            self.assertEqual(result["CD_x1000"], 1.)
            self.assertEqual(result["MCFE"], 1.)
            self.assertEqual(result["extent_RMSE_percent"], 1.)
            rows[0]["mask"][700:] = False
            with self.assertRaisesRegex(ValueError, "Too few"):
                validate(None, [dict(rows[0], id="0001")], pool)

    def test_resume_keeps_earliest_cd_winner_and_excludes_initial(self):
        cfg = dict(epochs=3, lr=1.e-4, smoke=False)
        initial = np.zeros((2, 10), "f4"), np.zeros(2, "f4")

        def step(head, optimizer, rows, pool, cfg, epoch):
            optimizer.zero_grad()
            sum(p.sum() for p in head.parameters()).backward()
            optimizer.step()
            return 1., 2., 3.

        def metrics(cd, other):
            return dict(frames=81, CD_x1000=cd, MCFE=other, extent_RMSE_percent=other)

        with tempfile.TemporaryDirectory() as d, patch("weld21.train.train_epoch", step):
            dest = Path(d)
            args = (dest, cfg, [], [], None, initial)
            with patch("weld21.train.validate", side_effect=[
                    metrics(.05, .2), metrics(.12, .2), metrics(.10, .3), InterruptedError()]):
                with self.assertRaises(InterruptedError):
                    fit(*args, None)
            partial = torch.load(dest/"last.pth", map_location="cpu", weights_only=True)
            check_state(partial, cfg)
            with patch("weld21.train.validate", return_value=metrics(.10, .1)):
                resumed = fit(*args, partial)
            check_state(resumed, cfg)
            rec = read(dest/"selection.json")
            self.assertEqual(rec["best_epoch"], 2)
            self.assertEqual(rec["completed_epochs"], 3)
            self.assertFalse(rec["improved_cd"])
            with patch("weld21.train.validate", side_effect=[
                    metrics(.05, .2), metrics(.12, .2), metrics(.10, .3), metrics(.10, .1)]):
                full = fit(*args, None)
            for key, tensor in full["final"]["head"].items():
                self.assertTrue(torch.equal(tensor, resumed["final"]["head"][key]))
            with self.assertRaises(ValueError):
                check_state(dict(resumed, best=resumed["final"]), cfg)
            resumed["history"][1]["frames"] = 80
            with self.assertRaises(ValueError):
                check_state(resumed, cfg)
