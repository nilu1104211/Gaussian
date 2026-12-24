"""Regression checks for the optimizer, validation-only selection and restart path."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from fluid19.common import read
from fluid21.head import GeometryHead
from refine22.head import PARENTS, B_SHA
from .head import DirectionHead, FORMAT, load_head
from .test_direction import synthetic
from .train import VALIDATE, check_state, fit


def model():
    return DirectionHead(GeometryHead((np.zeros((2, 10), "f4"), np.zeros(2, "f4"))))


class TrainTests(TestCase):
    def test_cd_only_and_exact_resume(self):
        def update(head, optimizer, *unused):
            optimizer.zero_grad()
            (1.-head.classifier.weight).square().sum().backward()
            optimizer.step()
            return (1., 2., 3., 4.)

        def result(cd, size):
            return dict(CD_x1000=cd, fixed_CD_x1000=.08, extent_RMSE_percent=size,
                        MCFE=size, frames=81)

        records = [result(.08, 1.), result(.10, .8), result(.09, .9), result(.09, .1)]
        cfg = dict(dataset="weld", lr=.001, epochs=3, smoke=False, protocol=FORMAT,
                   backbone_sha256=B_SHA["weld"], parent_sha256=PARENTS["weld"][1])
        prep = synthetic()
        rows = [dict(prep=prep, labels=torch.tensor([0, 1, 2, 2, 1, -1]))]
        with TemporaryDirectory() as t, patch("refine23.train.train_epoch", update):
            dest = Path(t)
            def run(prev, scores):
                classifier = model()
                def validate(*args):
                    val = next(it)
                    if isinstance(val, Exception):
                        raise val
                    return val
                it = iter(scores)
                with patch.dict(VALIDATE, weld=validate):
                    state = fit(classifier, dest, cfg, rows, [], None, prev)
                check_state(state, cfg, model())
                return state

            with self.assertRaises(InterruptedError):
                run(None, [*records[:-1], InterruptedError()])
            partial = torch.load(dest/"last.pth", weights_only=True, map_location="cpu")
            check_state(partial, cfg, model())
            resumed = run(partial, records[-1:])
            rec = read(dest/"selection.json")
            self.assertEqual(rec["best_epoch"], 2)
            self.assertFalse(rec["improved_cd"])
            labels = read(dest/"directions_train.json")
            self.assertEqual(labels["ignored"], 1)
            self.assertEqual(labels["labels"], {"hold": 1, "retract": 2, "expand": 2})
            loaded = load_head(dest/"best.pth", "weld")
            self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
            self.assertTrue(torch.equal(loaded.scale, resumed["best"]["head"]["scale"]))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                load_head(dest/"best.pth", "fluid")
            full = run(None, records)
            for key in ("best", "final"):
                for name, tensor in resumed[key]["head"].items():
                    self.assertTrue(torch.equal(tensor, full[key]["head"][name]), name)
            with self.assertRaisesRegex(ValueError, "Invalid best"):
                check_state(dict(resumed, best=resumed["final"]), cfg, model())
            resumed["final"]["head"]["prior.gain.weight"].add_(1.)
            with self.assertRaisesRegex(ValueError, "changed frozen"):
                check_state(resumed, cfg, model())
