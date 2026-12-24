"""Regression checks for the optimizer, validation-only selection and restart path."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from fluid19.common import read
from fluid21.head import GeometryHead
from .head import BoundaryHead, limit_radius
from .train import VALIDATE, check_state, fit


def model():
    return BoundaryHead(GeometryHead((np.zeros((2, 10), "f4"), np.zeros(2, "f4"))))


class TrainTests(TestCase):
    def test_joint_step_stays_in_ball_with_original_center(self):
        y = torch.zeros(8192, 3)
        y[2048, 0] = 1.
        y[2049, 1] = -.96
        y[2050] = torch.tensor([.45, .55, .65])
        idx = torch.arange(3*2048, 3*2051)
        prep = limit_radius((y, idx, torch.ones(9, 12), torch.full((9,), .4)), .4)
        head = model()
        with torch.no_grad():
            head.coeff.fill_(10.)
        result = head(prep)
        center = y.double().mean(0)
        def radius(z):
            return (z.double()-center).norm(dim=1).amax()
        self.assertTrue(torch.equal(result[2048], y[2048]))
        self.assertFalse(torch.equal(result[2050], y[2050]))
        self.assertLessEqual(float(radius(result)), float(radius(y))+1.e-7)

    def test_cd_only_and_exact_resume(self):
        def update(head, optimizer, *unused):
            optimizer.zero_grad()
            (1.-head.coeff).square().sum().backward()
            optimizer.step()
            return (1., 2., 3.)

        def result(cd, size):
            return dict(CD_x1000=cd, fixed_CD_x1000=.08, extent_RMSE_percent=size,
                        MCFE=size, frames=81)

        records = [result(.08, 1.), result(.10, .8), result(.09, .9), result(.09, .1)]
        cfg = dict(dataset="weld", lr=.001, epochs=3, smoke=False)
        with TemporaryDirectory() as t, patch("refine22.train.train_epoch", update):
            dest = Path(t)
            def run(prev, scores):
                model22 = model()
                def validate(*args):
                    val = next(it)
                    if isinstance(val, Exception):
                        raise val
                    return val
                it = iter(scores)
                with patch.dict(VALIDATE, weld=validate):
                    state = fit(model22, dest, cfg, [], [], None, prev)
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
            full = run(None, records)
            for key in ("best", "final"):
                self.assertTrue(torch.equal(resumed[key]["head"]["coeff"], full[key]["head"]["coeff"]))
            with self.assertRaisesRegex(ValueError, "Invalid best"):
                check_state(dict(resumed, best=resumed["final"]), cfg, model())
            resumed["final"]["head"]["prior.gain.weight"].add_(1.)
            with self.assertRaisesRegex(ValueError, "changed frozen"):
                check_state(resumed, cfg, model())
