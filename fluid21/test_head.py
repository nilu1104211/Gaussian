"""Regression tests for the new trainable paths and validation selection."""
import unittest

import numpy as np
import torch

from fluid20.proposals import CACHE
from fluid20_cross.inference import HEAD, apply as previous, load_cache, load_weights
from .head import N, GeometryHead, prepare
from .train import choose, movement


class HeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(21)
        xyz = rng.normal(size=(2048+24576, 3))
        xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
        xyz = (xyz*rng.uniform(.98, 1.02, (len(xyz), 1))).astype("f4")
        xyz[N:N+3] = 1.075*np.eye(3)
        cls.data = xyz[:8192], xyz[N:], np.arange(6144)
        cls.weights = rng.normal(size=(2, 10)).astype("f4"), np.array([1., 7.], dtype="f4")
        cls.prep = prepare(*cls.data, cls.weights)

    def test_reference_and_gradients(self):
        head = GeometryHead(self.weights)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 98)
        pred = head(self.prep)
        np.testing.assert_array_equal(pred.detach().numpy(), previous(*self.data, weights=self.weights))
        torch.manual_seed(21)
        loss = (pred*torch.randn_like(pred)).sum()
        opt = torch.optim.Adam(head.parameters(), lr=.0001)
        loss.backward()
        opt.step()
        self.assertTrue(all(np.isfinite(v) and v > 0 for v in movement(head).values()))
        self.assertTrue(torch.equal(head(self.prep)[:N], pred[:N]))

    def test_size_gradients_and_limits(self):
        head = GeometryHead(self.weights)
        pred = head(self.prep)
        span = pred.amax(0) - pred.amin(0)
        grad, = torch.autograd.grad(span.sum(), head.boundary.bias)
        self.assertTrue((grad < 0).all())
        with torch.no_grad():
            head.boundary.bias.fill_(10.)
            bounded = head(self.prep)
            self.assertTrue(torch.equal(bounded[:N], pred[:N]))
            self.assertTrue(torch.allclose(bounded.amax(0), pred[:N].amax(0), atol=1.e-6))
            self.assertTrue(torch.allclose(bounded.amin(0), pred[:N].amin(0), atol=1.e-6))

    def test_no_foreign_vote(self):
        raw, _, ids = self.data
        xyz = np.tile(raw[N:], (4, 1))
        prep = prepare(raw, xyz, ids, self.weights)
        self.assertEqual(torch.count_nonzero(prep[4]).item(), 0)
        head = GeometryHead(self.weights)
        with torch.no_grad():
            head.cross.bias.fill_(1.)
        self.assertTrue(torch.equal(prep[0], head(prep)))

    def test_cd_only(self):
        def candidate(epoch, cd, other):
            return dict(epoch=epoch, metrics=dict(CD_x1000=cd, MCFE=other, extent_RMSE_percent=other))
        with self.assertRaises(ValueError):
            choose(None, candidate(0, .1, 0))
        first = candidate(1, .2, .1)
        second = candidate(2, .19, .9)
        self.assertIs(choose(first, second), second)
        self.assertIs(choose(second, candidate(3, .19, 0)), second)

    @unittest.skipUnless(HEAD.exists() and (CACHE/"outputs").is_dir(), "needs local B validation cache")
    def test_actual_prior(self):
        key = "F0019CL3S1R1_0013.npz"
        data = load_cache(CACHE/"outputs"/key, CACHE/"candidates"/key)
        w = load_weights()
        pred = GeometryHead(w)(prepare(*data, w)).detach().numpy()
        np.testing.assert_array_equal(pred, previous(*data, weights=w, mode="support_rank"))


if __name__ == "__main__":
    unittest.main()
