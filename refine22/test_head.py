"""Boundary-only invariants with synthetic inputs and a synthetic frozen prior."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fluid21.head import FEATURES, GeometryHead, prepare
from .head import B_SHA, DESCRIPTORS, FORMAT, N, PARENTS, BoundaryHead, band, load_head


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        prior = GeometryHead((np.zeros((2, 10), "f4"), np.zeros(2, "f4")))
        with torch.no_grad():
            prior.cross.bias.fill_(.15)
            prior.boundary.bias.fill_(.22)
        self.head = BoundaryHead(prior)
        self.features = torch.zeros(8192-N, FEATURES)
        self.y = torch.zeros(8192, 3)
        self.y[0:2] = torch.tensor([[.875]*3, [-.875]*3])
        self.y[N:N+2] = torch.tensor([[1.]*3, [-1.]*3])
        self.y[N+2:N+4, 0] = torch.tensor([.875, .75])
        self.raw = self.y.numpy().copy()
        self.raw[N:N+2] *= 1.125

    def test_exact_zero_residual_including_frozen_prior(self):
        rng = np.random.default_rng(22)
        xyz = rng.normal(size=(N+24576, 3)).astype("f4")
        xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
        raw, pool, ids = xyz[:8192], xyz[N:], np.arange(6144)
        self.head.train()
        self.assertFalse(self.head.prior.training)
        self.assertTrue(all(not p.requires_grad for p in self.head.prior.parameters()))
        reference = self.head.prior(prepare(raw, pool, ids, self.head.prior.prior()))
        prep = self.head.prepare(raw, pool, ids)
        self.assertTrue(torch.equal(self.head(prep), reference))
        self.assertTrue(torch.equal(prep[0][:N], torch.from_numpy(raw[:N])))
        self.assertGreater(prep[1].numel(), 0)

    def test_opposite_faces_taper_and_fixed_observations(self):
        prep = band(self.raw, self.y, self.features, .25)
        _, idx, f, step = prep
        self.assertEqual(idx.tolist(), list(range(3*N, 3*N+7)))
        self.assertEqual(f.shape, (7, len(DESCRIPTORS)))
        self.assertEqual(step.tolist(), [.25]*3 + [-.25]*3 + [.0625])
        # Axis X expands beyond B, Y retracts, Z stays put. The last site
        # lies on the observed bound and therefore has no initial overshoot.
        with torch.no_grad():
            self.head.coeff[:, 0].copy_(torch.tensor([2., -2., 0.]))
        y = self.head(prep)
        self.assertTrue(torch.equal(y[:N], self.y[:N]))
        self.assertTrue(torch.equal(y[N+3:], self.y[N+3:]))
        self.assertTrue(torch.equal(y[:, 2], self.y[:, 2]))
        self.assertGreater(y[N, 0], self.raw[N, 0])
        self.assertLess(y[N, 1], self.y[N, 1])
        torch.testing.assert_close(y[N], -y[N+1])
        self.assertAlmostEqual(float(y[N+2, 0]-.875), float(y[N, 0]-1)/4, places=6)
        self.assertLessEqual(float((y-self.y).abs().max()), .25)

    def test_span_gradient_can_expand_or_retract(self):
        prep = band(self.raw, self.y, self.features, .25)
        y = self.head(prep)
        target = torch.tensor([2.5, 1.5, 2.])
        residual = y.amax(0)-y.amin(0)-target
        residual.square().mean().backward()
        grad = self.head.coeff.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertLess(grad[0, 0], 0.)
        self.assertGreater(grad[1, 0], 0.)
        self.assertTrue(torch.equal(grad[2], torch.zeros_like(grad[2])))
        self.assertTrue(all(p.grad is None for p in self.head.prior.parameters()))

    def test_boundary_translation_and_scale(self):
        self.features[:, 3:6] = torch.tensor([.25, .5, .75])
        with torch.no_grad():
            self.head.coeff.fill_(.125)
        t = torch.tensor([2., -1., .125])
        base = band(self.raw, self.y, self.features, .25)
        scaled = band(self.raw*4+t.numpy(), self.y*4+t, self.features, 1.)
        self.assertTrue(torch.equal(base[1], scaled[1]))
        torch.testing.assert_close(base[2], scaled[2])
        torch.testing.assert_close(self.head(base)*4+t, self.head(scaled))

    def test_empty_band_and_thin_axis(self):
        self.y[N:] = 0.
        prep = band(self.y.numpy(), self.y, self.features, .25)
        self.assertEqual(prep[1].numel(), 0)
        pred = self.head(prep)
        self.assertTrue(torch.equal(pred, self.y))
        pred.sum().backward()
        self.assertEqual(torch.count_nonzero(self.head.coeff.grad).item(), 0)
        # A flat Z has no eligible sites. The thin X band cannot overlap
        # itself, even when the spacing is larger than the entire X span.
        self.y.zero_()
        self.y[N:N+2, 0] = torch.tensor([.015625, -.015625])
        self.y[N+2, 0] = .0078125
        prep = band(self.y.numpy(), self.y, self.features, 1.)
        self.assertEqual(prep[1].tolist(), [3*N, 3*(N+1), 3*(N+2)])
        with torch.no_grad():
            self.head.coeff[:, 0].fill_(-10.)
        pred = self.head(prep)
        self.assertGreaterEqual(float(pred[N, 0]), 0.)
        self.assertLessEqual(float(pred[N+1, 0]), 0.)
        self.assertGreater(float(pred[N+2, 0]), 0.)
        self.assertTrue(torch.isfinite(pred).all())

    def test_checkpoint_round_trip_and_domain_guard(self):
        with torch.no_grad():
            self.head.coeff[1, 0] = -.4
        cfg = dict(protocol=FORMAT, dataset="weld", backbone_sha256=B_SHA["weld"],
                   parent_sha256=PARENTS["weld"][1])
        record = dict(format=FORMAT, config=cfg, epoch=2, metrics=dict(epoch=2),
                      head=self.head.state_dict())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"best.pth"
            torch.save(record, path)
            loaded = load_head(path, "weld")
            prep = band(self.raw, self.y, self.features, .25)
            self.assertTrue(torch.equal(loaded(prep), self.head(prep)))
            self.assertFalse(any(p.requires_grad for p in loaded.parameters()))
            with self.assertRaises(ValueError):
                load_head(path, "fluid")
            record["head"]["coeff"][0, 0] = float("nan")
            torch.save(record, path)
            with self.assertRaises(ValueError):
                load_head(path, "weld")
