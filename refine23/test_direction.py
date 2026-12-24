"""Signed six-face supervision, actual displacements and frozen geometry."""
import unittest

import numpy as np
import torch

from fluid21.head import GeometryHead, FEATURES as LOCAL_FEATURES
from fluid21.loss import prepare_target
from .head import DirectionHead, FEATURES, N, HOLD, RETRACT, EXPAND, face_data
from .loss import targets, balance, objective


def synthetic():
    # An observed corner is farther from the center than any generated axis extremum.
    # This leaves all six movable faces enough radial slack for nonzero steps.
    y = torch.from_numpy(np.random.default_rng(23).uniform(-.4, .4, (8192, 3)).astype("f4"))
    y[0], y[1] = -.75, .75
    y[N:N+6] = torch.cat((-torch.eye(3), torch.eye(3)))
    features = torch.zeros(len(y)-N, LOCAL_FEATURES)
    return face_data(y.numpy(), y, features, .25)


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.head = DirectionHead(GeometryHead((np.zeros((2, 10), "f4"), np.zeros(2, "f4"))))
        self.prep = synthetic()

    def test_signed_faces_and_hold_interval(self):
        y, idx, f, side, steps, _ = self.prep
        self.assertEqual(side.tolist(), list(range(6)))
        self.assertEqual(steps.tolist(), [-.25]*3 + [.25]*3)
        self.assertEqual(f.shape, (6, len(FEATURES)))
        self.assertTrue(torch.equal(y, self.head(self.prep)))
        # The reference moves both X sides outward, both Y inward, Z at tolerance.
        bounds = [[-1.125, -.875, -1.0625], [1.125, .875, .9375]]
        labels = targets(self.prep, bounds, .25)
        self.assertEqual(labels.tolist(), [EXPAND, RETRACT, HOLD]*2)
        with torch.no_grad():
            for cls, axis in ((EXPAND, "X"), (RETRACT, "Y"), (HOLD, "Z")):
                self.head.classifier.weight[cls, FEATURES.index(axis)] = 3.
        self.assertTrue(torch.equal(self.head.actions(self.prep), labels))
        updated = self.head(self.prep)
        self.assertTrue(torch.equal(updated[:N], y[:N]))
        self.assertTrue(torch.equal(updated[N+6:], y[N+6:]))
        changed = (updated-y).flatten()[idx].sign().tolist()
        self.assertEqual(changed, [-1., 1., 0., 1., -1., 0.])
        # Same span as before, translated +X. A span-only loss cannot distinguish these sides.
        shifted = [[-.875, -1., -1.], [1.125, 1., 1.]]
        self.assertEqual(targets(self.prep, shifted, .25).tolist(),
                         [RETRACT, HOLD, HOLD, EXPAND, HOLD, HOLD])

    def test_ties_and_missing_support(self):
        scores = torch.tensor([[0., 3., 3.], [3., 3., 0.], [3., 0., 3.], [1., 1., 1.]])
        self.assertTrue(torch.equal(self.head.signed_gain(scores), torch.zeros(4)))
        y = torch.zeros(8192, 3)
        y[0], y[1] = -1., 1.
        features = torch.zeros(len(y)-N, LOCAL_FEATURES)
        bounds = [[-2.]*3, [2.]*3]
        for blocked in (False, True):
            if blocked:
                # All six generated extremes lie exactly on the original sphere.
                y[:2] = 0.
                y[N:N+6] = torch.cat((-torch.eye(3), torch.eye(3)))
            prep = face_data(y.numpy(), y, features, .25)
            self.assertEqual(prep[1].numel(), 6 if blocked else 0)
            self.assertTrue(torch.isfinite(prep[2]).all())
            labels = targets(prep, bounds, .1)
            self.assertEqual(labels.tolist(), [-1]*6)
            with self.assertRaises(ValueError):
                balance([dict(labels=labels)])
            with torch.no_grad():
                self.head.classifier.bias[EXPAND] = 3.
            self.assertTrue(torch.equal(self.head(prep), y))

    def test_direction_gradient_breaks_initial_tie_without_changing_prior(self):
        head = self.head.train()
        self.assertFalse(head.prior.training)
        self.assertTrue(all(not p.requires_grad for p in head.prior.parameters()))
        labels = targets(self.prep, [[-1.25, -.75, -1.], [1.25, .75, 1.]], .1)
        row = dict(prep=self.prep, labels=labels, gt=self.prep[0].numpy(), factor=1.,
                   span=np.array([2.5, 1.5, 2.]))
        prepare_target(row)
        head.calibrate([row])
        self.assertTrue(torch.all(head.scale > 0))
        n, weights = balance([row])
        self.assertEqual(n, [2, 2, 2])
        terms = objective(head, row, weights)
        self.assertEqual(tuple(terms.shape), (4,))
        self.assertAlmostEqual(terms[-1].item(), np.log(3.), places=6)
        terms[-1].backward()
        self.assertTrue(all(p.grad is None for p in head.prior.parameters()))
        grad = head.classifier.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertLess(float(grad[RETRACT, FEATURES.index("Y")]), 0.)
        self.assertLess(float(grad[EXPAND, FEATURES.index("X")]), 0.)
        torch.optim.SGD(head.classifier.parameters(), lr=.1).step()
        self.assertTrue(torch.equal(head.actions(self.prep), labels))
        # Once the tie is broken, size loss also reaches the trainable controller.
        size = objective(head, row, weights)[2]
        d, = torch.autograd.grad(size, head.classifier.weight)
        self.assertGreater(float(d.abs().sum()), 0.)
        self.assertTrue(torch.isfinite(d).all())

    def test_invalid_bounds_and_ignored_labels(self):
        box = [[-1.]*3, [1.]*3]
        for bounds, tol in ((box, -.01), (box, 1.), (box[::-1], .1), (box[0], .1)):
            with self.assertRaises(ValueError):
                targets(self.prep, bounds, tol)
        labels = torch.tensor([HOLD, HOLD, HOLD, HOLD, EXPAND, -1])
        counts, weights = balance([dict(labels=labels)])
        self.assertEqual(counts, [4, 0, 1])
        self.assertAlmostEqual(float(weights[EXPAND]/weights[HOLD]), 2.)
        self.assertAlmostEqual(float(weights[labels[labels>=0]].mean()), 1., places=6)


if __name__ == "__main__":
    unittest.main()
