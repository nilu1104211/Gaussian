"""CPU tests with synthetic labels only, including degenerate PCA neighborhoods."""
import unittest

import numpy as np
import torch

from fluid18_refine.metrics import point_scores
from .loss import loss_terms, prepare_target


def sample(gt, factor=0.27):
    row = dict(gt=gt, factor=factor, span=np.ptp(gt.astype("f8"), axis=0)*factor)
    prepare_target(row)
    return row


class TrainingLossTests(unittest.TestCase):
    def test_cd_and_span_against_protocol(self):
        rng = np.random.default_rng(21)
        gt = rng.normal(size=(8192, 3)).astype("f4")
        cloud = gt.copy()
        cloud[2048:] += rng.normal(0., .08, size=(6144, 3))
        row = sample(gt)
        pred = torch.tensor(cloud, requires_grad=True)
        terms = loss_terms(pred, row)
        expected = point_scores(cloud, gt)["CD"]
        span = np.ptp(cloud.astype("f8"), axis=0)*row["factor"]
        self.assertEqual(tuple(terms.shape), (3,))
        self.assertAlmostEqual(terms[0].item(), expected, delta=2.e-8)
        self.assertAlmostEqual(terms[2].item(), np.linalg.norm(span-row["span"])/np.sqrt(3),
                               delta=2.e-8)
        for loss in terms:
            grad, = torch.autograd.grad(loss, pred, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)

    def test_surface_only_measures_normal_error_of_generated_points(self):
        xy = np.indices((128, 64)).reshape(2, -1).T
        gt = np.column_stack((xy, np.zeros(len(xy)))).astype("f4")
        row = sample(gt)
        pred = torch.from_numpy(gt.copy())
        pred[2048:, 0] += .1
        self.assertEqual(loss_terms(pred, row)[1].item(), 0.)
        # Opposite signed anchor perturbations keep the same normal centroid.
        pred[100, 2], pred[101, 2] = .1, -.1
        self.assertEqual(loss_terms(pred, row)[1].item(), 0.)
        pred[4096, 2] = .1
        self.assertGreater(loss_terms(pred, row)[1].item(), 0.)

    def test_line_does_not_define_a_surface(self):
        gt = np.zeros((8192, 3), dtype="f4")
        gt[:, 0] = np.linspace(-1., 1., len(gt))
        row = sample(gt)
        pred = torch.from_numpy(gt.copy())
        pred[2048:, 2] = .1
        self.assertEqual(loss_terms(pred, row)[1].item(), 0.)

    def test_size_gradient_is_bounded_even_for_missing_geometry(self):
        gt = np.random.default_rng(21).uniform(-1., 1., (8192, 3)).astype("f4")
        pred = torch.tensor(gt, requires_grad=True)
        for missing in (0., 1., 1000.):
            row = dict(gt=gt, factor=.5, span=.5*np.ptp(gt.astype("f8"), axis=0)+missing)
            prepare_target(row)
            size = loss_terms(pred, row)[2]
            grad, = torch.autograd.grad(size, pred)
            self.assertTrue(torch.isfinite(grad).all())
            if missing:
                self.assertAlmostEqual(grad.norm().item(), .5*np.sqrt(2/3), places=6)
            else:
                self.assertEqual(size.item(), 0.)
                self.assertEqual(grad.norm().item(), 0.)


if __name__ == "__main__":
    unittest.main()
