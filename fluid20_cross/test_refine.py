"""Checks for the post-FPS operator, including the previous inference paths."""
from itertools import product
import unittest

import numpy as np
from scipy.spatial import ConvexHull

from fluid20.inference import apply as previous
from fluid20.refine import N, ROOT, describe, retract
from .inference import HEAD, apply, load_cache, load_weights, selected_indices
from .refine import BASELINE, MODES, exposure, radial_weights, variants


class ExposureTests(unittest.TestCase):
    def test_radial_evidence(self):
        # Two groups of equally many anchors at radii one and three.
        obs = np.tile([[1., 0., 0.], [-1., 0., 0.], [3., 0., 0.], [-3., 0., 0.]], (N//4, 1))
        base = np.vstack([obs, [[.5, 0., 0.], [2., 0., 0.], [2., 0., 0.], [4., 0., 0.]]])
        delta = np.zeros_like(base)
        delta[N:, 0] = [.1, .1, -.1, .1]
        w = radial_weights(base, delta)
        np.testing.assert_array_equal(w["support_symmetric"], [0., .5, .5, 1.])
        np.testing.assert_array_equal(w["support_rank"], [0., .5, 1., 1.])
        np.testing.assert_array_equal(w["support_rms"], [0., 0., 1., 1.])
        # Similarity transformations do not change which residuals are trusted.
        other = radial_weights(7*base[:, ::-1]+[1., 2., 3.], 7*delta[:, ::-1])
        for mode in w:
            np.testing.assert_array_equal(w[mode], other[mode])

    def test_incident_normals_and_interior(self):
        cube = np.array(list(product([-1., 1.], repeat=3))+[(0., 0., 0.)])
        d = cube.copy()
        d[1] *= -1
        d[-1] = .1
        exposed, inward = exposure(cube, d)
        self.assertEqual(np.flatnonzero(exposed).tolist(), list(range(8)))
        self.assertEqual(np.flatnonzero(inward).tolist(), [1])
        # Translation does not change the incident half-space test.
        for a, b in zip((exposed, inward), exposure(cube + [1., -5., 2.], d)):
            np.testing.assert_array_equal(a, b)

    def test_flat_fallback(self):
        cloud = np.array(list(product([-1., 1.], [-1., 1.], [0.])))
        self.assertTrue(all(x.all() for x in exposure(cloud, cloud)))


class RefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(123)
        a = rng.normal(size=(2048+24576, 3))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        a = (a * rng.uniform(.99, 1.01, size=(len(a), 1))).astype("f4")
        cls.observed, cls.pool = a[:N], a[N:]
        cls.ids = np.arange(6144)
        cls.raw = np.concatenate((cls.observed, cls.pool[cls.ids]))
        cls.weights = (rng.normal(size=(2, 10)).astype("f4"), np.zeros(2, dtype="f4"))
        cls.data = cls.raw, cls.pool, cls.ids, cls.weights
        cls.raw.setflags(write=False)
        cls.pool.setflags(write=False)
        cls.result = variants(*cls.data)

    def test_controls(self):
        self.assertEqual(tuple(self.result), (BASELINE, *MODES))
        for left, right in [(BASELINE, "t5_gain"), ("support_cross", "adaptive_cross")]:
            y = previous(self.raw, right, weights=self.weights, candidates=self.pool, indices=self.ids)
            np.testing.assert_array_equal(self.result[left], y)

    def test_anchors_center_and_radius(self):
        center = self.raw.mean(0, dtype="f8")
        radius = np.linalg.norm(self.raw-center, axis=1).max()
        for y in self.result.values():
            self.assertEqual(y.dtype, np.float32)
            np.testing.assert_array_equal(y[:N], self.observed)
            np.testing.assert_allclose(y.mean(0, dtype="f8"), center, atol=1e-7, rtol=0)
            self.assertEqual(np.linalg.norm(y-center, axis=1).max(), radius)
            self.assertFalse(np.array_equal(y, self.raw))

    def test_protected_vertices(self):
        base = self.result[BASELINE]
        ids = ConvexHull(base).vertices
        out = self.result["half_hull"]
        np.testing.assert_array_equal(out[ids], base[ids])
        self.assertTrue(np.any(out[N:] != base[N:]))

    def test_single_branch_and_invalid_inputs(self):
        for mode in MODES:
            single = variants(*self.data, modes=(mode,))
            self.assertEqual(tuple(single), (mode,))
            np.testing.assert_array_equal(single[mode], self.result[mode])
        with self.assertRaises(ValueError):
            variants(*self.data, modes=("invalid",))
        with self.assertRaises(ValueError):
            variants(self.raw, self.pool, self.ids[::-1], self.weights)
        with self.assertRaises(ValueError):
            variants(self.raw, None, None, self.weights)

    def test_matching_and_boundary(self):
        duplicate = self.pool.copy()
        duplicate[-1] = duplicate[0]
        np.testing.assert_array_equal(selected_indices(self.raw, duplicate), self.ids)
        _, step, boundary = describe(self.raw, self.weights, duplicate, self.ids)
        np.testing.assert_array_equal(step[0], 0.)
        np.testing.assert_array_equal(boundary[N], retract(self.raw, .5)[N])
        half = retract(self.raw, .5)
        self.assertTrue((boundary >= np.minimum(half, self.raw)-1.e-7).all())
        self.assertTrue((boundary <= np.maximum(half, self.raw)+1.e-7).all())


CACHE = ROOT/"tmp/fluid20/val810"


@unittest.skipUnless(HEAD.is_file() and (CACHE/"outputs").is_dir(), "requires B50 replay and Fluid20 weights")
class ReplayTests(unittest.TestCase):
    def test_real_frame(self):
        name = "F0019CL3S1R1_0013.npz"
        raw, xyz, ids = load_cache(CACHE/"outputs"/name, CACHE/"candidates"/name)
        weights = load_weights()
        out = variants(raw, xyz, ids, weights)
        np.testing.assert_array_equal(apply(raw, xyz, ids, weights=weights), out["support_rank"])
        np.testing.assert_array_equal(out[BASELINE], previous(raw, "t5_gain", weights=weights))
        for mode, y in out.items():
            np.testing.assert_array_equal(y[:N], raw[:N], err_msg=mode)


if __name__ == "__main__":
    unittest.main()
