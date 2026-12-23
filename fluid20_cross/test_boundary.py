"""Regression checks for the final Half-constrained refinement."""
import unittest

import numpy as np

from fluid20.proposals import CACHE
from fluid20.refine import retract
from .boundary import MODES, estimates, project
from .final import MODE, refine
from .inference import HEAD, load_cache, load_weights


class BoxTests(unittest.TestCase):
    def test_limits_and_observations(self):
        rng = np.random.default_rng(21)
        raw = rng.normal(size=(8192, 3)).astype("f4")
        raw[2048:2051] = 8*np.eye(3)
        raw[2051:2054] = -7*np.eye(3)
        proposed = raw.copy()
        proposed[2048:] *= .5
        proposed[2060:, 1] *= 6
        ref = retract(raw, .5)
        for local in (False, True):
            y = project(raw, proposed, local=local)
            self.assertEqual(y.dtype, np.float32)
            np.testing.assert_array_equal(raw[:2048], y[:2048])
            np.testing.assert_array_equal(y.max(0), ref.max(0))
            np.testing.assert_array_equal(y.min(0), ref.min(0))
        proposed[0, 1] += 1.
        with self.assertRaises(ValueError):
            project(raw, proposed)

    def test_local_slide_and_fallback(self):
        rng = np.random.default_rng(516)
        raw = rng.uniform(-.3, .3, (8192, 3)).astype("f4")
        raw[0] = [.5, 0., 0.]
        raw[1] = [0., 0., .6]
        raw[2048] = [.5001, .1, .55]
        self.assertEqual(np.linalg.norm(raw-raw.mean(0, dtype="f8"), axis=1).argmax(), 2048)
        y = project(raw, raw, local=True)
        self.assertEqual(y[2048, 0], retract(raw, .5)[2048, 0])
        center = raw.mean(0, dtype="f8")
        self.assertAlmostEqual(np.linalg.norm(y[2048]-center), np.linalg.norm(raw[2048]-center), places=6)
        raw[2048] = [1., 0., 0.]
        np.testing.assert_array_equal(project(raw, raw, local=True), project(raw, raw))

    @unittest.skipUnless(HEAD.is_file() and (CACHE/"outputs").is_dir(), "requires validation cache")
    def test_selection_and_inference_match(self):
        from .evaluate_final import selection
        self.assertEqual(MODE, selection()["selected"])
        key = "F0019CL3S1R1_0013.npz"
        data = load_cache(CACHE/"outputs"/key, CACHE/"candidates"/key)
        weights = load_weights()
        results = estimates(*data, weights)
        self.assertEqual(tuple(results), MODES)
        np.testing.assert_array_equal(refine(*data, weights), results[MODE])


if __name__ == "__main__":
    unittest.main()
