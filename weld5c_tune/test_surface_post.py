"""Run from the repository root with python -m unittest weld5c_tune.test_surface_post."""
import unittest
import numpy as np

if __package__:
    from .surface_post import adjust_surface, retract
else:
    from surface_post import adjust_surface, retract


class SurfacePostTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        xyz = rng.uniform(-1, 1, (8192, 3)).astype(np.float32)
        xyz[:, 2] *= .05
        xyz[:2] = [[-1, -1, -.05], [1, 1, .05]]
        xyz[2048:2050] = [[-1.125, .25, .075], [.75, 1.125, -.075]]
        self.xyz = xyz

    def test_only_overshoot_is_retracted(self):
        y = self.xyz
        z = retract(y)
        np.testing.assert_array_equal(y[:2048], z[:2048])
        np.testing.assert_array_equal(y[2050:], z[2050:])
        np.testing.assert_allclose(z[2048:2050], [[-1.109375, .25, .071875], [.75, 1.109375, -.071875]])

    def test_off_and_half_controls(self):
        y = self.xyz
        np.testing.assert_array_equal(y, retract(y, 0))
        clipped = np.clip(y, y[:2048].min(0), y[:2048].max(0))
        np.testing.assert_array_equal(retract(y, .5), clipped + np.float32(.5) * (y - clipped))

    def test_end_to_end(self):
        y = self.xyz.copy()
        r = retract(y)
        q = adjust_surface(y)
        np.testing.assert_array_equal(y, self.xyz)
        self.assertEqual(q.dtype, np.float32)
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.any(q[2048:] != r[2048:]))
        np.testing.assert_array_equal(q[:2048], y[:2048])
        np.testing.assert_array_equal(q.min(0), r.min(0))
        np.testing.assert_array_equal(q.max(0), r.max(0))

    def test_bad_input(self):
        for fraction in [-.1, 1.1, np.nan]:
            with self.assertRaises(ValueError):
                retract(self.xyz, fraction)
        for bad in [self.xyz[1:], self.xyz.astype(np.float64), self.xyz * np.nan]:
            with self.assertRaises(ValueError):
                adjust_surface(bad)


if __name__ == '__main__':
    unittest.main()
