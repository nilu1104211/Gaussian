"""Small CPU tests for the C3 path. No stored predictions or weights required."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from . import network


class NetworkTest(unittest.TestCase):
    def test_plane_and_volume(self):
        x = np.random.default_rng(17).uniform(-1, 1, (2048, 3)).astype("f4")
        q, height, active = network.gate(x)
        self.assertTrue(q < .65 and height >= .60 and active)
        x[:, 2] = 0
        q, height, active = network.gate(x)
        self.assertLess(q, .65)
        self.assertEqual(height, 0.)
        self.assertFalse(active)

    def test_bypass_skips_both_modules(self):
        points = np.random.default_rng(2).uniform(-1, 1, (2048, 3)).astype("f4")
        points[:, 2] = 0
        backbone, head = Mock(training=False), Mock(training=False)
        backbone._fluid24_domain = head._fluid24_domain = "weld"
        corrector, residual = Mock(), Mock()
        with patch.object(network, "_backend"), patch.object(network, "seed_frame"), \
             patch.object(network, "patch_candidates", return_value=(torch.zeros(1, 3, 24576), 0, 1)) as run, \
             patch.object(network, "anchored_fps") as fps, patch.object(network, "selected_indices"), \
             patch.object(network, "apply") as refine:
            result, active = network.predict(backbone, head, points, 23, corrector, residual)
        self.assertFalse(active)
        self.assertIs(result, refine.return_value)
        self.assertIs(run.call_args.args[0], backbone)
        self.assertIs(run.call_args.args[1], points)
        self.assertIs(fps.call_args.args[0], points)
        corrector.correct.assert_not_called()
        residual.assert_not_called()

    def test_patch_features_and_residual_gradient(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(41)
            model = network.build_net("B").eval().requires_grad_(False)
            points = torch.randn(1, 3, 32)
            layer = torch.nn.Conv1d(64, 3, 1)
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
            base, hidden = network.patch_features(model.refinement_stage, points)
            self.assertTrue(torch.equal(base, model.refinement_stage(points)))
            self.assertEqual(hidden.shape, (1, 64, 32))
            adjusted = network._Adjusted(model, layer)(points)
            self.assertTrue(torch.equal(adjusted, model(points)))
            adjusted.sum().backward()
            self.assertGreater(layer.bias.grad.norm().item(), 0.)
            self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
