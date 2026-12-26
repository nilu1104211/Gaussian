"""Offline CPU checks for the SPU-IMR adapter, without importing any CUDA extension."""
import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import spu


class SpuAdapterTest(unittest.TestCase):
    def test_self_supervised_three_terms_contiguous_in_tail_batch(self):
        x = torch.zeros(1, 2048, 3)
        y = torch.ones(1, 3, 16, requires_grad=True)
        terms = []

        def emd(output, target):
            self.assertTrue(output.is_contiguous() and target.is_contiguous())
            terms.append(output)
            return (output - target).mean()

        def forward(data):
            self.assertTrue(torch.equal(data, x))
            return tuple((k * y).transpose(1, 2) for k in (1, 2, 3, 0))

        module = SimpleNamespace(utils=SimpleNamespace(get_emd_loss=emd))
        with patch.object(spu, "_upstream", return_value=module):
            result = spu.loss(SimpleNamespace(model_1=forward), x, object())
        self.assertEqual(len(terms), 3)
        self.assertEqual(result.ndim, 0)
        self.assertEqual(result.item(), 6)
        result.backward()
        self.assertTrue(torch.isfinite(y.grad).all())

    def test_block_filter_includes_self(self):
        points = torch.rand(383, 3, generator=torch.Generator().manual_seed(27))
        points[-1].fill_(10.0)
        distances = torch.cdist(points, points).topk(30, largest=False).values
        expected = points[distances.mean(1) < 2 * distances.mean()]
        self.assertTrue(torch.equal(spu._filter(points, chunk=37), expected))

    def test_passes_rng_restoration_and_final_start(self):
        calls = []

        class FakeNetwork(torch.nn.Module):
            def forward(self, batch, device, idxy, vis):
                self_check = (not self.training and not torch.is_grad_enabled() and vis)
                calls.append((idxy, self_check, torch.randint(2048, (1,)).item()))
                return batch.repeat(1, 2, 1)

        def sample(points, n, seed):
            self.assertIsNone(seed)
            self.assertEqual(points.shape, (32768, 3))
            self.assertEqual(n, 8192)
            self.assertEqual(torch.randint(len(points), (1,)).item(), expected_start)
            return points[:n]

        expected = []
        for i in range(8):
            gen = torch.Generator().manual_seed(i)
            expected.append((i, True, torch.randint(2048, (1,), generator=gen).item()))
        expected_start = torch.randint(32768, (1,), generator=gen).item()
        model = FakeNetwork()
        rng = torch.get_rng_state()
        with patch.dict(sys.modules, {__package__ + ".sampling": SimpleNamespace(fps=sample)}), \
                patch.object(spu, "_filter", side_effect=lambda p: p):
            output, stats = spu.predict_with_stats(model, torch.zeros(2048, 3), 44)
        self.assertEqual(output.shape, (8192, 3))
        self.assertEqual(calls, expected)
        self.assertEqual(stats, dict(native_points=32768, passes=8, merged_points=32768, guarded=0))
        self.assertTrue(model.training and torch.equal(torch.get_rng_state(), rng))

    @unittest.skipUnless(importlib.util.find_spec("timm"), "requires timm")
    def test_optimizer_restart(self):
        opt, schedule = spu.optim(torch.nn.Linear(1, 1), 240)
        self.assertEqual(schedule.warmup_t, 2)
        self.assertEqual(opt.param_groups[0]["lr"], 1e-5)
        schedule.step(30)
        other, resumed = spu.optim(torch.nn.Linear(1, 1), 240)
        other.load_state_dict(opt.state_dict())
        resumed.load_state_dict(schedule.state_dict())
        for i in (31, 120, 240):
            schedule.step(i)
            resumed.step(i)
            self.assertEqual(opt.param_groups[0]["lr"], other.param_groups[0]["lr"])


if __name__ == "__main__":
    unittest.main()
