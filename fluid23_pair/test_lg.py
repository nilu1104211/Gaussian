"""CPU checks for the LGSur-Net adapter. No CUDA extension is loaded."""
import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import torch

from . import lg


class LGTest(unittest.TestCase):
    def test_warmup_and_cosine(self):
        opt = lg.optim(torch.nn.Linear(1, 1))
        self.assertIsInstance(opt, torch.optim.Adam)
        self.assertEqual(opt.param_groups[0]["lr"], 1e-4)
        for progress, expected in [(0, 0), (15/400, 5e-5), (30/400, 1e-4),
                                   (215/400, 5.5e-5), (1, 1e-5)]:
            self.assertAlmostEqual(lg.lr_at(progress), expected, places=12)

    def test_plane_loss_is_sign_invariant_and_differentiable(self):
        grid = torch.linspace(-1, 1, 32)
        xy = torch.cartesian_prod(grid, grid)
        target = torch.cat((xy, torch.zeros_like(xy[:, :1])), 1).unsqueeze(0)
        offset = torch.tensor(0.01, requires_grad=True)
        normal = torch.tensor([0., 0., -1.]).expand_as(target)

        def forward(x, up_ratio):
            self.assertEqual(x.shape, (1, 3, 256))
            self.assertTrue(x.is_contiguous())
            self.assertEqual(up_ratio, 4)
            return dict(dense_pc=(target + offset * normal).transpose(1, 2),
                        dense_n=normal.transpose(1, 2))

        value = lg.loss(forward, target[:, ::4, :], target)
        self.assertEqual(value.ndim, 0)
        self.assertAlmostEqual(value.item(), 0.01, places=6)
        value.backward()
        self.assertAlmostEqual(offset.grad.item(), 2.0, places=5)
        with self.assertRaises(ValueError):
            lg.loss(forward, target[:, ::4, :], target[:, :512])

    def test_frame_normalization_rng_and_pool(self):
        calls = []
        obs = torch.randn(2048, 3, generator=torch.Generator().manual_seed(123))

        def forward(x, up_ratio):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(x.shape, (8, 3, 256))
            self.assertTrue(torch.allclose(x.mean(-1), torch.zeros(8, 3), atol=5e-7))
            self.assertTrue(torch.allclose(x.norm(dim=1).amax(-1), torch.ones(8)))
            calls.append(torch.randint(16, (8, 256)))
            return {"dense_pc": x.repeat_interleave(up_ratio, dim=-1)}

        def sample(points, n, seed):
            self.assertEqual(seed, 51)
            self.assertIn((len(points), n), [(2048, 24), (24576, 8192)])
            return points[:n]

        state = torch.get_rng_state()
        with patch.object(lg, "fps", side_effect=sample):
            out, stats = lg.predict_with_stats(forward, obs, 51)
            lg.predict_with_stats(forward, obs, 51)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertTrue(torch.equal(torch.cat(calls[:3]), torch.cat(calls[3:])))
        self.assertEqual(out.shape, (8192, 3))
        self.assertTrue(torch.allclose(out[::1024], obs[:8], atol=1e-6))
        self.assertEqual(stats, dict(native_points=24576, passes=3))

    def test_real_network_xyz_cross_and_uv_reload(self):
        # Use a CPU stand-in for UV grid indexing only. Run the upstream
        # convolution, Gaussian surface, derivative and cross-product code.
        module = ModuleType("pointnet2_ops")
        utils = module.pointnet2_utils = ModuleType("pointnet2_ops.pointnet2_utils")
        utils.furthest_point_sample = lambda x, n: torch.arange(n).expand(len(x), n)
        utils.gather_operation = lambda x, i: x.gather(2, i[:, None].expand(-1, 3, -1))
        stubs = {module.__name__: module, utils.__name__: utils}
        self.addCleanup(lg._model.cache_clear)
        lg._model.cache_clear()
        with patch.dict(sys.modules, stubs), patch.object(lg, "pointnet2", return_value=utils), \
                patch.object(torch.Tensor, "cuda", lambda t: t), \
                patch.object(torch.nn.Module, "cuda", lambda m: m), \
                patch.object(torch, "cross", wraps=torch.cross) as cross, torch.no_grad():
            net = lg.build().eval()
            self.assertEqual(net.uv_set.shape, (16, 4, 2))
            saved = {k: v.clone() for k, v in net.state_dict().items()}
            net.uv_set.zero_()
            net.load_state_dict(saved)
            self.assertTrue(torch.equal(net.uv_set, saved["uv_set"]))
            output = net(torch.randn(3, 3, 16), up_ratio=4)
            self.assertEqual(cross.call_args.kwargs["dim"], -1)
            for key in ("dense_pc", "dense_n"):
                self.assertEqual(output[key].shape, (3, 3, 64))
                self.assertTrue(torch.isfinite(output[key]).all())


if __name__ == "__main__":
    unittest.main()
