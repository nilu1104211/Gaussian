"""CPU checks for graph patches, original model losses, and coordinate restoration."""
import importlib.util
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import apu


class APUTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        self.addCleanup(np.random.set_state, np.random.get_state())
        torch.set_num_threads(2)
        torch.random.default_generator.manual_seed(42)
        np.random.seed(42)
        apu._upstream.cache_clear()
        self.addCleanup(apu._upstream.cache_clear)
        p2 = patch.object(apu, "pointnet2", return_value=object())
        p2.start()
        self.addCleanup(p2.stop)

    def test_packed_knn(self):
        xyz = torch.tensor([[0., 0., 0.], [2., 0., 0.], [1., 0., 0.], [3., 0., 0.]])
        idx, d = apu._knn(2, xyz, xyz[[0, 3]], torch.tensor([2, 4]), torch.tensor([1, 2]))
        self.assertEqual(idx.tolist(), [[0, 1], [3, 2]])
        self.assertEqual(d.tolist(), [[0., 2.], [0., 2.]])
        with self.assertRaises(ValueError):
            apu._knn(2, xyz, xyz, torch.tensor([1, 4]), torch.tensor([2, 4]))

    def test_training_step(self):
        # Only redirect explicit device transfers. Exercise the actual upstream
        # transformer, dual forward, all three losses and AdamW on the CPU.
        original = {name: sys.modules.get(name) for name in ("models", "optimizer", "utils", "engine",
                                                             "third_party", "pointops_cuda")}
        x = torch.randn(1, 256, 3) / 3
        gt = torch.randn(1, 1024, 3) / 3
        before = x.clone(), gt.clone()
        with patch.object(torch.Tensor, "cuda", lambda t, *a, **kw: t):
            net = apu.build()
            opt = apu.optim(net)
            self.assertIsInstance(opt, torch.optim.AdamW)
            self.assertAlmostEqual(opt.param_groups[0]["weight_decay"], .1)
            self.assertAlmostEqual(apu.lr_at(0), 1e-6)
            self.assertAlmostEqual(apu.lr_at(.1), 5e-4)
            self.assertAlmostEqual(apu.lr_at(.5), .0002505)
            src = apu._upstream()
            with patch.object(src, "proj", wraps=src.proj) as proj, \
                    patch.object(src, "augmchamfer", wraps=src.augmchamfer) as chamfer:
                loss = apu.loss(net, x, gt)
            self.assertEqual((chamfer.call_count, proj.call_count), (1, 2))
            self.assertEqual(loss.shape, ())
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            grads = [p for p in net.parameters() if p.grad is not None]
            self.assertTrue(grads and all(torch.isfinite(p.grad).all() for p in grads))
            param = max(grads, key=lambda p: p.grad.abs().max().item())
            old = param.detach().clone()
            opt.step()
            self.assertFalse(torch.equal(old, param))
        self.assertTrue(torch.equal(x, before[0]) and torch.equal(gt, before[1]))
        for name, module in original.items():
            self.assertIs(sys.modules.get(name), module)

    def test_augmentation_matches_upstream_rotation(self):
        spec = importlib.util.spec_from_file_location("apu_patch_ref", apu.SOURCE / "datasets/pu1k_patches.py")
        ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ref)
        x = torch.randn(2, 256, 3)
        gt = x.repeat(1, 4, 1)
        with patch.object(apu._config(), "rotation_aug", 1.), patch.object(apu._config(), "noise_aug", 0.):
            state = torch.random.get_rng_state()
            torch.rand(2, 1)
            angles = torch.rand(2, 3) * (2 * np.pi)
            expected = torch.stack([torch.from_numpy(ref.rotate_pointcloud(a.numpy(), v.numpy()))
                                    for a, v in zip(x, angles)])
            torch.random.set_rng_state(state)
            obs, clean, dense = apu._augment(x, gt)
        torch.testing.assert_close(clean, expected)
        torch.testing.assert_close(dense, expected.repeat(1, 4, 1))
        torch.testing.assert_close(obs.sort(1).values, clean.sort(1).values)
        self.assertFalse(torch.equal(obs, clean))

    def test_graph_and_frame(self):
        # Two separated components must stay disconnected in 16-NN geodesic queries.
        x = torch.rand(2048, 3)
        x[1024:, 0] += 5
        x[:, 2] = 0
        ids = apu._patch_ids(x.numpy(), 17)
        self.assertEqual(ids.shape, (48, 256))
        self.assertTrue(((ids < 1024) == (ids[:, :1] < 1024)).all())
        self.assertEqual(len(np.unique(ids[:, 0])), 48)

        class Repeat(torch.nn.Module):
            def forward(self, data, upsampling):
                self.assertions(data, upsampling)
                coarse = torch.zeros(len(data["pointcloud"]), 1024, 3)
                refined = data["pointcloud"].repeat(1, 4, 1)
                return ({"outputs": {"points_logits": coarse}},
                        {"outputs": {"points_logits": refined}})

        def check(data, upsampling):
            self.assertFalse(net.training or torch.is_grad_enabled())
            self.assertEqual(upsampling, 4)
            self.assertTrue((data["point_cloud_dims_max"] > data["point_cloud_dims_min"]).all())
            local = data["pointcloud"]
            self.assertLess(local.mean(1).abs().max(), 1e-5)
            torch.testing.assert_close(local.norm(dim=-1).amax(1), torch.ones(len(local)))

        net = Repeat()
        net.assertions = check
        with patch.object(apu, "fps", side_effect=lambda points, n, seed: points[:n]) as fps:
            y, stats = apu.predict_with_stats(net, x, 17)
        self.assertTrue(net.training)
        self.assertEqual(fps.call_args.args[1:], (8192, None))
        self.assertEqual(stats["native_points"], 48 * 1024)
        self.assertEqual(stats["passes"], 12)
        torch.testing.assert_close(y, x[ids[:8]].repeat(1, 4, 1).reshape(8192, 3))
        with self.assertRaises(ValueError):
            apu.predict_with_stats(net, torch.ones_like(x), 17)


if __name__ == "__main__":
    unittest.main()
