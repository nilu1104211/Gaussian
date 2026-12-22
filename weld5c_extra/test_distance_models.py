"""CPU checks for both native P2PNet architectures, the weighted targets and query updates."""
from contextlib import contextmanager
import copy
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "weld5c")]
import engines
from distance_models import DistanceEngine, PROJECTS, distance_loss


@contextmanager
def cpu_dependencies():
    """Keep upstream Python layers and losses. Replace only GPU ops and I/O dependencies."""
    ops = ModuleType("models.pointops.functions.pointops")
    ops.knnquery_heap = lambda k, pts, centers: torch.cdist(centers, pts).topk(k, largest=False).indices
    # The same deterministic subset for native and adapted code. Not a test of CUDA FPS.
    ops.furthestsampling = lambda x, n: torch.linspace(0, x.shape[1] - 1, n).long().expand(len(x), n)
    chamfer = ModuleType("models.Chamfer3D.dist_chamfer_3D")
    chamfer.chamfer_3DDist = lambda: None
    mods = {ops.__name__: ops, chamfer.__name__: chamfer, "open3d": ModuleType("open3d")}
    with patch.dict(sys.modules, mods), patch.object(sys, "argv", sys.argv[:1]), \
         patch.object(sys, "path", list(sys.path)), patch.object(engines, "setup"), \
         patch.object(torch.nn.Module, "cuda", lambda obj: obj), \
         patch.object(torch.Tensor, "cuda", lambda obj: obj):
        yield


class DistanceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        # Load the optimizer's lazy imports outside the temporary upstream module dictionary.
        torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_targets_and_mixed_weights(self):
        with cpu_dependencies():
            cfg = dict(model="Grad-PU", batch_size=2, model_seed=21, distance_step=153, epochs=100)
            engine = DistanceEngine(cfg, HERE, HERE)
            gt = torch.tensor([[0., 10.], [0., 10.]])[:, None, :]
            queries = torch.tensor([[1., 12.], [3., 14.]])[:, None, :]
            pred = torch.zeros_like(queries, requires_grad=True)
            weights = torch.tensor([[1., 1.], [.25, 0.]])
            loss = distance_loss(pred, queries, gt, weights, engine.utils)
            self.assertAlmostEqual(loss.item(), 2 * (1 + 2 + .25 * 3) / 2.25, places=6)
            loss.backward()
            torch.testing.assert_close(pred.grad[:, 0], -2 * weights / weights.sum())
            baseline = engine.utils.get_p2p_loss(engine.args, pred, queries, gt)
            torch.testing.assert_close(distance_loss(pred, queries, gt, torch.ones_like(weights), engine.utils),
                                       baseline)
            zero = distance_loss(pred, queries, gt, torch.zeros_like(weights), engine.utils)
            self.assertEqual(zero.item(), 0.)
            self.assertFalse(torch.autograd.grad(zero, pred)[0].any())

    def test_native_training_and_resume(self):
        for model, step in (("Grad-PU", 153), ("ANCF-Net", 500)):
            with self.subTest(model=model), cpu_dependencies():
                cfg = dict(model=model, batch_size=2, seed=42, model_seed=21, distance_step=step, epochs=100)
                torch.random.default_generator.manual_seed(42)
                rng = torch.random.get_rng_state()
                engine = DistanceEngine(cfg, HERE, HERE)
                self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
                self.assertGreater(engine.net.p2p_regressor.mlp_3.bias.item(), 0)
                batch = dict(input=torch.randn(2, 256, 3) * .2, gt=torch.randn(2, 1024, 3) * .2,
                             weight=torch.ones(2, 1024))
                batch["weight"][1, :512] = 0
                batch["weight"][1, 512:] = .1
                engine.epoch_start(1)
                before = engine.net.p2p_regressor.mlp_3.weight.detach().clone()
                loss = engine.update(batch, 0, 1)
                self.assertTrue(np.isfinite(loss) and loss > 0)
                self.assertFalse(torch.equal(before, engine.net.p2p_regressor.mlp_3.weight))
                engine.epoch_end()
                state = copy.deepcopy(engine.state())
                restored = DistanceEngine(cfg, HERE, HERE)
                restored.restore(state)
                self.assertEqual(restored.scheduler.state_dict(), engine.scheduler.state_dict())
                self.assertEqual(len(restored.optimizer.state), len(engine.optimizer.state))
                self.assertGreater(len(restored.optimizer.state), 0)
                for k, value in engine.net.state_dict().items():
                    torch.testing.assert_close(restored.net.state_dict()[k], value)
                # Exercise the actual upstream regression layers in eval mode.
                restored.net.eval()
                points = batch["input"].transpose(1, 2).contiguous()
                query = points.clone().requires_grad_()
                out = restored.net(points, query).clamp(max=engine.args.max_dist)
                grad = torch.autograd.grad(out.mean(), query)[0]
                self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_full_frame_matches_native_query_loop(self):
        for name, step in (("Grad-PU", 153), ("ANCF-Net", 500)):
            with self.subTest(model=name), cpu_dependencies():
                cfg = dict(model=name, batch_size=2, model_seed=21, distance_step=step, epochs=100)
                engine = DistanceEngine(cfg, HERE, HERE)
                spec = importlib.util.spec_from_file_location("native_test", PROJECTS[name] / "test.py")
                native = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(native)
                # Cheap field for testing all 24 blocks and 10 updates, including clamping.
                engine.net.extract_feature = lambda p: (None, None)
                engine.net.regress_distance = lambda p, q, g, l: .3 * q.square().sum(1, keepdim=True)
                x = np.random.default_rng(42).normal(size=(2048, 3)).astype("f4")
                with torch.inference_mode():
                    actual = engine.predict(x)
                self.assertEqual(actual.shape, (8192, 3))
                self.assertTrue(all(p.requires_grad and p.grad is None for p in engine.net.parameters()))
                self.assertFalse(engine.net.training)
                args = copy.copy(engine.args)
                args.truncate_distance = True
                pts, center, radius = engine.utils.normalize_point_cloud(torch.from_numpy(x).T.contiguous()[None])
                native_output = native.pcd_upsample(args, engine.net, pts)
                expected = (center + native_output * radius).detach()[0].T.numpy()
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
                self.assertFalse(engine.args.truncate_distance)

    def test_dead_head_is_detected(self):
        with cpu_dependencies():
            cfg = dict(model="ANCF-Net", batch_size=2, model_seed=21, distance_step=500, epochs=100)
            engine = DistanceEngine(cfg, HERE, HERE)
            head = engine.net.p2p_regressor.mlp_3
            engine.net.forward = lambda x, q: (head.bias * 0).expand(len(x), 1, q.shape[-1])
            batch = dict(input=torch.randn(2, 256, 3), gt=torch.randn(2, 1024, 3),
                         weight=torch.ones(2, 1024))
            engine.update(batch, 0, 1)
            engine.update(batch, 1, 1)
            with self.assertRaisesRegex(RuntimeError, "zero-gradient"):
                engine.update(batch, 2, 1)


if __name__ == "__main__":
    unittest.main()
