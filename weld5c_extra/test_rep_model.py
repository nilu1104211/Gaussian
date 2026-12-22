"""CPU checks for RepKPU. Run in a separate process, as for the native training worker."""
from contextlib import contextmanager
import io
import os
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "weld5c")]
import engines
from rep_model import RepEngine, weighted_cd


def distance(p, q):
    squared = (p[:, :, None, :] - q[:, None, :, :]).square().sum(-1)
    a, i = squared.min(2)
    b, j = squared.min(1)
    return a, b, i.int(), j.int()


@contextmanager
def cpu_operators():
    """Exercise the real adapter/network on CPU. Stand-ins check shapes, not CUDA equivalence."""
    calls = []
    def fps(x, count):
        calls.append((x.shape[1], count))
        return torch.arange(count).expand(len(x), -1)

    ops = ModuleType("models.pointops.functions.pointops")
    ops.furthestsampling = fps
    ops.knnquery_heap = lambda k, x, q: torch.cdist(q, x).topk(k, largest=False).indices
    chamfer = ModuleType("models.Chamfer3D.dist_chamfer_3D")
    chamfer.chamfer_3DDist = lambda: distance
    modules = {ops.__name__: ops, chamfer.__name__: chamfer, "open3d": ModuleType("open3d")}
    as_tensor = torch.as_tensor
    def cpu_tensor(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return as_tensor(*args, **kwargs)

    def keep(tensor):
        return tensor

    with patch.dict(sys.modules, modules), patch.object(sys, "argv", sys.argv[:1]), \
         patch.object(sys, "path", list(sys.path)), patch.object(engines, "setup"), \
         patch.object(torch.nn.Module, "cuda", keep), patch.object(torch.Tensor, "cuda", keep), \
         patch.object(torch, "as_tensor", cpu_tensor), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
        yield calls


class RepTests(unittest.TestCase):
    def test_mixed_confidence_and_zero_gradients(self):
        target = torch.tensor([[0., 10.], [0., 10.]])[:, :, None].requires_grad_()
        pred = torch.tensor([[1., 12.], [3., 14.]])[:, :, None].requires_grad_()
        w = torch.tensor([[1., 1.], [.25, 0.]])
        loss = weighted_cd(pred, target, w, distance)
        self.assertAlmostEqual(loss.item(), 1000 * (1 + 2 + .25 * 3) / 2.25, places=3)
        loss.backward()
        self.assertEqual(pred.grad[1, 1].item(), 0.)
        self.assertEqual(target.grad[1, 1].item(), 0.)
        zero = weighted_cd(pred, target, torch.zeros_like(w), distance)
        self.assertEqual(zero.item(), 0.)
        self.assertFalse(torch.autograd.grad(zero, pred)[0].any())

    def test_native_network_optimizer_resume_and_frame(self):
        with cpu_operators() as calls:
            cfg = dict(model="RepKPU", batch_size=2, seed=42, model_seed=21, epochs=100, steps_per_epoch=1)
            engine = RepEngine(cfg, ROOT, ROOT)
            self.assertEqual(engine.adapter.args.seed, 21)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual([g["lr"] for g in engine.optimizer.param_groups], [.001, .0001])
            rng = torch.Generator().manual_seed(42)
            target = torch.randn(2, 1024, 3, generator=rng) * .2
            pred = torch.randn(2, 1024, 3, generator=rng).requires_grad_()
            w = torch.ones(2, 1024)
            native = engine.adapter.utils.get_cd_loss(engine.adapter.args, pred.transpose(1, 2),
                                                       target.transpose(1, 2))
            ours = weighted_cd(pred, target, w, distance)
            torch.testing.assert_close(ours, native)
            torch.testing.assert_close(torch.autograd.grad(ours, pred)[0], torch.autograd.grad(native, pred)[0])
            w[1, ::2] = 0.
            w[1, 1::2] = .1
            batch = dict(input=target[:, :256], gt=target, weight=w, patch_index=torch.arange(2))
            engine.epoch_start(1)
            self.assertTrue(np.isfinite(engine.update(batch, 0, 1)))
            self.assertGreater(engine.adapter.health["parameter_step_max"], 0.)
            engine.epoch_end()
            self.assertAlmostEqual(engine.optimizer.param_groups[0]["lr"], .001 * .05**(1/150))
            stream = io.BytesIO()
            torch.save(engine.state(), stream)
            stream.seek(0)
            resumed = RepEngine(cfg, ROOT, ROOT)
            resumed.restore(torch.load(stream, map_location="cpu", weights_only=True))
            for instance in (engine, resumed):
                instance.epoch_start(2)
                self.assertTrue(instance.net.training)
                instance.update(batch, 1, 2)
                instance.epoch_end()
            torch.testing.assert_close(resumed.state(), engine.state())
            source = np.random.default_rng(77).normal(size=(2048, 3)).astype("f4")
            out = resumed.predict(source)
            self.assertFalse(resumed.net.training)
            self.assertEqual(out.shape, (8192, 3))
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.isfinite(out).all())
            self.assertEqual(calls, [(2048, 24), (24576, 8192)])


if __name__ == "__main__":
    unittest.main()
