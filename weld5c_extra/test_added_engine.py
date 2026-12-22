"""CPU-only tests. Stand-ins exercise CUDA operator interfaces, not GPU kernels."""
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "compare/phys_liquid"), str(HERE.parent / "compare")]
from added_engine import AddedEngine, adversarial, dt_emd, gat_emd
from added_models import AddedAdapter


class Transport:
    """A non-symmetric transport to distinguish target and prediction axes."""
    @staticmethod
    def approxmatch_forward(x, y):
        eye = torch.eye(x.shape[1])
        return (eye.roll(1, 0) * .75 + eye * .25).repeat(len(x), 1, 1)

    @staticmethod
    def matchcost_forward(x, y, match):
        return ((y[:, :, None] - x[:, None]).square().sum(-1) * match).sum((1, 2))

    @staticmethod
    def matchcost_backward(grad, x, y, match):
        dx = ((x[:, None] - y[:, :, None]) * match[..., None]).sum(1)
        return 2 * dx * grad[:, None, None], None


def auction(x, y, eps, iters):
    assert (eps, iters) == (1.0, 512)
    idx = torch.arange(y.shape[1]).roll(1).repeat(len(y), 1)
    return (x - y.roll(1, 1)).square().sum(-1), idx.int()


class SmallNet(nn.Module):
    def __init__(self, dt):
        super().__init__()
        self.dt = dt
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        pred = x.repeat_interleave(4, dim=2) * self.scale
        return (pred * .9, pred) if self.dt else pred


def fixture(dt=False):
    e = AddedEngine.__new__(AddedEngine)
    e.name = "PU-DT" if dt else "PU-GAT"
    a = e.adapter = AddedAdapter.__new__(AddedAdapter)
    a.kind = e.name
    a.net = e.net = SmallNet(dt)
    a.optimizer = e.optimizer = torch.optim.Adam(e.net.parameters(), lr=.001)
    a.loss_fn = SimpleNamespace(
        get_discriminator_loss_single=lambda x, label: (x - int(label)).square().mean(),
        get_generator_loss=lambda x: (x - 1).square().mean(),
        get_repulsion_loss=lambda x: x.new_zeros(()),
        get_uniform_loss=lambda x: x.new_zeros(()),
        emd=auction,
    )
    a.native_args = dict(emd_w=100, repulsion_w=10, gan_w=.5, uniform_w=10)
    a.args = SimpleNamespace(fidelity_feq=10, use_l2=False, fidelity_w=100,
                             num_point=256, patch_num_ratio=3, use_big_patch=False)
    a.adjust_gamma = lambda freq, epoch: .01
    a.adjust_lr = lambda *args: None
    a.health = dict(updates=0, zero_gradient_streak=0)
    a.warmup_steps = 0
    a.discriminator = a.optimizer_d = None
    a.schedulers = []
    if not dt:
        e.emd_ops = Transport
        a.discriminator = nn.Conv1d(3, 1, 1)
        a.optimizer_d = torch.optim.Adam(a.discriminator.parameters(), lr=.0001)
        a.schedulers = [torch.optim.lr_scheduler.MultiStepLR(a.optimizer_d, [50, 80], gamma=.2)
                        for _ in range(2)]
    return e


class TestAddedEngine(unittest.TestCase):
    def test_constructor_selects_native_dt_runtime(self):
        old_emd = SimpleNamespace(__name__="pufm_emd_128")
        dt_emd_ops = SimpleNamespace(__name__="emd")
        modules = {"emd": old_emd, "engines": SimpleNamespace(setup=lambda name: None),
                   "utils": SimpleNamespace(pc_util=object())}
        a = fixture(True).adapter
        a.args.use_emd = True
        a.args.use_hd = a.args.use_repulse = a.args.use_uniform = False

        def native(name):
            if name == "emd":
                self.assertNotIn("emd", sys.modules)
                return dt_emd_ops
            return object()

        with patch.dict(sys.modules, modules), patch("added_models.AddedAdapter", return_value=a), \
                patch("added_engine.importlib.import_module", side_effect=native):
            engine = AddedEngine(dict(model="PU-DT"), HERE, HERE)
            self.assertIs(engine.emd_ops, dt_emd_ops)

    def test_gat_native_scale_and_target_confidence(self):
        x = torch.randn(2, 3, 3, requires_grad=True)
        y = torch.randn_like(x)
        w = torch.tensor([[1., 1., 1.], [0., .3, .1]])
        transport = Transport.approxmatch_forward(x, y)
        full = Transport.matchcost_forward(x, y, transport).mean()
        torch.testing.assert_close(gat_emd(x, y, torch.ones_like(w), Transport), full)
        expected = (transport * (x[:, None] - y[:, :, None]).square().sum(-1)).sum(2)
        expected = (expected * w).sum() * 3 / w.sum()
        loss = gat_emd(x, y, w, Transport)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.autograd.grad(expected, x)[0])
        y[1, 0] += 100
        torch.testing.assert_close(gat_emd(x, y, w, Transport), loss)

    def test_dt_weight_follows_assignment_and_exact_matches(self):
        x = torch.zeros(2, 3, 3, requires_grad=True)
        y = torch.zeros_like(x)
        y[:, :, 0] = torch.tensor([[0., 2., 4.], [10., 20., 30.]])
        w = torch.tensor([[1., 1., 1.], [0., .3, .1]])
        torch.testing.assert_close(dt_emd(x, y, torch.ones_like(w), auction), y[:, :, 0].mean())
        loss = dt_emd(x, y, w, auction)
        torch.testing.assert_close(loss, (y[:, :, 0] * w).sum() / w.sum())
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(x.grad[1, 1].abs().sum().item(), 0.)
        self.assertGreater(x.grad[1, 0].abs().sum().item(), 0.)
        with self.assertRaisesRegex(ValueError, "assignment"):
            dt_emd(x, y, w, lambda *args: (w, w.long() - 1))

    def test_raw_only_on_both_sides_of_gan(self):
        a = fixture().adapter
        z, y = torch.randn(4, 3, 8, requires_grad=True), torch.randn(4, 8, 3)
        w = torch.ones(4, 8)
        w[0, 0], w[2] = 0., .5
        calls = []
        a.discriminator.register_forward_pre_hook(lambda _, args: calls.append(args[0].detach().clone()))
        adversarial(a, z, y, w).backward()
        self.assertEqual(len(calls), 3)
        torch.testing.assert_close(calls[0], z[[1, 3]])
        torch.testing.assert_close(calls[1], y[[1, 3]].transpose(1, 2))
        torch.testing.assert_close(calls[2], z[[1, 3]])
        self.assertEqual(z.grad[[0, 2]].abs().sum().item(), 0.)
        self.assertGreater(z.grad[[1, 3]].abs().sum().item(), 0.)
        with self.assertRaisesRegex(ValueError, "stereo"):
            adversarial(a, z, y, w * .5)

    def test_update_resume(self):
        batch = dict(input=torch.randn(2, 256, 3), gt=torch.randn(2, 1024, 3),
                     weight=torch.ones(2, 1024), patch_index=torch.arange(2))
        batch["weight"][1, ::2] = .3
        batch["weight"][1, 1::2] = 0
        for dt in (True, False):
            e = fixture(dt)
            before = e.net.scale.item()
            self.assertIsInstance(e.update(batch, 0, 1), float)
            self.assertNotEqual(e.net.scale.item(), before)
            e.epoch_end()
            e.epoch_start(2)
            stream = io.BytesIO()
            torch.save(e.state(), stream)
            stream.seek(0)
            other = fixture(dt)
            other.restore(torch.load(stream, map_location="cpu", weights_only=True))
            self.assertEqual(other.update(batch, 1, 2), e.update(batch, 1, 2))
            torch.testing.assert_close(e.state(), other.state())

    def test_predict_whole_frame_and_dt_pair_transforms(self):
        x = np.random.default_rng(123).normal(size=(2048, 3)).astype("f4")
        gat = fixture()
        np.testing.assert_array_equal(gat.predict(x), x.repeat(4, axis=0))
        self.assertFalse(gat.net.training)
        dt = fixture(True)
        # Paired patches with distinct transforms. FPS stand-in keeps first 8192.
        def normalize(inputs):
            pairs = torch.from_numpy(inputs).reshape(-1, 512, 3)
            center = pairs.mean(1, keepdim=True)
            scale = (pairs - center).abs().amax((1, 2), keepdim=True)
            return ((pairs - center) / scale).reshape(-1, 256, 3), center, scale
        patches = np.tile(x.reshape(8, 256, 3), (3, 1, 1))
        dt.ops = SimpleNamespace(furthest_point_sample=lambda x, n: torch.arange(n)[None])
        dt.pc_util = SimpleNamespace(
            normalize_point_cloud=lambda p: (p, np.zeros((1, 3), "f4"), np.ones((1, 1), "f4")),
            extract_knn_patch=lambda *args: patches,
            find_best_neighbor=lambda p, ids, i: (i + 1) % len(p),
            normalize_inputs=normalize,
        )
        expected = patches[[0, 1, 1, 2, 2, 3, 3, 4]].reshape(-1, 3).repeat(4, axis=0)
        np.testing.assert_allclose(dt.predict(x), expected, atol=1e-6)
        dt.epoch_start(1)
        self.assertTrue(dt.net.training)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
