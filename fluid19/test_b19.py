"""CPU checks of unweighted B with temporary, synthetic inputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from fluid19.b19 import BEngine, BPatches, Silhouette, _model_paths, coverage
from fluid19.data19 import _PROTOCOL, _patches


class TestB19(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _model_paths()
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_repaired_subset_and_inverse(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "train.txt").write_text("0007\n", encoding="utf-8")
            xyz = np.random.default_rng(42).normal(size=(8192, 3)).astype("f4")
            xyz[:, 2] += 90
            a = _patches(xyz, "0007", 0)
            path = root / "train.h5"
            with h5py.File(path, "w") as h:
                h.attrs.update(protocol=_PROTOCOL, split="train")
                for key, value in a.items():
                    h[key] = value
            data = BPatches(root, path)
            b = data[1]
            self.assertNotIn("weight", b)
            self.assertEqual(int(b["held"].sum()), 768)
            self.assertTrue(torch.equal(b["gt"][a["input_indices"][1]], b["input"]))
            camera = (b["gt"].double() @ b["rotation"].double().T) * b["radius"] + b["center"]
            np.testing.assert_allclose(camera.numpy(), a["poisson_1024"][1], rtol=0, atol=3e-6)
            with h5py.File(path, "r+") as h:
                h["frame"][0] = b"0099"
            with self.assertRaisesRegex(ValueError, "frame rows"):
                BPatches(root, path)

    def test_heldout_coverage_equal_mass(self):
        x = torch.zeros(1, 256, 3)
        y = torch.zeros(1, 1024, 3)
        y[:, :256] = 100
        y[:, 640:, 0] = 8
        held = torch.arange(1024)[None] >= 256
        pred = torch.tensor([[[1., 0., 0.], [9., 0., 0.]]], requires_grad=True)
        normal = torch.zeros(1, 768, 3)
        normal[..., 2] = 1.
        # Any use of the two auxiliary outputs would poison this exact result.
        unused = torch.full((1, 768), float("nan"))
        with patch("weld5c_tune.loss.tangent_info", return_value=(normal, unused, unused)):
            term = coverage(pred, x, y, held)
            self.assertEqual(term.item(), 2.)
            term.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([[[2., 0., 0.], [2., 0., 0.]]]))

    def test_silhouette_equal_mass_and_offscreen_gradient(self):
        silhouette = Silhouette.__new__(Silhouette)
        mask = np.zeros((1, 8, 8), dtype=bool)
        mask[:, :, :3] = True
        silhouette.bits = np.packbits(mask, axis=2)
        silhouette.sdf = {}
        uv = torch.tensor([[[2., 2.], [3., 2.], [4.5, 2.], [8., 2.]]], requires_grad=True)
        distances = silhouette.sample(uv, [0])
        torch.testing.assert_close(distances, torch.tensor([[-.5, .5, 2., 5.5]]))
        with patch("weld5c_proj.projection.project", return_value=uv):
            term = silhouette(uv, {"whole_row": torch.tensor([0])})
        self.assertEqual(term.item(), (1. + 4.5) / 4.)
        term.backward()
        torch.testing.assert_close(uv.grad[..., 0], torch.tensor([[0., 0., .25, .25]]))

    def test_calibration_restore_and_reject_wrong_schedule(self):
        engine = BEngine.__new__(BEngine)
        engine.net = torch.nn.Module()
        engine.net.refinement_stage = torch.nn.Linear(1, 1, bias=False)
        engine.net.register_buffer("seen", torch.tensor(0))
        engine.net.eval()
        engine.geom = {}
        loader = DataLoader(torch.arange(64), batch_size=2, shuffle=True,
                            generator=torch.Generator().manual_seed(23))
        p = engine.net.refinement_stage.weight

        def synthetic(batch, with_coverage):
            self.assertFalse(with_coverage)
            engine.net.seen += 1
            signal = p.sum() + 4 + torch.rand(())
            return signal, 2*signal, .5*signal, None, torch.tensor(1)

        engine._losses = synthetic
        before = torch.get_rng_state(), loader.generator.get_state()
        engine.prepare(loader, None)
        self.assertFalse(engine.net.training)
        self.assertEqual(engine.net.seen.item(), 0)
        self.assertTrue(torch.equal(before[0], torch.get_rng_state()))
        self.assertTrue(torch.equal(before[1], loader.generator.get_state()))
        saved = engine.extra()
        self.assertAlmostEqual(saved["lambda_curve"], .05)
        self.assertAlmostEqual(saved["lambda_projection"], .1)
        self.assertEqual(saved["attempted"], 32)
        with patch.object(engine, "_calibrate", side_effect=AssertionError):
            engine.prepare(loader, saved)
            with self.assertRaises(ValueError):
                engine.prepare(loader, saved, smoke=True)
            with self.assertRaises(ValueError):
                engine.prepare(loader, dict(saved, lambda_curve=float("nan")))

    def test_loss_coefficients_and_gradient_without_update(self):
        engine = BEngine.__new__(BEngine)
        engine.net = torch.nn.Linear(1, 1, bias=False)
        engine.optimizer = torch.optim.Adam(engine.net.parameters())
        engine.calibration = dict(lambda_curve=.1, lambda_projection=.02)
        engine.totals = np.zeros(3)
        p = engine.net.weight
        before = p.detach().clone()
        s = p.sum() + 2
        engine._losses = lambda batch: (s, 2*s, 3*s, 4*s, torch.tensor(7))
        expected = 1 + .5 * .1 * 2 + .02 * 3 + .25 * 4
        with patch.object(engine.optimizer, "step") as update:
            result = engine.step(None, step=0, epoch=1)
            update.assert_called_once()
        engine.finish_epoch()
        self.assertAlmostEqual(result, expected * s.item(), places=5)
        self.assertAlmostEqual(p.grad.item(), expected, places=5)
        self.assertTrue(torch.equal(p, before))


if __name__ == "__main__":
    unittest.main()
