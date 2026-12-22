"""CPU checks. Run python weld5c_proj/test_projection.py [--data /path/to/weld5c_v1]."""
import argparse
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "weld5c"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from weldset import Balanced, WeldTrain
from projection import ProjectionLoss, ProjectionTrain, project

DATA = ROOT / "data/weld5c_v1"


def make_batch(surface):
    count = len(surface)
    # Z = focal length. The Jacobian of (u,v) with respect to (X,Y) is the identity.
    pred = torch.zeros(count, 1024, 3, dtype=torch.float64)
    pred[..., 2] = 10357.0
    batch = dict(
        is_surface=torch.tensor(surface),
        whole_row=torch.arange(count),
        radius=torch.ones(count),
        rotation=torch.eye(3).repeat(count, 1, 1),
        center=torch.tensor([[1172.8, -108.3695, 0.0]], dtype=torch.float64).repeat(count, 1),
    )
    return pred, batch


class ProjectionChecks(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((512, 512), dtype=np.float32)
        sdf = x + 2 * y - 300.5
        confidence = np.ones_like(sdf)
        confidence[100, 103] = 0.25
        confidence[100, 104] = 0
        # Broadcast views avoid allocating the 1.27 GiB actual sidecar for synthetic tests.
        loader = Mock(return_value=tuple(np.broadcast_to(a, (650, 512, 512)) for a in (sdf, confidence)))
        with patch.dict(sys.modules, contours=Mock(load_contours=loader)):
            self.loss = ProjectionLoss(DATA)
        loader.assert_called_once_with(DATA)

    def test_fixed_denominator_confidence_and_camera_gradient(self):
        pred, batch = make_batch([False, True, True])
        pred[0, :, :2] = 200  # Raw stream must never contribute.
        pred[1, 0, :2] = torch.tensor([102.75, 100.125])  # D = 2.5, c = .25
        pred[1, 1, :2] = torch.tensor([104.25, 100.125])  # Excluded by nearest confidence
        pred[1, 2, :2] = torch.tensor([101.5, 100.0])  # D = 1, c = 1
        pred[1, 3, :2] = torch.tensor([100.75, 100.0])  # D = .25, within tolerance
        value, stats = self.loss(pred.requires_grad_(), batch)
        self.assertAlmostEqual(value.item(), (1.5 * 0.25 + 0.125) / 2048, places=10)
        self.assertEqual(stats, dict(proj_blocks=2, proj_active=2, proj_active_blocks=1, proj_out_of_view=0))
        value.backward()
        expected = torch.zeros_like(pred)
        expected[1, 0, :2] = torch.tensor([0.25, 0.5]) / 2048
        expected[1, 2, :2] = torch.tensor([0.5, 1.0]) / 2048
        torch.testing.assert_close(pred.grad, expected, atol=1e-12, rtol=1e-10)

    def test_empty_and_inactive_surface(self):
        for streams in ([False, False], [True, False]):
            pred, batch = make_batch(streams)
            value, stats = self.loss(pred.requires_grad_(), batch)
            self.assertEqual(value.item(), 0)
            self.assertEqual(stats["proj_active"], 0)
            value.backward()
            self.assertFalse(pred.grad.any())

    def test_outside_image_has_inward_update_and_is_counted(self):
        pred, batch = make_batch([True])
        pred[0, 0, :2] = torch.tensor([516.0, 150.0])
        pred[0, 1, :2] = torch.tensor([-7.0, 300.0])
        value, stats = self.loss(pred.requires_grad_(), batch)
        self.assertEqual(stats["proj_out_of_view"], 2)
        self.assertEqual(stats["proj_active"], 2)
        value.backward()
        self.assertGreater(pred.grad[0, 0, 0], 0)
        self.assertLess(pred.grad[0, 1, 0], 0)

    def test_corrupt_camera_or_frame_label_fails(self):
        pred, batch = make_batch([True])
        for depth in (0, -1, float("nan")):
            pred[0, 0, 2] = depth
            with self.assertRaises(FloatingPointError):
                self.loss(pred, batch)
        batch["whole_row"][0] = -1
        with self.assertRaises(ValueError):
            self.loss(pred, batch)


class WeldDataChecks(unittest.TestCase):
    def test_original_batches_seed_and_round_trip(self):
        if not (DATA / "train/local_4x.h5").is_file():
            self.skipTest("Scheme C data unavailable, pass --data to check the actual train streams")
        original = WeldTrain(DATA, "B", limit=128)
        projected = ProjectionTrain(DATA, limit=128)

        def batches(dataset):
            loader = DataLoader(
                dataset, batch_size=64, sampler=Balanced(dataset, seed=42),
                generator=torch.Generator().manual_seed(43), drop_last=True, num_workers=0,
            )
            torch.random.default_generator.manual_seed(42)
            return list(loader), torch.random.get_rng_state()

        old, old_rng = batches(original)
        new, new_rng = batches(projected)
        self.assertTrue(torch.equal(old_rng, new_rng))
        self.assertEqual(len(new), 2)
        with h5py.File(DATA / "train/local_4x.h5") as f, h5py.File(DATA / "train/whole_4x.h5") as h:
            fr = f["whole_row"][:64]
            pixels = h["pixels"][: fr.max() + 1][fr[:, None], f["patch_indices"][:64]]
        worst = 0
        for ref, batch in zip(old, new):
            for key, expected in ref.items():
                self.assertTrue(torch.equal(expected, batch[key]), key)
            ids = torch.nonzero(batch["is_surface"], as_tuple=True)[0]
            self.assertEqual(len(ids), 32)
            patches = batch["patch_index"][ids].numpy() - original.sizes[0]
            np.testing.assert_array_equal(batch["whole_row"][ids].numpy(), fr[patches])
            uv = project(batch["gt"], batch, ids).numpy()
            worst = max(worst, float(np.abs(uv - pixels[patches]).max()))
        self.assertLess(worst, 0.001)
        print(f"Original training fields/RNG identical. Max augmented pixel error {worst:.8f} px")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data", type=Path)
    args, remaining = parser.parse_known_args()
    if args.data is not None:
        DATA = args.data
        if not (DATA / "train/local_4x.h5").is_file():
            parser.error(f"Missing Scheme C training data in {DATA}")
    unittest.main(argv=[sys.argv[0], *remaining])
