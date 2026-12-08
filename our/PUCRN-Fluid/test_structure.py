"""Regression checks for local chart correction, fixed observations, and CD training."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from project import HERE
from frame import anchored_fps, boundary_support
from network.PUCRN import CRNet
from network.surface_consensus import SurfaceConsensus
from network.model_loss import ChamferLoss
from retrain_common import sha256, write_json
from train_fluid import train, three_stage_cd


class GeometryTests(unittest.TestCase):
    def test_parallel_sheets(self):
        # Small and medium rings contain both layers; only the second is displaced.
        xy = torch.cartesian_prod(torch.arange(4.), torch.arange(4.))
        lower = torch.cat((xy, torch.zeros(16, 1)), dim=-1)
        center = torch.cat((lower, lower + torch.tensor([0., 0., .8])))[None]
        zeros = torch.zeros_like(center)
        def axis(i):
            value = zeros.clone()
            value[..., i] = 1
            return value
        charts = dict(mu=center, abc=zeros, n_pred=axis(2), t1=axis(0), t2=axis(1),
                      local_scale=torch.ones_like(center[..., :1]), frame_valid=torch.ones_like(center[..., :1]))
        children = center.repeat_interleave(2, dim=1).transpose(1, 2)
        with torch.no_grad():
            plain = SurfaceConsensus(False)(children, charts)
            gated = SurfaceConsensus(True)(children, charts)
        self.assertGreater((plain - children).abs().max().item(), .01)
        self.assertLess((gated - children).abs().max().item(), .001)
        charts["frame_valid"].zero_()
        torch.testing.assert_close(SurfaceConsensus(True)(children, charts), children)

    def test_anchored_selection(self):
        rng = np.random.default_rng(4)
        obs = rng.normal(size=(7, 3)).astype("f")
        cloud = np.concatenate((obs, rng.normal(size=(45, 3)).astype("f")))
        result = anchored_fps(obs, cloud, 21)
        brute = list(obs.astype("d"))
        for _ in range(14):
            distance = ((cloud[:, None] - np.stack(brute)) ** 2).sum(-1).min(1)
            brute.append(cloud[distance.argmax()].astype("d"))
        np.testing.assert_array_equal(result, brute)
        with self.assertRaises(ValueError):
            anchored_fps(obs, obs.copy(), len(obs) + 1)

    def test_supported_edge_and_weighted_selection(self):
        xy = np.array([(x, y) for x in range(5) for y in range(5)], dtype="f")
        obs = np.column_stack((xy, np.zeros(len(xy), dtype="f")))
        extension = np.array([[4.5, 2, 0], [4.6, 2, 0]], dtype="f")
        orphan = np.array([[4.5, 2, 4]], dtype="f")
        patches = np.stack((np.concatenate((obs, extension[:1], orphan)),
                            np.concatenate((obs, extension[1:], obs[:1]))))
        cloud = patches.reshape(-1, 3)
        weights = boundary_support(obs, patches)
        self.assertGreater(weights[len(obs)], weights[len(obs) + 1])
        merged = anchored_fps(obs, cloud, len(obs) + 3, weights)
        reference = list(obs.astype("d"))
        for _ in range(3):
            d2 = ((cloud[:, None] - np.stack(reference)) ** 2).sum(-1).min(1)
            reference.append(cloud[(np.sqrt(d2) * weights).argmax()].astype("d"))
        np.testing.assert_array_equal(merged, reference)

    def test_all_branches_forward_backward(self):
        torch.manual_seed(12)
        x, gt = torch.randn(2, 3, 32), torch.randn(2, 128, 3)
        for variant in ("crn", "gaussian", "mean", "consensus"):
            net = CRNet(variant)
            stages = net(x)
            self.assertEqual([p.shape for p in stages], [(2, 64, 3), (2, 128, 3), (2, 128, 3)])
            loss = three_stage_cd(stages, gt, torch.ones(2), ChamferLoss())
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
            if variant == "consensus":
                self.assertGreater(net.consensus.blend[-1].weight.grad.abs().sum().item(), 0)
            with torch.no_grad():
                self.assertEqual(net.eval()(x).shape, gt.shape)

    def test_training_entry_and_resume(self):
        # Exercise the historical augmentation loader as well as the checkpoint path.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(3)
            manifest = {"config": {"diagnostic": True}}
            for split in ("train", "val"):
                with h5py.File(root / f"{split}.h5", "w") as h5:
                    gt = rng.normal(size=(4, 1024, 3)).astype(np.float32)
                    h5["poisson_1024"] = gt
                    h5["poisson_256"] = gt[:, :256]
                manifest[split] = dict(sha256=sha256(root / f"{split}.h5"), patch_count=4,
                                       patches_per_frame=2, frames=[dict(sequence_id=s) for s in ("a", "b")])
            write_json(root / "manifest.json", manifest)
            dest = root / "training"
            dest.mkdir()
            args = SimpleNamespace(patches=root, output=dest, variant="consensus", batch_size=2,
                                   epochs=1, device="cpu", backend="reference", seed=42,
                                   smoke=True, val_every=1, resume=False)
            train(args)
            best = torch.load(dest / "best.pth", map_location="cpu", weights_only=False)
            self.assertTrue(np.isfinite(best["best_cd"]))
            args.resume = True
            train(args)
            last = torch.load(dest / "last.pth", map_location="cpu", weights_only=False)
            self.assertEqual((last["step"], last["best_epoch"], len(last["history"])), (2, 1, 1))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
