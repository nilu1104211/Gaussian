"""CPU regression tests for queue, calibration and recovery, without a dataset."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as queue
import experiment as exp
import train_arm as arm


class ToyStages(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.earlier = torch.nn.Linear(3, 3)
        self.refinement_stage = torch.nn.Linear(3, 3)
        self.register_buffer("counter", torch.zeros(()))

    def forward(self, x):
        self.counter.add_(1)
        return [self.refinement_stage(self.earlier(x.transpose(1, 2))) + torch.rand(1)]


class TrainingTests(unittest.TestCase):
    def test_calibration_restores_state_and_scales_once(self):
        net = ToyStages()
        net.earlier.bias.requires_grad_(False)
        start = {k: v.clone() for k, v in net.state_dict().items()}
        flags = [p.requires_grad for p in net.parameters()]
        data = [dict(input=torch.ones(3, 3), gt=torch.ones(3, 3), weight=torch.ones(3))] * 33
        loader = DataLoader(data, batch_size=1, generator=torch.Generator())
        g = loader.generator.get_state()
        rng = torch.get_rng_state()
        with patch.object(arm.objectives, "three_stage", lambda out, y, w: 2 * out[-1].sum()):
            result = arm.calibrate(net, loader, lambda p, b: (p.sum(), {"proj_active": 1}), 32, .05, 42)
            self.assertAlmostEqual(result["lambda_projection"], .10)
            self.assertEqual(result["valid"], 32)
            with self.assertRaisesRegex(ValueError, "0/32"):
                arm.calibrate(net, loader, lambda p, b: (p.sum(), {"proj_active": 0}), 32, .05, 42)
        self.assertTrue(torch.equal(g, loader.generator.get_state()))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(v, start[k]) for k, v in net.state_dict().items()))
        self.assertEqual([p.requires_grad for p in net.parameters()], flags)
        self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_resume_preserves_only_matching_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            cfg = exp.config(exp.PROJ)
            self.assertIsNone(arm.resume(dest, cfg))
            calib = dict(valid=32, lambda_projection=.002)
            state = dict(config=cfg, step=80, epoch=1,
                         history=[dict(epoch=1, step=80, lambda_projection=.002)],
                         extra=dict(projection_calibration=calib))
            arm.worker.save(state, dest / "last.pth")
            self.assertEqual(arm.resume(dest, cfg), state)
            self.assertEqual(exp.read(dest / "projection_calibration.json"), calib)
            with (dest / "epochs.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(list(csv.DictReader(f))[0]["step"], "80")
            with self.assertRaises(ValueError):
                arm.resume(dest, exp.config(exp.HALF))
            state["history"][0]["lambda_projection"] = .1
            arm.worker.save(state, dest / "last.pth")
            with self.assertRaisesRegex(ValueError, "calibration"):
                arm.resume(dest, cfg)

    def test_exact_arms_and_queue(self):
        self.assertEqual(exp.ARMS, ("B_half", "B_half_cover_proj"))
        for name in exp.ARMS:
            cfg = exp.config(name)
            self.assertEqual((cfg["l3_multiplier"], cfg["epochs"], cfg["seed"]), (.5, 100, 42))
            self.assertEqual((cfg["batch_size"], cfg["val_every"], cfg["decay_iter"]), (64, 5, 3416))
            self.assertEqual(cfg["coverage"], .25 if name == exp.PROJ else 0.)
            self.assertEqual(cfg["projection"], name == exp.PROJ)
            self.assertEqual(cfg["val_merge"], "anchored")
            self.assertFalse(cfg["half"])
        with tempfile.TemporaryDirectory() as tmp, patch.object(queue, "OUT", Path(tmp)):
            events = []
            def launch(mode, name):
                events.append((mode, name))
            choices = {a: dict(cd={"epoch": 5}, joint={"epoch": 10}, final={"epoch": 100}, passes=True)
                       for a in exp.ARMS}
            with patch("selection.select", return_value=choices) as select:
                queue.execute(queue.parse_args([]), launch)
                select.assert_called_once()
                self.assertEqual(events, [(m, a) for m in ("smoke", "train") for a in exp.ARMS])
                events.clear()
                queue.execute(queue.parse_args(["--select-only"]), launch)
                self.assertFalse(events)
                self.assertEqual(select.call_count, 2)
                queue.execute(queue.parse_args(["--train-only"]), launch)
                self.assertEqual(select.call_count, 2)


if __name__ == "__main__":
    unittest.main()
