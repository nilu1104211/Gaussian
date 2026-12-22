"""CPU checks for model scope, isolation, selection, recovery and common scores."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_extra
import extra_worker as worker
from extra_plan import BATCH, DEFAULTS, config, read, selected
from run import execute, parse_args


class TinyDataset:
    sizes = (2, 2)

    def __getitem__(self, i):
        return torch.tensor([float(i)]) + torch.randn(1)


class TinyEngine:
    def __init__(self, *args):
        torch.manual_seed(19)
        self.net = torch.nn.Linear(1, 1)
        self.optimizer = torch.optim.SGD(self.net.parameters(), lr=.01, momentum=.9)

    def epoch_start(self, epoch):
        self.net.train()

    def epoch_end(self):
        pass

    def update(self, data, step, epoch):
        self.optimizer.zero_grad()
        loss = self.net(data).square().mean()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def state(self):
        return dict(model=self.net.state_dict(), optimizer=self.optimizer.state_dict())

    def restore(self, state):
        self.net.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])


class QueueTest(unittest.TestCase):
    def test_models_and_budget(self):
        self.assertEqual(selected(parse_args([])), ("RepKPU", "Grad-PU", "ANCF-Net", "PU-GAT"))
        self.assertEqual(selected(parse_args(["--include-pudt"])), DEFAULTS + ("PU-DT",))
        self.assertEqual(selected(parse_args(["--models", "PU-DT", "PU-DT"])), ("PU-DT",))
        for name in BATCH:
            cfg = config(name)
            self.assertEqual((cfg["epochs"], cfg["val_every"], cfg["seed"]), (100, 5, 42))
            self.assertEqual(cfg["steps_per_epoch"], 430 if name == "PU-GAT" else 161)

    def test_isolation_and_modes(self):
        def run(action, name):
            calls.append((action, name))
            if name == "PU-GAT":
                raise subprocess.CalledProcessError(1, name)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            for flags, expected in (([], ["smoke", "train", "test"]), (["--check-only"], ["smoke"]),
                                    (["--train-only"], ["smoke", "train"]), (["--eval-only"], ["test"])):
                calls = []
                issues = execute(parse_args(flags), run, Path(tmp))
                self.assertEqual(set(issues), {"PU-GAT"})
                self.assertEqual([a for a, n in calls if n == "Grad-PU"], expected)
                self.assertEqual([a for a, n in calls if n == "PU-GAT"], [expected[0]])
            (Path(tmp) / "Grad-PU").mkdir()
            (Path(tmp) / "Grad-PU/last.pth").touch()
            calls = []
            execute(parse_args(["--models", "Grad-PU"]), run, Path(tmp))
            self.assertEqual(calls, [("train", "Grad-PU"), ("test", "Grad-PU")])

    def test_resume_locks_earliest_minimum(self):
        args = SimpleNamespace(action="train", data=None)
        cfg = dict(config("RepKPU"), steps_per_epoch=2, batch_size=2, epochs=4, val_every=1)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                patch.object(worker, "WeldTrain", return_value=TinyDataset()), \
                patch.object(worker, "build", TinyEngine), \
                patch.object(worker, "validate") as score, \
                patch.object(torch.cuda, "get_device_name", return_value="CPU"), \
                patch.object(torch.cuda, "reset_peak_memory_stats"), \
                patch.object(torch.cuda, "max_memory_allocated", return_value=0):
            full, resumed = Path(tmp) / "full", Path(tmp) / "resumed"
            score.side_effect = [.2, .1, .1, .3]
            worker.train(args, cfg, full)
            score.side_effect = [.2, .1, InterruptedError()]
            with self.assertRaises(InterruptedError):
                worker.train(args, cfg, resumed)
            score.side_effect = [.1, .3]
            worker.train(args, cfg, resumed)
            worker.train(args, cfg, resumed)
            self.assertEqual(read(resumed / "selection.json")["epoch"], 2)
            self.assertEqual(worker.load(resumed / "final.pth", cfg)["epoch"], 4)
            for key in ("best", "final", "last"):
                path = key + ".pth"
                torch.testing.assert_close(worker.load(full / path, cfg)["model"],
                                           worker.load(resumed / path, cfg)["model"])
            with self.assertRaises(ValueError):
                worker.train(args, dict(cfg, seed=51), resumed)

    def test_mcfe_missing_anchors_are_not_zero_errors(self):
        rows = []
        for subset, n, value in (("test_selected", 800, 2.), ("test_related", 715, None)):
            rows.append(dict(model="RepKPU", subset=subset, epoch=5, common_anchors=n, MCFE=value,
                             **{key: 1. for key in compare_extra.METRICS}))
        all_frames, _, related = compare_extra.summaries(rows, ["RepKPU"])
        self.assertEqual((all_frames["MCFE"], all_frames["MCFE_valid_frames"]), (2., 1))
        self.assertIsNone(related["MCFE"])


if __name__ == "__main__":
    unittest.main()
