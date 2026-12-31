"""CPU tests, runnable without datasets, GPU or training."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fluid24_server import common
from fluid24_server.evaluate import inputs as historical_inputs
from . import author, worker, cleanup_ligapu
from .protocol import (DOMAINS, LEVELS, MIX, MODELS, average, inputs, schedule, settings,
                       train_pair)
from .run import cli


class ProtocolTest(unittest.TestCase):
    def test_complete_epoch(self):
        self.assertEqual(len(MODELS), 9)
        self.assertEqual(list(LEVELS.values()), [0., .01, .02])
        for domain, (n, _, _) in DOMAINS.items():
            for name in MODELS:
                cfg = settings(domain, name)
                blocks = list(schedule(n, cfg, 123))
                self.assertEqual(len(blocks), cfg["steps"])
                self.assertTrue(all(2 <= len(ids) <= cfg["batch"] for ids, _ in blocks))
                ids, levels = (np.concatenate(x) for x in zip(*blocks))
                np.testing.assert_array_equal(np.sort(ids[:n]), np.arange(n))
                counts = np.unique(levels, return_counts=True)[1]
                np.testing.assert_array_equal(counts, np.array(MIX) * (cfg["draws"] // 10))
                self.assertEqual(len(ids), cfg["draws"])

    def test_noisy_observations(self):
        x = torch.randn((2, 2048, 3), generator=torch.Generator().manual_seed(1))
        x = common.normalize(x)[0]
        gt = torch.cat((x, x, x, x), dim=1)
        data = SimpleNamespace(x=x.clone(), y=gt.clone(), idx=torch.arange(2048).repeat(2, 1))
        ids, sigma = np.arange(2), [0., .02]
        rng = torch.Generator().manual_seed(7)
        a, target = train_pair(data, "PSCU", ids, sigma, rng)
        b, _ = train_pair(data, "PSCU", ids, sigma, rng)
        self.assertTrue(torch.equal(a[0], x[0]) and torch.equal(target, gt))
        self.assertAlmostEqual(float((a[1]-x[1]).std()), .02, delta=.001)
        self.assertFalse(torch.equal(a[1], b[1]))
        obs, target = train_pair(data, "SPU-IMR", ids, sigma, rng)
        self.assertIsNone(target)
        self.assertEqual(obs.shape, x.shape)
        obs, target = train_pair(data, "PU-CRN", ids, sigma, rng)
        self.assertEqual(tuple(obs.shape), (2, 256, 3))
        self.assertEqual(tuple(target.shape), (2, 1024, 3))
        torch.testing.assert_close(obs[0], target[0, :256])
        self.assertFalse(torch.equal(obs[1], target[1, :256]))
        self.assertTrue(torch.equal(x, data.x) and torch.equal(gt, data.y))

    def test_ligapu_added_to_both_queues(self):
        self.assertEqual(cli([]).models[-1], "LiGAPU")
        self.assertEqual(cli(["--models", "LiGAPU"]).models, ["LiGAPU"])
        for domain, draws, steps in (("fluid", 74970, 3749), ("weld", 5200, 260)):
            cfg = settings(domain, "LiGAPU")
            self.assertFalse(cfg["full_frame"])
            self.assertEqual((cfg["batch"], cfg["epochs"], cfg["inference_step"]), (20, 100, 500))
            self.assertEqual((cfg["draws"], cfg["steps"]), (draws, steps))

    def test_ligapu_partial_resume(self):
        # Compare the final update after a mid-epoch restart, then simulate a
        # second interruption immediately before validation.
        cfg = dict(settings("fluid", "LiGAPU"), epochs=1, interval=1, draws=10010, steps=501)
        batches, saved = [], []

        def pair(data, model, ids, sigma, generator):
            return torch.rand(3, generator=generator), (ids.tolist(), sigma.tolist())

        def update(x, labels, step, epoch):
            batches.append((step, labels, x.tolist(), np.random.rand(), torch.rand(1).item()))
            return float(x.sum())

        engine = SimpleNamespace(net=torch.nn.Linear(1, 1), start_epoch=lambda e: None,
                                 finish=lambda e: None, update=update,
                                 optimizer=SimpleNamespace(param_groups=[dict(lr=.001)]))
        with patch.object(worker, "train_pair", pair), contextlib.redirect_stdout(io.StringIO()):
            full = worker.epoch_run(engine, range(97), cfg, 1, commit=saved.append)
            self.assertEqual([s["steps"] for s in saved], [500, 501])
            last = batches[-1]
            batches.clear()
            restarted = worker.epoch_run(engine, range(97), cfg, 1, progress=saved[0])
            self.assertEqual(batches, [last])
            batches.clear()
            resumed = worker.epoch_run(engine, range(97), cfg, 1, progress=saved[1])
            self.assertEqual(batches, [])
            for key in ("loss", "clean", "n010", "n020", "steps"):
                self.assertEqual(restarted[key], full[key])
                self.assertEqual(resumed[key], full[key])

    def test_cleanup_scoped_to_unfinished_old_fluid_only(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve()
            old = root / "fluid/LiGAPU"
            old.mkdir(parents=True)
            cfg = dict(model="LiGAPU", dataset="fluid", protocol="fluid25-ligapu-clean4x-v1", epochs=100)
            common.write(old/"config.json", cfg)
            common.save(old/"last.pth", dict(config=cfg, history=[dict(epoch=1)]))
            other = root/"weld/LiGAPU/best.pth"
            common.save(other, {})
            self.assertEqual(set(cleanup_ligapu.candidates(root)), {old/"last.pth", old/"config.json"})
            common.save(old/"last.pth", dict(config=cfg, history=[dict(epoch=i+1) for i in range(100)]))
            with self.assertRaises(RuntimeError):
                cleanup_ligapu.candidates(root)
            common.save(old/"last.pth", dict(config=cfg, history=[]))
            common.write(old/"selection.json", {})
            with self.assertRaises(RuntimeError):
                cleanup_ligapu.candidates(root)
            self.assertTrue(other.is_file())

    def test_test_noise_and_weighting(self):
        x = np.random.default_rng(1).normal(size=(2048, 3)).astype("f4")
        for d, key in (("weld", "0013"), ("fluid", "F0003RL5S3R1_0001")):
            old = historical_inputs(dict(x=x, id=key), d)
            new = inputs(d, key, x, "test")
            np.testing.assert_array_equal(np.stack(list(new.values())), old[[0, 2, 3]])
            self.assertFalse(np.array_equal(new["n010"], inputs(d, key, x, "val")["n010"]))
        trials = (["a", "b", "b"], [1., 4., 4.])
        self.assertEqual(average("weld", *trials), 3.)
        self.assertEqual(average("fluid", *trials), 2.5)

    def test_local_cache_cannot_train(self):
        with self.assertRaises(ValueError):
            settings("weld", "PU-CRN", local=True)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli(["--local-cache", "--train-only"])
        self.assertEqual(cli(["--display-only"]).only, "weld")

    def test_author_is_pinned_and_shadowing_is_fatal(self):
        self.assertEqual(len(author.fingerprint()), 32)
        with patch.dict(sys.modules, {"losses": SimpleNamespace()}), self.assertRaises(ImportError):
            author.load(None)

    def test_atomic_resume_and_earlier_tie(self):
        class Toy:
            def __init__(self):
                self.net = torch.nn.Linear(1, 1)
                self.restored = False

            def state(self):
                return self.net.state_dict()

            def restore(self, state):
                self.net.load_state_dict(state)
                self.restored = True

        def advance(engine, train, cfg, epoch):
            if epoch == 2 and not engine.restored:
                raise InterruptedError()
            engine.net.weight.data.fill_(epoch)
            return dict(epoch=epoch)

        with TemporaryDirectory() as tmp, patch.object(worker, "epoch_run", advance), patch.object(
                worker, "validate", return_value=dict(val_cd=1.)), contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            cfg = dict(epochs=2, interval=1)
            with self.assertRaises(InterruptedError):
                worker.fit(Toy(), None, None, cfg, folder)
            engine = Toy()
            worker.fit(engine, None, None, cfg, folder)
            self.assertTrue(engine.restored)
            self.assertEqual(engine.net.weight.item(), 2)
            best = torch.load(folder/"best.pth", weights_only=False)
            self.assertEqual(best["epoch"], 1)
            self.assertEqual(best["net"]["weight"].item(), 1)
            with self.assertRaises(ValueError):
                worker.fit(Toy(), None, None, dict(cfg, epochs=3), folder)


if __name__ == "__main__":
    unittest.main()
