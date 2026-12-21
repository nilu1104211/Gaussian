"""Local CPU checks for training masks, directions, selection, checkpoint resume and scoring."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import settings
from settings import EPOCHS, PRIMARY, ROOT, config, read
import assess
import fit
import picks
from loss import coverage, held_out, tangent_info
from post import adjust
from weldset import WeldTrain

DATA = ROOT / "data/weld5c_v1"


class TuneTests(unittest.TestCase):
    def test_direction_and_exclusion(self):
        # The last two targets are an observation and a zero-confidence estimate.
        import sys

        sys.path.insert(0, str(ROOT / "our/PUCRN-Fluid"))
        y = torch.tensor([[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]]])
        pred = (y + torch.tensor([1.0, 0.0, 1.0])).requires_grad_()
        w = torch.tensor([[1.0, 0.1, 1.0, 0.0]])
        held = torch.tensor([[True, True, False, True]])
        n = torch.zeros_like(y)
        n[..., 2] = 1.0
        c = torch.ones_like(w)
        a = coverage(pred, y, w, held, n, c, c)
        torch.testing.assert_close(a, torch.tensor(3.0))
        a.backward()
        self.assertTrue((pred.grad[0, 2:] == 0).all())
        torch.testing.assert_close(pred.grad[0, 0], 10 * pred.grad[0, 1])
        torch.testing.assert_close(pred.grad[0, 0, 0], 2 * pred.grad[0, 0, 2])
        self.assertEqual(coverage(pred, y, w * 0, held, n, c, c).item(), 0.0)

    def test_plane(self):
        x = torch.randn(2, 32, 3)
        x[..., 2] = 0
        n, c, d = tangent_info(x, x[:, :12])
        self.assertTrue((n[..., 2].abs() > 0.999).all())
        self.assertTrue((c >= 0).all() and (c <= 1).all())
        self.assertLess(d.max().item(), 0.002)

    def test_selection(self):
        s = {f"e{e:03d}": dict.fromkeys(assess.METRICS, 1.0) for e in EPOCHS}
        s["B60"] = dict.fromkeys(assess.METRICS, 1.0)
        self.assertFalse(assess.choose(s)["passes"])
        s["e005"].update(MCFE=0.1, unseen_x1000=1.001)
        s["e010"].update(MCFE=0.2, CD_x1000=1.02)
        s["e015"].update(MCFE=0.9, CD_x1000=1.01)
        pick = assess.choose(s)
        self.assertEqual(pick["epoch"], 15)
        self.assertTrue(pick["passes"])
        for e in EPOCHS:
            s[f"e{e:03d}"]["HD_x1000"] = 1.03
        pick = assess.choose(s)
        self.assertFalse(pick["passes"])
        self.assertEqual(pick["eligible_epochs"], 0)

    def test_cd_independent_of_joint_limits(self):
        s = {f"e{e:03d}": dict.fromkeys(assess.METRICS, 1.0) for e in EPOCHS}
        s["B60"] = dict.fromkeys(assess.METRICS, 1.0)
        s["e010"].update(CD_x1000=0.7, unseen_x1000=1.2)
        s["e015"].update(CD_x1000=0.7, MCFE=0.8)
        self.assertEqual(assess.choose_cd(s), 10)
        self.assertEqual(assess.choose(s)["epoch"], 15)
        for e in EPOCHS:
            s[f"e{e:03d}"]["HD_x1000"] = 2.0
        self.assertFalse(assess.choose(s)["passes"])
        self.assertEqual(assess.choose_cd(s), 10)

    def test_both_weights_and_same_epoch_reuse(self):
        s = {f"e{e:03d}": dict.fromkeys(assess.METRICS, 1.0) for e in EPOCHS}
        s["B60"] = dict.fromkeys(assess.METRICS, 1.0)
        s["e015"].update(CD_x1000=0.7)
        s["e025"].update(MCFE=0.8)
        with tempfile.TemporaryDirectory() as tmp, patch.object(assess, "OUT", Path(tmp)), patch.object(
            picks, "OUT", Path(tmp)
        ), patch.object(assess, "refs", return_value={}), patch.object(
            assess, "score_set", return_value=(s, [])
        ), patch(
            "builtins.print"
        ):
            dest = Path(tmp) / PRIMARY
            (dest / "epochs").mkdir(parents=True)
            cfg = config(PRIMARY)
            for e in EPOCHS:
                torch.save(dict(epoch=e, config=cfg, model={}), dest / "epochs" / f"e{e:03d}.pth")
            assess.select(DATA, PRIMARY, 1)
            picked = list(picks.checkpoints(dest, PRIMARY))
            self.assertEqual([e for _, _, e in picked], [15, 25, 100])
            for _, ck, e in picked:
                self.assertEqual(ck.read_bytes(), (dest / "epochs" / f"e{e:03d}.pth").read_bytes())
            self.assertEqual((dest / "best_joint.pth").read_bytes(), (dest / "best.pth").read_bytes())
            s["e100"].update(MCFE=0.5, CD_x1000=0.6)
            assess.select(DATA, PRIMARY, 1)
            self.assertTrue(read(dest / "selection.json")["same_epoch"])

            def export(engine, data, split, target, path):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"predictions")
                target.with_suffix(".json").write_text(split)

            with patch.object(fit, "Trial"), patch.object(fit, "predict", side_effect=export) as predict:
                picks.evaluate(DATA, PRIMARY)
                self.assertEqual(predict.call_count, 2)
            for split in settings.plan.SPLITS:
                for suffix, _, _ in picks.CHOICES:
                    pred = Path(tmp) / "predictions" / split / (PRIMARY + suffix + ".npy")
                    self.assertEqual(pred.read_bytes(), b"predictions")
                    self.assertEqual(pred.with_suffix(".json").read_text(), split)
            (dest / "best_cd.pth").write_bytes(b"mismatch")
            with self.assertRaises(ValueError):
                list(picks.checkpoints(dest, PRIMARY))

    @unittest.skipUnless((DATA / "train/local_4x.h5").exists(), "needs local training data")
    def test_training_masks(self):
        d = WeldTrain(DATA, "B")
        held = held_out(d, DATA)
        self.assertEqual(held.shape, (10362, 1024))
        self.assertTrue((held.sum(1) == 768).all())

    @unittest.skipUnless((DATA / "val/eval_4x.h5").exists(), "needs local validation data")
    def test_scoring_fixture(self):
        # Run the real CPU pool with a single validation frame and temporary metadata.
        import h5py

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with h5py.File(DATA / "val/eval_4x.h5") as h:
                idx = np.ones(8192, dtype=bool)
                idx[h["input_indices"][0]] = False
                y = np.vstack([h["input"][0], h["reference"][0][idx]])
            self.assertTrue(np.array_equal(y[:2048], adjust(y)[:2048]))
            np.save(folder / "probe.npy", y[None])
            inputs = {"probe": (folder / "probe.npy", None)}
            with assess.ProcessPoolExecutor(
                1, initializer=assess.init, initargs=(DATA, "val", inputs)
            ) as pool:
                rows, mask = pool.submit(assess.one, 0).result()
            self.assertGreaterEqual(mask.sum(), 717)
            self.assertEqual(rows[0]["unseen_x1000"], 0.0)

    def test_resume(self):
        class Loader(list):
            generator = torch.Generator()

        class SimpleTrial:
            def __init__(self, *_):
                self.net = torch.nn.Linear(1, 1)
                self.optimizer = torch.optim.SGD(self.net.parameters(), lr=0.01)
                self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, 0.7)

            def prepare(self, loader, state):
                self.weight = state["extra"]["lambda_curve"] if state else 0.0003

        seen = []

        def validation(engine, data, split, path, ckpt):
            self.assertEqual(split, "val")
            seen.append(path.stem)
            if len(seen) == 2:
                raise InterruptedError()
            return 0.13

        with tempfile.TemporaryDirectory() as d, patch.object(fit, "OUT", Path(d)), patch.object(
            fit, "WeldTrain"
        ), patch.object(fit, "held_out"), patch.object(fit, "Balanced"), patch.object(
            fit, "DataLoader", return_value=Loader([None] * 80)
        ), patch.object(
            fit, "Trial", SimpleTrial
        ), patch.object(
            fit, "update", return_value=(1.0, 0.5, 0.3, 0.2, 100)
        ), patch.object(
            fit, "predict", side_effect=validation
        ), patch.object(
            torch.cuda, "get_device_name", return_value="cpu"
        ), patch.object(
            torch.cuda, "max_memory_allocated", return_value=0
        ), patch.object(
            torch.cuda, "reset_peak_memory_stats"
        ), patch(
            "builtins.print"
        ):
            with self.assertRaises(InterruptedError):
                fit.train(DATA, PRIMARY, False, False)
            dest = Path(d) / PRIMARY
            cfg = config(PRIMARY)
            self.assertEqual(fit.worker.load(dest / "last.pth", cfg)["epoch"], 9)
            fit.train(DATA, PRIMARY, False, False)
            fit.train(DATA, PRIMARY, False, False)
            self.assertEqual(seen, ["e005", "e010"] + [f"e{e:03d}" for e in EPOCHS[1:]])
            state = fit.worker.load(dest / "last.pth", cfg)
            self.assertEqual(state["step"], 8000)
            self.assertEqual(state["history"][-1]["lambda_curve"], 0.00015)
            self.assertEqual(len(list((dest / "epochs").glob("*.pth"))), 20)
            self.assertEqual(read(dest / "config.json"), cfg)
            self.assertEqual(
                torch.load(dest / "epochs/e100.pth", map_location="cpu", weights_only=True)["epoch"], 100
            )


if __name__ == "__main__":
    unittest.main()
