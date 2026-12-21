"""CPU checks of the paired design, epoch resume and full reporting path."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from plan import ARCHIVE, GROUPS, PANELS, PINNED, ROOT, SPLITS, checkpoint, config, output, read
import report
import run
import trial
import worker


class DesignTests(unittest.TestCase):
    def test_factorial(self):
        self.assertEqual(
            set(GROUPS.values()), {(n, l3) for n in ("PU-CRN", "B") for l3 in (False, True)}
        )
        for fresh in (False, True):
            out = output(fresh)
            for name, (net, l3) in GROUPS.items():
                cfg = config(name, fresh)
                self.assertEqual((cfg["model"], cfg["l3"]), (net, l3))
                self.assertEqual(cfg["val_merge"], "anchored" if fresh or net == "B" else "fps")
                self.assertEqual(cfg["test_merge"], "anchored")
                self.assertEqual((cfg["batch_size"], cfg["epochs"], cfg["decay_iter"]), (64, 100, 3416))
                reuse = not fresh and name in PINNED
                self.assertEqual(
                    checkpoint(out, name, "best", fresh).parent.parent,
                    ARCHIVE if reuse else out / "training",
                )

    def test_interruption(self):
        class Stub:
            l3 = False
            weight = 0.0

            def __init__(self, *args):
                self.net = torch.nn.Linear(1, 1)
                self.optimizer = torch.optim.SGD(self.net.parameters(), lr=0.1)
                self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.7)

            def prepare(self, loader, state):
                if state:
                    self.net.load_state_dict(state["model"])
                    self.optimizer.load_state_dict(state["optimizer"])
                    self.scheduler.load_state_dict(state["extra"]["scheduler"])

            def update(self, batch, step):
                self.epoch = step // 80 + 1
                return 1.0

        seen = []

        def validation(engine, data, split, limit):
            self.assertEqual(split, "val")
            seen.append(engine.epoch)
            if seen == [5, 10]:
                raise InterruptedError
            return [(None, abs(engine.epoch - 10))] * 81

        cfg = config("B_noL3", False)
        args = SimpleNamespace(model="B_noL3", action="train", data=None)
        with TemporaryDirectory() as tmp, patch.object(trial, "Trial", Stub), patch.object(
            trial, "WeldTrain", return_value=SimpleNamespace(sizes=(5162, 5200))
        ), patch.object(trial, "DataLoader", return_value=[None] * 80) as loader, patch.object(
            worker, "frames", validation
        ), patch.object(
            torch.cuda, "reset_peak_memory_stats"
        ), patch.object(
            torch.cuda, "get_device_name", return_value="cpu"
        ), patch.object(
            torch.cuda, "max_memory_allocated", return_value=0
        ), patch(
            "builtins.print"
        ):

            class Batches(list):
                generator = torch.Generator()

            loader.return_value = Batches([None] * 80)
            dest = Path(tmp)
            with self.assertRaises(InterruptedError):
                trial.train(args, cfg, dest)
            self.assertEqual(read(dest / "status.json")["epoch"], 9)
            trial.train(args, cfg, dest)
            trial.train(args, cfg, dest)
            self.assertEqual(seen, [5, 10] + list(range(10, 101, 5)))
            self.assertEqual(worker.load(dest / "best.pth", cfg)["epoch"], 10)
            self.assertEqual(worker.load(dest / "final.pth", cfg)["epoch"], 100)
            with self.assertRaises(ValueError):
                trial.train(args, dict(cfg, l3=True), dest)

    def test_paired_effects(self):
        rows = []
        for i in range(82):
            for name, score in zip(GROUPS, (4.0, 3.0, 2.0, 1.0)):
                rows.append(
                    dict(
                        frame=str(i),
                        model=name,
                        subset="test_selected" if i < 18 else "test_related",
                        **dict.fromkeys(report.METRICS, score)
                    )
                )
        summary, effects = report.summarize(rows[::-1], dict.fromkeys(GROUPS, 100))
        self.assertEqual(len(summary), 12)
        effects = {r["contrast"]: r for r in effects if r["subset"] == "all" and r["metric"] == "MCFE"}
        self.assertEqual(effects["L3_on_B"]["gain_percent"], 50)
        self.assertEqual(effects["L3_on_PU-CRN"]["gain_percent"], 25)
        self.assertEqual(effects["structure_without_L3"]["wins"], 82)
        with self.assertRaises(ValueError):
            report.summarize(rows[:-1], {})

    def test_pack_results(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "experiment.json").write_text("{}")
            (out / "best.pth").write_bytes(b"excluded")
            for panel in PANELS:
                for sub in SPLITS.values():
                    dest = out / panel / sub
                    for name in GROUPS:
                        (dest / name).mkdir(parents=True)
                        (dest / name / "test.json").write_text("{}")
                    for file in ("effects.csv", "per_frame.csv", "summary.csv", "test_masks.npz"):
                        (dest / file).touch()
            run.pack_results(out, [])
            with ZipFile(out / "results.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("final/v2_replay/effects.csv", z.namelist())
                self.assertNotIn("best.pth", z.namelist())

    @unittest.skipUnless((ROOT / "data/weld5c_v1").is_dir(), "Requires local scheme C dataset")
    def test_common_sites(self):
        import h5py

        for split in SPLITS:
            with h5py.File(ROOT / "data/weld5c_v1" / split / "eval_4x.h5") as h:
                remaining = np.ones(8192, dtype=bool)
                remaining[h["input_indices"][0]] = False
                points = np.vstack((h["input"][0], h["reference"][0][remaining]))
                preds = dict.fromkeys(GROUPS, points)
                rows, mask = report.frame_rows(h, 0, preds)
                self.assertGreaterEqual(mask.sum(), 717)
                self.assertEqual({r["common_anchors"] for r in rows}, {mask.sum()})
                self.assertTrue(all(r["unseen_x1000"] == 0 for r in rows))
                preds["B"] = points[::-1]
                with self.assertRaises(ValueError):
                    report.frame_rows(h, 0, preds)


if __name__ == "__main__":
    unittest.main()
