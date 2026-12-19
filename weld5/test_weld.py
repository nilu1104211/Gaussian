"""CPU data/metric checks using the unmodified local package, no model weights."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from weldset import ROOT, WeldTrain, geometry, verify
from score import compare_frame

DATA = Path(os.environ.get("WELD_DATA", ROOT / "data/weld_split_811_v2"))


class LinuxExtensionTests(unittest.TestCase):
    def test_private_extensions(self):
        import engines
        from unittest.mock import Mock

        ops = SimpleNamespace(__file__="private_pointops.so")
        cd = SimpleNamespace(__file__="private_chamfer.so")
        for name, missing_ops, missing_cd in (
            ("PointPAD", False, False), ("PointPAD", True, False),
            ("PointPAD", True, True), ("PSCU", True, True), ("PSCU", True, False),
        ):
            modules = {"pointops_cuda": None if missing_ops else ops,
                       "chamfer_3D": None if missing_cd else cd}
            def build(training):
                sys.modules["pointops_cuda"] = ops
                if training:
                    sys.modules["chamfer_3D"] = cd

            native = SimpleNamespace(_linux_extensions=Mock(side_effect=build))
            with self.subTest(model=name, ops=missing_ops, cd=missing_cd), \
                    patch.dict(sys.modules, modules), \
                    patch.object(engines.importlib.util, "spec_from_file_location") as spec, \
                    patch.object(engines.importlib.util, "module_from_spec", return_value=native):
                engines.preload_linux_ops(name)
                self.assertIs(sys.modules["chamfer_3D"], cd)
                if name == "PointPAD":
                    self.assertIs(sys.modules["pointops_cuda"], ops)
                if missing_cd or (missing_ops and name == "PointPAD"):
                    native._linux_extensions.assert_called_once_with(training=missing_cd)
                else:
                    spec.assert_not_called()


class ScheduleTests(unittest.TestCase):
    def test_schedule_and_restart(self):
        import worker
        import torch

        class Stub:
            def __init__(self, *args):
                self.net = torch.nn.Linear(1, 1)
                self.optimizer = torch.optim.SGD(self.net.parameters(), lr=.01)

            def prepare(self, *args):
                pass

            def step(self, batch, step, epoch):
                self.epoch = epoch
                return 1.

            def finish_epoch(self):
                pass

            def extra(self):
                return {}

        marks = []

        def validation(engine, root, split, limit):
            self.assertEqual(split, "val")
            marks.append(engine.epoch)
            return [(None, abs(engine.epoch - 65))]

        cfg = dict(batch_size=1, model="PU-CRN", epochs=100, val_every=5, seed=42)
        args = SimpleNamespace(action="train", model="PU-CRN", data=Path("."))
        with tempfile.TemporaryDirectory() as d, patch.object(worker, "Engine", Stub), \
                patch.object(worker, "WeldTrain", return_value=[1]), patch.object(worker, "frames", validation), \
                patch.object(worker.torch.cuda, "get_device_name", return_value="stub"), \
                patch.object(worker.torch.cuda, "reset_peak_memory_stats"), patch("builtins.print"):
            out = Path(d)
            worker.train(args, cfg, out)
            worker.train(args, cfg, out)
            self.assertEqual(marks, list(range(5, 101, 5)))
            self.assertEqual(worker.load(out / "final.pth", cfg)["epoch"], 100)
            self.assertEqual(worker.load(out / "best.pth", cfg)["epoch"], 65)


@unittest.skipUnless((DATA/"split.json").is_file(), "Set WELD_DATA to the v2 folder")
class WeldTests(unittest.TestCase):
    def test_package(self):
        verify(DATA)
        ids = [set((DATA / f"{k}.txt").read_text().splitlines()) for k in ("train","val","test")]
        self.assertEqual([len(s) for s in ids], [650,81,82])
        self.assertEqual(len(set.union(*ids)), 813)

    def test_patch_indices(self):
        data = WeldTrain(DATA, "B", 4)
        geom = geometry(data, 42)
        self.assertTrue((geom["indices"] >= 0).all())
        with h5py.File(DATA / "train/local_4x.h5") as f:
            for i in range(len(data)):
                pair = data[i]
                ix = f["input_indices"][i].astype("i8")
                np.testing.assert_allclose(pair["input"], pair["gt"][ix], atol=1e-6)

    def test_stereo_only(self):
        data = WeldTrain(DATA, "PSCU", 4)
        with h5py.File(DATA / "train/whole_4x.h5") as f:
            for i in range(len(data)):
                pair = data[i]
                valid = pair["weight"].numpy() > 0
                self.assertTrue(valid.any())
                self.assertFalse(valid.all())
                self.assertTrue(np.isfinite(pair["gt"].numpy()).all())
                self.assertFalse(pair["gt"].numpy()[~valid].any())
                np.testing.assert_array_equal(valid, f["strong"][i].astype(bool))

    def test_metric_masks(self):
        with h5py.File(DATA / "test/eval_4x.h5") as h:
            y = h["reference"][0]
            identical = h["scr_reference"][0]
            result, mask = compare_frame(h, 0, {"exact": y, "smooth": identical})
            self.assertEqual(result[0]["CD_x1000"], 0.)
            self.assertTrue(np.all(mask <= h["original_common_mask"][0]))
            self.assertAlmostEqual(result[1]["MCFE"], 0., places=10)
            result, mask = compare_frame(h, 0, {"exact": y, "bad": y * 100})
            self.assertLess(int(mask.sum()), 717)
            self.assertIsNone(result[0]["MCFE"])


if __name__ == "__main__":
    unittest.main()
