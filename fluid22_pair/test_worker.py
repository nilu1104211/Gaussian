"""CPU integration checks for the serial runner, CD, and epoch recovery."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch

from . import worker as w, run, ounet
from .sampling import fps


class TinyFrames:
    domain, fingerprint = "weld", "mock"
    def __init__(self, split):
        self.split = split
        self.ids = ["0001", "0002", "0003"] if split == "train" else ["0010", "0011"]
        self.groups = ["1"] * len(self.ids)
        self.target = np.random.default_rng(15).normal(size=(8192,3)).astype("f4")
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, i):
        return self.ids[i], self.target[::4], self.target


class WorkerTest(unittest.TestCase):
    def test_selection_and_means(self):
        self.assertEqual(w.chosen([dict(epoch=k, val_cd=v) for k,v in enumerate(
            [None, 7., 3., None, 3., 5.], 1)]), (3.,3))
        groups = ["A","A","B"]
        self.assertEqual(w.mean("fluid", [0,0,6], groups), 3)
        self.assertEqual(w.mean("weld", [0,0,6], groups), 2)
        with self.assertRaises(ValueError):
            w.mean("fluid", [1., np.nan], groups[:2])
        with patch.object(w.shutil, "disk_usage", return_value=SimpleNamespace(free=2200*2**20)):
            with self.assertRaises(OSError):
                w.space(w.ROOT, 600)

    def test_fps(self):
        x = torch.tensor([[0.,0.,0.], [1.,0.,0.], [2.,0.,0.], [0.,0.,0.]])
        result = fps(x, 3, 42)
        self.assertEqual(set(result[:,0].tolist()), {0.,1.,2.})
        torch.testing.assert_close(result, fps(x, 3, 42))
        with self.assertRaises(ValueError):
            fps(x, 5, 42)

    def test_incomplete_validation_cannot_win(self):
        api = SimpleNamespace(PredictionLimit=ounet.PredictionLimit)
        model = torch.nn.Linear(1, 1)
        events = [(None, {"CD_x1000":0.}), ounet.PredictionLimit("missing")]
        with patch.object(w, "predict", side_effect=events):
            arrays, rows, problem = w.infer(api, model, TinyFrames("val"))
            self.assertEqual(rows, [])
            self.assertIsNone(arrays)
            self.assertIn("0011", problem)
        with patch.object(w, "predict", side_effect=ounet.PredictionLimit("missing")):
            with self.assertRaisesRegex(RuntimeError, "test frame 0010"):
                w.infer(api, model, TinyFrames("test"))

    def test_resume_end_to_end(self):
        # Simulate a crash after the authoritative last.pth, before best.pth.
        train, val, test = [TinyFrames(s) for s in ("train", "val", "test")]
        cfg = dict(model="OUNet",dataset="weld",batch=2,epochs=3,interval=1,seed=42,rule="CD")
        def predict(net,x,seed):
            self.assertEqual(tuple(x.shape), (2048,3))
            self.assertLessEqual(float(x.abs().max()), .500001)
            return x.repeat(4,1), {"passes": 1}
        api = SimpleNamespace(build=lambda:torch.nn.Linear(3,3), optim=ounet.optim,
            loss=lambda net,x,y: (net(x) - y[:,::4]).square().mean(), predict_with_stats=predict)
        with TemporaryDirectory() as tmp, patch.object(w,"OUT",Path(tmp)), \
             patch.object(w,"Frames",return_value=test) as get_test, warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out, clean = Path(tmp)/"resumed", Path(tmp)/"clean"
            out.mkdir()
            clean.mkdir()
            with patch.object(w,"publish",side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    w.fit(api,cfg,train,val,out,False)
            get_test.assert_not_called()
            self.assertTrue((out/"last.pth").exists())
            self.assertFalse((out/"best.pth").exists())
            for d in (out,clean):
                w.fit(api,cfg,train,val,d,False)
                self.assertEqual(w.read(d/"selection.json")["best_epoch"],1)
                self.assertEqual(np.load(d/"test.npy").shape, (2,8192,3))
                with (d/"test_frames.csv").open(encoding="utf-8-sig") as f:
                    self.assertEqual([r["frame"] for r in csv.DictReader(f)],test.ids)
            a,b = [torch.load(d/"last.pth",map_location="cpu",weights_only=True) for d in (out,clean)]
            for k in a["model"]:
                torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)
            self.assertEqual(a["scheduler"], b["scheduler"])
            with patch.object(w,"infer",side_effect=AssertionError("repeated inference")):
                w.fit(api,cfg,train,val,out,False)

    def test_serial_order_and_no_stale_report(self):
        with TemporaryDirectory() as tmp, patch.object(run,"OUT",Path(tmp)), \
             patch.object(run,"check_split"), patch.object(run.sys,"argv",["run"]), \
             patch.object(run,"child",side_effect=[1,0,0,0,0]) as child:
            with self.assertRaises(SystemExit):
                run.main()
            self.assertEqual([c.args for c in child.call_args_list],
                             [("worker","weld","OUNet"), ("worker","weld","SPU-IMR"),
                              ("worker","fluid","OUNet"),("worker","fluid","SPU-IMR"),
                              ("report","fluid")])


if __name__ == "__main__":
    unittest.main()
