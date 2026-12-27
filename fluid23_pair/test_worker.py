"""End-to-end control-plane tests with small CPU fixtures, never production output."""
from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import report, run, worker as w
from .ops import fps


class Train:
    def __len__(self):
        return 5

    def batch(self, indices):
        y = np.random.default_rng(11).normal(size=(5,1024,3)).astype("f4")[indices]
        return y[:, ::4], y

    def close(self):
        pass


class Samples:
    domain = "weld"
    fingerprint = "fixed"
    groups = ["g1", "g2"]

    def __init__(self, split):
        self.split = split
        self.ids = ["0010","0011"] if split == "val" else ["0012","0013"]
        self.y = np.random.default_rng(10).normal(size=(8192,3)).astype("f4")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.y[::4].copy(), self.y.copy()


def fixture():
    def pred(net, x, seed):
        assert not net.training and not torch.is_grad_enabled()
        assert x.shape == (2048, 3) and abs(float(x.norm(dim=1).max()) - 1) < 1e-6
        return x.repeat(4, 1), {"passes": 1, "native_points": 8192}
    def loss(net, x, y):
        assert x.shape[1:] == (256, 3) and y.shape[1:] == (1024, 3)
        return (net(x+torch.randn_like(x)*.01) - y[:, ::4]).square().mean()
    return SimpleNamespace(build=lambda: torch.nn.Linear(3,3),
        optim=lambda net: torch.optim.Adam(net.parameters()), loss=loss,
        lr_at=lambda t: .001 * (1.0 - t), predict_with_stats=pred)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cfg = dict(dataset="weld", model="LGSur-Net", protocol=w.PROTOCOL, batch=2,
                        epochs=3, interval=1, seed=42, rule="val_cd", val_count=2, train={"smoke":False})
        self.val, self.test = Samples("val"), Samples("test")

    def test_resume_after_commit_and_no_early_test(self):
        api = fixture()
        first, second = self.root/"restart", self.root/"uninterrupted"
        first.mkdir()
        second.mkdir()
        with patch.object(w, "Frames", return_value=self.test) as loader:
            with patch.object(w, "publish", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    w.fit(api, self.cfg, Train(), self.val, first)
            loader.assert_not_called()
            self.assertTrue((first/"last.pth").exists())
            self.assertFalse((first/"best.pth").exists())
            for out in (first, second):
                w.fit(api, self.cfg, Train(), self.val, out)
                self.assertEqual(w.read(out/"selection.json")["best_epoch"], 1)
                self.assertEqual(w.read(out/"test.json")["frames"], self.test.ids)
                with (out/"epochs.csv").open(encoding="utf-8-sig") as stream:
                    self.assertEqual([int(r["val_count"]) for r in csv.DictReader(stream)], [2]*3)
            a,b = [torch.load(path/"last.pth", map_location="cpu", weights_only=True)
                   for path in (first, second)]
            for k in a["model"]:
                torch.testing.assert_close(a["model"][k], b["model"][k], rtol=0, atol=0)
            with patch.object(w,"infer",side_effect=AssertionError("Repeated inference")):
                w.fit(api, self.cfg, Train(), self.val, first)
            self.assertEqual(np.load(first/"test.npy").shape, (2,8192,3))

    def test_reject_incomplete_val_and_unusable_prediction(self):
        for count, val in [(1,0.1), (2,float("nan")), (2,None)]:
            with self.assertRaises(ValueError):
                w.verify_history([dict(epoch=1, val_count=count, val_cd=val)], self.cfg)
        api = fixture()
        api.predict_with_stats = lambda net,x,seed: (x,{})
        with self.assertRaisesRegex(ValueError,"Invalid prediction"):
            w.infer(api, api.build(), self.val)
        self.assertEqual(w.mean("weld",[0,0,6],["A","A","B"]), 2)
        self.assertEqual(w.mean("fluid",[0,0,6],["A","A","B"]), 3)

    def test_queue_cannot_merge_a_failed_pair(self):
        with patch.object(run,"OUT",self.root), patch.object(run,"check_split"), \
                patch.object(run,"child",side_effect=[0,1,0,0,0]) as job:
            with self.assertRaises(SystemExit):
                run.main([])
            self.assertEqual([c.args for c in job.call_args_list],[
                ("worker","weld","LGSur-Net"), ("worker","weld","APU-SMOG"),
                ("worker","fluid","LGSur-Net"), ("worker","fluid","APU-SMOG"), ("report","fluid")])
            self.assertEqual(w.read(self.root/"status.json")["jobs"]["weld/report"], "blocked")

    def test_fps_keeps_near_origin_and_checks_count(self):
        x = torch.tensor([[.1,0,0],[0.,0.,0.],[.01,0.,0.],[.12,0.,0.]])
        self.assertEqual(set(fps(x, 4, None)[:,0].tolist()), set(x[:,0].tolist()))
        torch.testing.assert_close(fps(x,3,17), fps(x,3,17))
        with self.assertRaises(ValueError):
            fps(x, 5)

    def test_report_hashes_coverage_and_joint_mask(self):
        dest = self.root/"weld"
        test = self.test
        with patch.object(w,"Frames",return_value=test):
            for name in w.MODELS:
                cfg = dict(self.cfg, model=name, epochs=1)
                out = dest/name
                w.guard_config(out,cfg)
                w.fit(fixture(),cfg,Train(),self.val,out)
        geometry = [dict(id=key,group=grp) for key,grp in zip(test.ids,test.groups)]
        def fake_score(row, arrays):
            assert all(a.shape == (8192,3) for a in arrays.values())
            cd = float(w.point_scores(next(iter(arrays.values())),test.y)["CD"])*1000
            mask = np.arange(1024)<900
            rec = [dict(model=k, group=row["group"], frame=row["id"], CD_x1000=cd,
                        sites=900, MCFE=.1, extent_RMSE_percent=.2) for k in arrays]
            return rec, mask, {k:np.ones((3,1024))*.1 for k in arrays}
        with patch.object(report,"OUT",self.root), patch.object(report,"Frames",return_value=test), \
             patch.object(report,"weld_rows",return_value=geometry):
            with patch.object(report,"score",side_effect=ValueError("Fewer than 717 joint curvature sites")):
                with self.assertRaisesRegex(ValueError, "Incomplete test"):
                    report.run("weld")
                self.assertFalse((dest/"summary.csv").exists())
                self.assertFalse(w.read(dest/"protocol.json")["complete"])
            with patch.object(report,"score",side_effect=fake_score) as scoring:
                report.run("weld")
                report.run("weld")
                self.assertEqual(scoring.call_count, 2)
                self.assertEqual(w.read(dest/"protocol.json")["common_sites"], 1800)
                with np.load(dest/"errors.npz") as z:
                    self.assertEqual(z["mask"].shape,(2,1024))
                    self.assertEqual(z["APU-SMOG"].shape,(2,3,1024))
            with (dest/"LGSur-Net/test_frames.csv").open("a") as f:
                f.write("\n")
            with self.assertRaisesRegex(ValueError,"Inconsistent"):
                report.run("weld")


if __name__ == "__main__":
    unittest.main()
