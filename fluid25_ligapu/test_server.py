"""Small CPU regressions for the server pipeline, with no production output."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fluid19.common import guard_config, read
from . import BATCH_SIZES, DEFAULT_BATCH, report, worker as w
from .adapter import Adapter
from .prepare import adapt, FILES, SOURCE


class Train:
    def __len__(self):
        return 6

    def batch(self, ids):
        y = np.random.default_rng(123).normal(size=(6,1024,3)).astype("f4")[ids]
        return y[:, ::4], y

    def close(self):
        pass


class Frames:
    fingerprint = "example"

    def __init__(self, split, domain="weld"):
        self.domain, self.split = domain, split
        self.ids = ["0010","0011"] if split == "val" else ["0012","0013"]
        self.groups = ["A","B"]
        self.y = np.random.default_rng(45).normal(size=(8192,3)).astype("f4")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.y[::4].copy(), self.y.copy()


class Toy:
    def build(self):
        return torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(3,3))

    def optim(self, net):
        return torch.optim.Adam(net.parameters())

    def loss(self, net, x, y):
        assert net.training
        return (net(torch.tensor(x)) - torch.tensor(y[:,::4])).square().mean()

    def predict_with_stats(self, net, obs, frame_seed):
        assert not net.training and obs.shape == (2048,3)
        return obs.repeat(4,1), dict(passes=1, iterations=10)


class TrainingTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "weld" / w.MODEL
        self.cfg = dict(dataset="weld", model=w.MODEL, protocol=w.PROTOCOL, batch=2,
                        epochs=3, interval=2, train=dict(patches=6,smoke=False),
                        seed=21, rule="minimum CD", val_count=2, lr=.001, gamma=.5, lr_step=20)
        guard_config(self.out, self.cfg)
        self.val, self.test = Frames("val"), Frames("test")

    def fit(self, out):
        with patch.object(w.prior,"Frames",return_value=self.test):
            w.fit(Toy(),self.cfg,Train(),self.val,out)

    def test_resume_at_step_then_validation_and_selection(self):
        reference = self.root / "full"
        guard_config(reference, self.cfg)
        with patch.object(w, "SAVE_STEPS", 1), patch.object(w, "update", side_effect=[1.0, InterruptedError]):
            with self.assertRaises(InterruptedError):
                self.fit(self.out)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            w.restore(self.out, dict(self.cfg, batch=4), None, None)
        # Restart a separate run from a real first optimizer step.
        restart = self.root/"step"
        guard_config(restart, self.cfg)
        orig = w.update
        def interrupt(api, net, opt, data, ids):
            if opt.state:
                raise InterruptedError
            return orig(api,net,opt,data,ids)
        with patch.object(w, "SAVE_STEPS", 1), patch.object(w, "update", side_effect=interrupt):
            with self.assertRaises(InterruptedError):
                self.fit(restart)
        self.assertFalse((restart/"selection.json").exists())
        with patch.object(w.prior,"infer",side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.fit(restart)
        state = torch.load(restart/"last.pth",map_location="cpu",weights_only=True)
        self.assertEqual(state["progress"]["seen"],6)
        self.assertFalse((restart/"test.npy").exists())
        self.fit(restart)
        self.fit(reference)
        a,b = [torch.load(p/"last.pth",map_location="cpu",weights_only=True) for p in (restart,reference)]
        for k in a["model"]:
            torch.testing.assert_close(a["model"][k],b["model"][k],rtol=0,atol=0)
        self.assertEqual([r["val_count"] for r in a["history"]],[0,2,2])
        self.assertEqual(read(restart/"selection.json")["best_epoch"],2)
        with patch.object(w.prior,"infer",side_effect=AssertionError("Repeated validation/test")):
            self.fit(restart)

    def test_report_and_invalid_coverage(self):
        self.fit(self.out)
        geometry = [dict(id=k,group=g) for k,g in zip(self.test.ids,self.test.groups)]
        def measure(row, arrays):
            pred = arrays[w.MODEL]
            cd = float(w.prior.point_scores(pred,self.test.y)["CD"])*1000
            rec = dict(model=w.MODEL, frame=row["id"], group=row["group"], CD_x1000=cd,
                       sites=900, MCFE=.1, extent_RMSE_percent=.2)
            return [rec], np.arange(1024)<900, {w.MODEL:np.ones((3,1024))*.1}
        with patch.object(w.prior,"Frames",return_value=self.test), patch.object(report,"weld_rows",return_value=geometry):
            with patch.object(report,"score",side_effect=ValueError("Fewer than 717 joint curvature sites")):
                with self.assertRaisesRegex(ValueError,"Incomplete geometry"):
                    report.run("weld",self.root)
            self.assertFalse(read(self.root/"weld/protocol.json")["complete"])
            with patch.object(report,"score",side_effect=measure):
                report.run("weld",self.root)
            with (self.root/"weld/summary.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual(next(csv.DictReader(f))["frames"],"2")
            report.run("weld",self.root)
            (self.out/"test_frames.csv").write_text("corrupted", encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Inconsistent"):
                report.run("weld",self.root)

    def test_query_grad_and_parameter_restoration(self):
        api = object.__new__(Adapter)
        api.args = type("Options",(),dict(num_iterations=10))
        net = torch.nn.Linear(3, 3).eval()
        net.bias.requires_grad_(False)
        def fail(args, model, x):
            self.assertTrue(torch.is_grad_enabled())
            model.requires_grad_(False)
            raise InterruptedError
        api.upsample = fail
        with torch.no_grad(), self.assertRaises(InterruptedError):
            api.predict_with_stats(net, torch.zeros(2048,3), 1)
        self.assertTrue(net.weight.requires_grad)
        self.assertFalse(net.bias.requires_grad)

    def test_protocol_and_sources(self):
        self.assertEqual((w.EPOCHS,w.INTERVAL),(100,5))
        self.assertEqual([w.learning_rate(self.cfg,e) for e in [1,20,21,100]],[.001,.001,.0005,.0000625])
        self.assertEqual(w.prior.mean("fluid",[1,1,5],["A","A","B"]),3)
        self.assertAlmostEqual(w.prior.mean("weld",[1,1,5],["A","A","B"]),7/3)
        for f in FILES:
            code = adapt(f,(SOURCE/f).read_text(encoding="utf-8-sig"))
            self.assertNotIn("torch.utils.cpp_extension",code)
            self.assertNotIn("chamfer_3D",code)

    def test_batch_sizes_and_tail(self):
        from fluid23_pair.patches import _SMOKE
        self.assertEqual(DEFAULT_BATCH, 20)
        self.assertTrue({16, 20, 24}.issubset(BATCH_SIZES))
        self.assertLessEqual(2 * max(BATCH_SIZES), _SMOKE)
        for n in (5200, 74964):
            for batch in BATCH_SIZES:
                self.assertNotEqual(n % batch, 1)
        self.assertEqual(divmod(5200, DEFAULT_BATCH), (260, 0))
        self.assertEqual(divmod(74964, DEFAULT_BATCH), (3748, 4))


if __name__ == "__main__":
    unittest.main()
