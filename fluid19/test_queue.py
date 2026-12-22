"""CPU checks for the two datasets, clean restarts and the 20-epoch schedule."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from fluid18_refine.test_train import example
from fluid19 import common, evaluate, refinement, run, worker


class Tiny:
    def __init__(self):
        self.net = torch.nn.Linear(1, 1)
        self.dataset = torch.arange(256, dtype=torch.float32) / 256
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=.01)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 1, .8)
        self.steps = 0

    def prepare(self, loader, state):
        if state:
            self.steps = state["steps"]

    def extra(self):
        return dict(steps=self.steps)

    def step(self, batch, step, epoch):
        assert self.steps == step
        self.optimizer.zero_grad()
        loss = self.net(batch[:, None]).square().mean()
        loss.backward()
        self.optimizer.step()
        self.steps += 1
        return loss.item()

    def finish_epoch(self):
        self.scheduler.step()


class QueueTests(TestCase):
    def test_serial_order(self):
        expected = ["PU-CRN","PointPAD","PSCU","PUFM","Grad-PU","ANCF-Net","RepKPU","PU-GAT","B"]
        jobs = [("weld", n, 100) for n in expected] + [("weld","refine",20),("fluid","refine",20)]
        self.assertEqual(run.plan("both"), jobs)
        self.assertEqual(run.plan("weld"), jobs[:-1])
        self.assertEqual(run.plan("fluid"), jobs[-1:])
        with TemporaryDirectory() as tmp, patch.object(run, "verify_weld"), patch.object(run, "verify_fluid"), \
                patch.object(run, "child") as call, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            args = SimpleNamespace(only="both",out=Path(tmp),weld_root="W",fluid_root="F",plan=False,
                     train_only=True,verify_only=False,check_only=False,eval_only=False,workers=1)
            run.run(args)
            self.assertEqual(len(call.call_args_list),22)
            parts = [k.args for k in call.call_args_list[11:]]
            self.assertEqual([k[:4] for k in parts[:9]], [("worker","train",n,"W") for n in expected])
            self.assertEqual([k[:3] for k in parts[9:]], [("refinement","weld","W"),("refinement","fluid","F")])
            def fail(*command):
                if command[:3] == ("worker","train","B"):
                    raise RuntimeError("interrupted")
            call.reset_mock()
            call.side_effect = fail
            with self.assertRaisesRegex(SystemExit, "weld/B"):
                run.run(args)
            self.assertEqual(len(call.call_args_list),21)
            self.assertEqual(call.call_args.args[:3],("refinement","fluid","F"))

    def test_resume_and_selection(self):
        with TemporaryDirectory() as tmp, patch.object(worker,"read_frames"), \
                patch.object(worker,"engine_for",side_effect=lambda *a: Tiny()), \
                patch.object(worker,"predict") as predictions, redirect_stdout(StringIO()), \
                patch.object(worker,"INTERVAL",1),patch.object(worker,"EPOCHS",3),patch.object(common,"EPOCHS",3):
            root=Path(tmp)
            p=root/"data"
            p.write_bytes(b"tiny")
            def fit(name):
                worker.train("PU-CRN",root,p,root/name)
            predictions.side_effect=[[(None, .2)], RuntimeError("interrupted")]
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                fit("a")
            predictions.side_effect=[[(None, .1)], [(None, .1)]]
            fit("a")
            predictions.side_effect=[[(None, v)] for v in (.2,.1,.1)]
            fit("b")
            a,_=common.selected_model(root/"a","PU-CRN")
            b,_=common.selected_model(root/"b","PU-CRN")
            self.assertEqual(a["epoch"], 2)
            for k,v in a["model"].items():
                self.assertTrue(torch.equal(v,b["model"][k]))
            fit("a")
            with self.assertRaises(ValueError):
                common.selected_model(root/"a","PU-CRN",smoke=True)
            p.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                fit("a")

    def test_independent_head(self):
        one, two = example(1), example(2)
        head=refinement.FullFrameRefine()
        term=refinement.loss(head,one)
        one["weight"].fill(np.nan)
        torch.testing.assert_close(refinement.loss(head,one),term)
        with TemporaryDirectory() as tmp, patch.object(refinement,"parent",return_value=(None,"weld-sha")), \
                patch.object(refinement,"weld_rows",return_value=[]), patch.object(refinement,"digest",side_effect=
                    lambda path: common.digest(path) if path.is_file() else "dummy"), \
                patch.object(refinement,"cache",return_value=([one],[two])),redirect_stdout(StringIO()):
            base=Path(tmp)
            refinement.run("weld",base,base,1,smoke=True)
            h=refinement.selected_head("weld",base,"weld-sha",smoke=True)
            with self.assertRaises(ValueError):
                refinement.selected_head("fluid",base,"weld-sha",smoke=True)
            with self.assertRaises(ValueError):
                refinement.selected_head("weld",base,"weld-sha")
            with self.assertRaises(ValueError):
                refinement.selected_head("weld",base,"other",smoke=True)
            with torch.no_grad():
                pred=h(torch.from_numpy(two["raw"])).numpy()
            result,mask,_=evaluate.score(two,{"B":two["raw"],evaluate.REFINED:pred})
            self.assertEqual(len(result),2)
            self.assertGreaterEqual(mask.sum(),717)
            self.assertEqual(result[0]["sites"],result[1]["sites"])
            rec=common.read(base/"refine/selection.json")
            for key in evaluate.FIELDS:
                self.assertAlmostEqual(result[1][key],rec["validation"][key],places=6)
            with (base/"refine/best.pth").open("ab") as f:
                f.write(b"bad")
            with self.assertRaises(ValueError):
                refinement.selected_head("weld",base,"weld-sha",smoke=True)
