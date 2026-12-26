"""CPU checks for the adapter boundary. No O-CNN, CUDA or upstream imports."""
import itertools
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import torch

from . import ounet, sampling


class OUNetTest(unittest.TestCase):
    def test_training_boundary(self):
        x, gt = torch.ones(2, 2048, 3), torch.ones(2, 8192, 3)
        param = torch.nn.Parameter(torch.ones(()))
        got = []

        def transform(pair, i):
            got.append(i)
            pair["input"] *= 2
            pair["gt"] *= 3
            return pair

        def collate(samples):
            def tree(k):
                return SimpleNamespace(cuda=lambda **kw: torch.tensor(samples[0][k]))
            return {"octree": tree("input"), "octree_gt": tree("gt")}

        def net(tree, target, update_octree):
            self.assertFalse(update_octree)
            return param * tree.mean()

        src = SimpleNamespace(transform=transform, collate=collate,
                              solver=SimpleNamespace(compute_loss=lambda t, o: {"loss": t.mean() * o}))
        with patch.object(ounet, "_upstream", return_value=src):
            ounet.loss(net, x, gt).backward()
        self.assertEqual(param.grad.item(), 6)
        self.assertEqual(got, [0, 1])
        self.assertTrue((x == 1).all() and (gt == 1).all())

    def test_rotations_and_merge(self):
        corners = torch.tensor(list(itertools.product([-.5, .5], repeat=3)), dtype=torch.double)
        rotations = list(ounet._rotations(23))
        self.assertEqual(len(rotations), 24)
        self.assertIsNone(rotations[0])
        for matrix in rotations[1:]:
            self.assertAlmostEqual(torch.det(matrix).item(), 1)
            self.assertLess((corners @ matrix.T).abs().max().item() * 1.7, 1)
            torch.testing.assert_close(corners @ matrix.T @ matrix, corners)

        model = torch.nn.Linear(1, 1)
        x = torch.rand(2048, 3) - .5
        calls = []

        def native(net, data):
            self.assertFalse(net.training or torch.is_grad_enabled())
            calls.append(data)
            return torch.cat([data + .03, data[:1] + .03, data[:1] + .04])

        with patch.object(ounet, "_native", side_effect=native), \
                patch.object(sampling, "fps", side_effect=lambda p, n, seed: p[:n]) as sample:
            y, stats = ounet.predict_with_stats(model, x, 23)
            z = ounet.predict(model, x, 23)
        self.assertTrue(torch.equal(x, calls[0]) and torch.equal(y, z) and model.training)
        self.assertEqual(y.shape, (8192, 3))
        self.assertEqual(sample.call_args.args[1:], (8192, 23))
        self.assertEqual(stats, dict(native_points=2050, passes=4, merged_points=8196, guarded=0))

    def test_no_padding_and_abort(self):
        model = torch.nn.Linear(1, 1).eval()
        with patch.object(ounet, "_native", return_value=torch.zeros(2, 3)):
            with self.assertRaisesRegex(ounet.PredictionLimit, "Only 1 distinct"):
                ounet.predict(model, torch.zeros(2048, 3), 7)
        self.assertFalse(model.training)
        check = ounet._growth_guard(7, 8)
        check(None, (), torch.tensor([[1., 1.], [0., 1.]]))
        with self.assertRaisesRegex(ounet.PredictionLimit, "depth 8 would grow 16"):
            check(None, (), torch.tensor([[0., 1.], [0., 1.]]))

    def test_schedule_restart(self):
        a, sa = ounet.optim(torch.nn.Linear(1, 1), 50)
        b, sb = ounet.optim(torch.nn.Linear(1, 1), 50)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The epoch parameter.*")
            a.step()
            sa.step(5)
            b.load_state_dict(a.state_dict())
            sb.load_state_dict(sa.state_dict())
            for epoch in (6, 22, 50):
                for opt, schedule in ((a, sa), (b, sb)):
                    opt.step()
                    schedule.step(epoch)
                    self.assertAlmostEqual(opt.param_groups[0]["lr"], .0005 * (1 - epoch / 50) ** .9)


if __name__ == "__main__":
    unittest.main()
