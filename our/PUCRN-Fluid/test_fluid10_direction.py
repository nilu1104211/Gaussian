"""CPU checks for G2 parity, spacing gradients, isolated supports and calibration."""
from types import SimpleNamespace
import unittest

import torch
from torch.utils.data import DataLoader

from fluid9_direction import build_net as original
from fluid10_direction import DESCRIPTION, build_net, pair_support, spacing_factor
from fluid10_objective import calibrate_pair, terms
from fluid8_train import model_hash
from train_fluid import ChamferLoss, point_ops


class PairChecks(unittest.TestCase):
    def setUp(self):
        point_ops._cuda_ops = None
        torch.manual_seed(4321)
        self.x = torch.randn(2, 3, 64) * .02
        self.x[:, :, -1] = .7

    def test_scratch_parity(self):
        torch.manual_seed(42)
        old = original("G2").eval()
        after = torch.random.get_rng_state()
        with torch.no_grad():
            result = old(self.x)
            for group in DESCRIPTION:
                torch.manual_seed(42)
                net = build_net(group).eval()
                self.assertTrue(torch.equal(after, torch.random.get_rng_state()))
                for key, value in old.state_dict().items():
                    self.assertTrue(torch.equal(value, net.state_dict()[key]), key)
                self.assertEqual(net.upsampling_stage_2.spacing_head is not None, group in ("B", "D"))
                self.assertEqual(DESCRIPTION[group]["pair_supervision"], group in ("C", "D"))
                torch.testing.assert_close(net(self.x), result, rtol=0, atol=0)

    def test_spacing_and_chart(self):
        net = build_net("D").eval()
        stage = net.upsampling_stage_2
        with torch.no_grad():
            _, before = net(self.x, return_aux=True)
            stage.spacing_head.bias.fill_(-.5)
            _, after = net(self.x, return_aux=True)
            g, risk = after["spacing"], after["risk"]
            self.assertTrue(risk.any() and (~risk).any())
            self.assertTrue((g[~risk] == 1).all() and (g[risk] < 1).all())
            torch.testing.assert_close(after["height"], before["height"] * g.unsqueeze(-1)**2)
            torch.testing.assert_close(after["mu"], before["mu"])
            torch.testing.assert_close(after["sigma"], before["sigma"] * g.unsqueeze(-1))
            torch.testing.assert_close(after["pair"][~risk], before["pair"][~risk])
            h = torch.zeros(1, 64, 5)
            s = torch.tensor([[[1.], [1.], [1.], [3.], [10.]]])
            stage.spacing_head.bias.fill_(-100)
            _, factor = spacing_factor(s, h, stage.spacing_head)
            torch.testing.assert_close(factor.flatten(), torch.tensor([1., 1., 1., 1., .1]))

    def test_mask_and_symmetry(self):
        pair = torch.randn(2, 5, 2, 3, requires_grad=True)
        center, radius, h = torch.zeros(2, 5, 3), torch.full((2, 5), .1), torch.ones(2, 5)
        use = torch.arange(5).expand(2, -1) < 3
        center[~use] = float("nan")
        h[~use] = 0.
        loss, n = pair_support(pair, center, radius, h, use)
        self.assertEqual(n.item(), 6)
        other, _ = pair_support(pair.flip(2)*2, center*2, radius*2, h*2, use)
        torch.testing.assert_close(loss, other)
        grad, = torch.autograd.grad(loss, pair)
        self.assertTrue(torch.isfinite(grad).all() and (grad[~use] == 0).all())
        empty, _ = pair_support(pair, center, radius, h, use & False)
        self.assertEqual(empty.item(), 0.)
        self.assertEqual(torch.autograd.grad(empty, pair)[0].abs().max().item(), 0.)

    def test_nonzero_pair_calibration_and_backward(self):
        # A tiny isolated component at the last input, the remaining points on a dense sheet.
        records = [dict(input=x.T, gt=torch.randn(256, 3)*.02, radius=torch.ones(1), patch_index=i,
                        pair_center=x.T.repeat_interleave(2, 0), pair_valid=torch.arange(128) >= 126,
                        pair_h=torch.full((128,), .02), pair_radius=torch.full((128,), .01))
                   for i, x in enumerate(self.x)]
        geom = dict(indices=torch.arange(3).expand(2, -1), radius=torch.full((2,), .08),
                    inv_metric_radius=torch.ones(2), quantiles=[.1, 2.])
        args = SimpleNamespace(arm="L3", seed=42, device="cpu", pair=True)
        loader = DataLoader(records, batch_size=2, generator=torch.Generator())
        for key in ("C", "D"):
            torch.manual_seed(42)
            net = build_net(key).train()
            initial, rng = model_hash(net), torch.random.get_rng_state()
            report = calibrate_pair(args, net, loader, geom, ChamferLoss(), .0004)
            self.assertEqual(model_hash(net), initial)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            self.assertGreater(report["lambda_pair"], 0.)
            cd, curve, pair, _, stats, _ = terms(args, net, next(iter(loader)), geom, ChamferLoss())
            self.assertGreater(stats[3].item(), 0)
            head = net.upsampling_stage_2
            grad, = torch.autograd.grad(pair, head.param_head[-1].weight, retain_graph=True)
            self.assertGreater(grad[:3].abs().max().item(), 0.)
            if key == "D":
                dg, = torch.autograd.grad(pair, head.spacing_head.bias, retain_graph=True)
                self.assertGreater(dg.item(), 0.)
            (cd + .0004 * curve + report["lambda_pair"] * pair).backward()
            for p in net.parameters():
                self.assertTrue(p.grad is None or torch.isfinite(p.grad).all())


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
