"""Fast checks for initialization, angle gradients and parity with the original L3 ranking."""
import math
import unittest

import torch
from network.PUCRN import CRNet
from fluid9_direction import build_net, decode_angle
from fluid9_evaluate import choose
from fluid8_l3_evaluate import choose as choose_l3


class DirectionChecks(unittest.TestCase):
    def test_shared_initialization(self):
        torch.manual_seed(42)
        baseline = CRNet("consensus")
        state = baseline.state_dict()
        after = torch.random.get_rng_state()
        for name in ("G1", "G2"):
            torch.manual_seed(42)
            net = build_net(name)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), after))
            current = net.state_dict()
            self.assertEqual(set(state), set(current))
            for k, old in state.items():
                new = current[k]
                if k.startswith("upsampling_stage_2.param_head.4."):
                    self.assertEqual(len(new), 12 if name == "G1" else 13)
                    new = new[:12].clone()
                    if k.endswith("bias"):
                        new[8] = old[8]
                self.assertTrue(torch.equal(old, new), k)
            raw = net.upsampling_stage_2.param_head[-1].bias
            self.assertAlmostEqual(float(decode_angle(raw, name)), math.pi/4, places=6)
            # The quadratic stage must reproduce L3 at equal angle and equal inputs.
            base = baseline.upsampling_stage_2.eval()
            stage = net.upsampling_stage_2.eval()
            x = torch.randn(1,3,64)
            with torch.no_grad():
                reference_weight = base.param_head[-1].weight[8].clone()
                base.param_head[-1].weight[8].zero_()
                stage.param_head[-1].weight[8].zero_()
                if name == "G2":
                    stage.param_head[-1].weight[12].zero_()
                expected, charts = base.forward_with_aux(x)
                actual, other = stage.forward_with_aux(x)
                torch.testing.assert_close(actual, expected)
                self.assertEqual(set(other), set(charts))
                for k,v in charts.items():
                    torch.testing.assert_close(other[k], v)
                base.param_head[-1].weight[8].copy_(reference_weight)

    def test_angles(self):
        x = torch.zeros(4,13, dtype=torch.float64)
        x[:,8] = torch.tensor([1.,0.,-1.,0.])
        x[:,12] = torch.tensor([0.,1.,0.,0.])
        x.requires_grad_()
        theta = decode_angle(x, "G2").flatten()
        torch.testing.assert_close(theta, x.new_tensor([0.,math.pi/4,math.pi/2,math.pi/4]))
        theta.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertNotEqual(float(x.grad[0,12]), 0.)
        self.assertNotEqual(float(x.grad[1,8]), 0.)
        g1 = torch.randn(4,12,requires_grad=True)
        decode_angle(g1, "G1").sum().backward()
        torch.testing.assert_close(g1.grad[:,8], torch.full_like(g1[:,8],math.pi))

    def test_selection(self):
        for baseline in (True, False):
            for passing in (True, False):
                def records(direction):
                    common = dict(n_frames=810, MCFE_valid_frames=810, CD_x1000=1.,
                                  extent_RMSE_percent=1., bilateral_recovery_percent=100.)
                    result = [dict(common,model="v1-e100-half",checkpoint_epoch=100,MCFE=.6)] if baseline else []
                    for i in range(10,101,10):
                        result.append(dict(common,model=f"{direction}-scratch-e{i:02d}-half",
                             checkpoint_epoch=i, MCFE=.2 if i==10 else .5,extent_RMSE_percent=1. if i==20 and passing else 2.))
                    return result
                ids = list(range(10,101,10))
                ref, _, expected_reason = choose_l3(records("L3"), ids, 810)
                for name in ("G1","G2"):
                    selected, _, reason = choose(records(name),ids,810,name)
                    self.assertEqual(reason,expected_reason)
                    self.assertEqual(selected["checkpoint_epoch"],ref["checkpoint_epoch"])


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()
