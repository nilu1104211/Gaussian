"""CPU checks for the official PU-CRN worker. No external data or CUDA required."""
from unittest import TestCase

import numpy as np
import torch

from . import pucrn as p


class PucrnTest(TestCase):
    def test_full_epoch_keeps_tail_and_811(self):
        for domain, count, updates, tail in [("fluid", 74970, 1172, 26), ("weld", 5200, 82, 16)]:
            n = p.COUNTS[domain][0]
            self.assertEqual(p._draws(domain, False), count)
            batches = list(p._batches(n, count, p.BATCH, p.TRAIN_SEED))
            self.assertEqual(len(batches), updates)
            self.assertEqual(len(batches[-1][0]), tail)
            ids, sigma = [np.concatenate(x) for x in zip(*batches)]
            self.assertEqual(len(ids), count)
            self.assertEqual(len(set(ids[:n])), n)
            levels = np.rint(sigma*100).astype(int)
            self.assertEqual(np.bincount(levels).tolist(), [count*8//10, count//10, count//10])
            self.assertTrue(np.all(np.sort(levels.reshape(-1, 10)) == [0]*8+[1,2]))

    def test_reference_fps_and_chamfer_grad(self):
        # Index 1 is farthest from the first point, but excluded by the official
        # near-zero test. Index 2 wins the tie with 3 under CUDA lane reduction.
        xyz = torch.tensor([[[2.,0.,0.], [0.,0.,0.], [2.,1.,0.], [2.,-1.,0.]]])
        ids = p._torch_fps(xyz, 3)
        self.assertEqual(ids.tolist(), [[0,2,3]])
        self.assertTrue(torch.equal(p._torch_gather(xyz.transpose(1,2), ids).transpose(1,2),
                                    xyz[:, [0,2,3]]))
        rng = torch.Generator().manual_seed(999)
        a = torch.randn(2, 170, 3, generator=rng, requires_grad=True)
        b = torch.randn(2, 190, 3, generator=rng, requires_grad=True)
        forward, _, backward, _ = p._torch_nn(a,b)
        distance = (a[:, :, None] - b[:, None]).square().sum(-1)
        ref = distance.amin(2).mean()+distance.amin(1).mean()
        value = forward.mean()+backward.mean()
        torch.testing.assert_close(value, ref)
        for actual, expected in zip(torch.autograd.grad(value,(a,b)), torch.autograd.grad(ref,(a,b))):
            torch.testing.assert_close(actual, expected)

    def test_cpu_native_network_and_rotation(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        main, net = p._build(torch.device("cpu"))
        self.assertEqual(main.backends, {"fps":"torch", "distance":"torch"})
        self.assertEqual(type(net).__name__, "CRNet")
        self.assertEqual([type(m).__name__ for m in net.children()], ["SubNetwork"]*3)
        x, y = torch.randn(2,32,3), torch.randn(2,128,3)
        np.random.seed(37)
        q, gt = p._rotate(main,x,y)
        np.random.seed(37)
        expected = main.pc_utils.rotate_point_cloud_and_gt(x.numpy().copy(), y.numpy().copy())
        np.testing.assert_allclose(q.numpy(), expected[0], atol=1.e-6)
        np.testing.assert_allclose(gt.numpy(), expected[1], atol=1.e-6)
        model = main.Model(net, "train", main.args)
        before = next(net.parameters()).detach().clone()
        model.set_input(q.transpose(1,2), torch.ones(2), label_pc=gt.transpose(1,2))
        losses, lr = model.optimize(0, 1)
        self.assertEqual(len(losses),3)
        self.assertTrue(torch.isfinite(sum(losses)))
        self.assertEqual(lr, .001)
        self.assertFalse(torch.equal(before, next(net.parameters())))
        with torch.no_grad():
            self.assertEqual(tuple(net.eval()(q.transpose(1,2)).shape),(2,128,3))
