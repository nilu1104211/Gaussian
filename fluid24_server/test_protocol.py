"""CPU checks of the paired training and evaluation contract."""
from __future__ import annotations

from types import SimpleNamespace
from unittest import TestCase
import numpy as np
import torch

from .common import SEED,batches,crop,noisy,patch
from .evaluate import inputs


class ProtocolTest(TestCase):
    def test_random_811(self):
        plans=list(batches(31,100,SEED))
        got=np.stack([np.rint(s*100).astype(int) for _,s in plans])
        self.assertTrue(np.all(np.sort(got)==np.array([0]*8+[1,2])))
        self.assertGreater(len(np.unique(got,axis=0)),20)
        self.assertEqual(len(set(np.concatenate([x for x,_ in plans])[:31])),31)
        for (i,s),(j,t) in zip(plans,batches(31,100,SEED)):
            np.testing.assert_array_equal(i,j)
            np.testing.assert_array_equal(s,t)

    def test_only_input_changes(self):
        ids,sigma=next(batches(10,1,SEED))
        rng=lambda:torch.Generator().manual_seed(42)
        y=torch.randn((10,8192,3),generator=rng())
        x=y[:,:2048].clone()
        data=SimpleNamespace(x=x, y=y, idx=torch.arange(2048).expand(10,-1))
        pristine=y.clone()
        obs,query,target=crop(data,ids,sigma,rng())
        self.assertTrue(torch.equal(x[ids][sigma==0],obs[sigma==0]))
        z=obs-x[ids]
        for level in (1,2):
            err=z[np.rint(sigma*100)==level]
            self.assertLess(abs(float(err.std())-level/100),.001)
        parents=x[ids].gather(1,query[...,None].expand(-1,-1,3))
        self.assertTrue(torch.equal(target[:,:256],parents))
        inp,gt=patch(data,ids,sigma,rng())
        self.assertTrue(torch.equal(inp[sigma==0],gt[sigma==0,:256]))
        self.assertTrue(torch.equal(pristine,y))
        seq=rng()
        self.assertFalse(torch.equal(noisy(x,sigma,seq),noisy(x,sigma,seq)))

    def test_fixed_test_inputs(self):
        x=np.random.default_rng(15).normal(size=(2048,3)).astype("f4")
        frame=dict(id="0001",x=x)
        a=inputs(frame,"weld")
        self.assertEqual(a.shape,(4,2048,3))
        np.testing.assert_array_equal(a[0],x)
        np.testing.assert_array_equal(a,inputs(frame,"weld"))
        np.testing.assert_allclose(2*(a[2]-x),a[3]-x,atol=1.e-6)
        self.assertFalse(np.array_equal(a[1],inputs(frame,"fluid")[1]))
