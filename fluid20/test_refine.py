"""Regression tests for the optional refinement. Cached validation is optional."""
import unittest
import numpy as np
from weld5c_tune.surface_post import adjust_surface, retract
from .refine import (N, ROOT, DEFAULT, conserve, describe, gain_weights,
                     refine, surface, validate, cross)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20)
        self.raw = rng.uniform(-.5, .5, size=(8192,3)).astype("f4")
        self.raw[N] = (1,0,0)

    def test_identity(self):
        np.testing.assert_array_equal(conserve(self.raw,self.raw.copy()),self.raw)

    def test_observations_and_extent(self):
        x = self.raw
        p = x.copy()
        p[N:] += np.array([.2,-.1,.15],dtype="f4")
        p[N+1] = (3,3,3)
        p[N+2:N+50] = x[N+2:N+50]
        p[N+50:] += np.random.default_rng(1).normal(size=p[N+50:].shape).astype("f4")*.03
        r = conserve(x,p)
        np.testing.assert_array_equal(r[:N+50],x[:N+50])
        self.assertFalse(np.array_equal(r,x))
        c = x.mean(axis=0,dtype="f8")
        np.testing.assert_allclose(r.mean(axis=0,dtype="f8"),c,atol=1.e-7,rtol=0)
        self.assertEqual(np.linalg.norm(r-c,axis=1).max(),np.linalg.norm(x-c,axis=1).max())

    def test_bad_input(self):
        altered = self.raw.copy()
        altered[0,0] += 1
        with self.assertRaises(ValueError):
            conserve(self.raw,altered)
        with self.assertRaises(ValueError):
            validate(self.raw.astype("f8"))
        altered[0,0] = np.nan
        with self.assertRaises(ValueError):
            validate(altered)
        with self.assertRaises(ValueError):
            describe(self.raw,(np.zeros((2,10)),np.zeros(2)),np.zeros((24576,3)),np.zeros(6144,dtype=int))

    def test_unit_gains_match_historical_operator(self):
        baseline = adjust_surface(self.raw, fraction=.5)
        np.testing.assert_array_equal(surface(retract(self.raw,.5),np.ones((6144,2))),baseline)

    def test_matching_and_half_limit(self):
        raw = self.raw
        c = np.concatenate([raw[N:],raw[N:],raw[N:],raw[N:]])
        weights = np.zeros((2,10),dtype="f4"),np.zeros(2,dtype="f4")
        gains,step,adaptive = describe(raw,weights,c,np.arange(6144))
        np.testing.assert_array_equal(gains,np.ones((6144,2)))
        np.testing.assert_array_equal(step,np.zeros_like(step))
        np.testing.assert_allclose(adaptive,retract(raw,.5),rtol=0,atol=1e-7)


CACHE = ROOT/"tmp/fluid20/val810"
REPLAY = ROOT/"tmp/fluid20/manual810/proposals"


@unittest.skipUnless(DEFAULT.exists() and REPLAY.is_dir(), "needs local validation replay")
class ReplayTests(unittest.TestCase):
    def test_public_api(self):
        from .inference import apply, MODES
        from .ablate import ablate
        from .simple import simple, redistribute
        from .refine import adjust
        key = "F0006CL2S1R6_0001.npz"
        with np.load(CACHE/"outputs"/key) as z, np.load(CACHE/"candidates"/key) as pool, np.load(REPLAY/key) as saved:
            weights = gain_weights()
            raw, ids, xyz = z["B"],z["ids"],pool["xyz"]
            controls = ablate(raw,weights)
            controls.update(simple(raw,weights,xyz,ids))
            r = retract(raw,.5)
            np.testing.assert_array_equal(conserve(raw,redistribute(r,adjust(r),1.)),controls["no_quad"])
            for mode in MODES:
                y = apply(raw,mode,weights=weights,candidates=xyz,indices=ids)
                expected = controls[mode] if mode in controls else saved[mode]
                np.testing.assert_array_equal(y,expected)
            with self.assertRaises(ValueError):
                apply(raw,"adaptive_cross",weights=weights)

    def test_held_outputs(self):
        import torch
        from fluid18_refine.head import FullFrameRefine
        # Match fluid19 and the original replay's CPU reduction order.
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(1)
        weights = gain_weights()
        head = FullFrameRefine()
        head.load_state_dict(torch.load(DEFAULT, map_location="cpu", weights_only=True)["head"])
        captured = []
        hook = head.gates.register_forward_hook(lambda mod, args, out: captured.append(out.detach()))
        self.addCleanup(hook.remove)
        for key in ("F0006CL2S1R6_0001", "F0019CL3S1R1_0013"):
            name = key+".npz"
            with np.load(CACHE/"outputs"/name) as z, np.load(CACHE/"candidates"/name) as pool, np.load(REPLAY/name) as old:
                raw, ids, xyz = z["B"],z["ids"],pool["xyz"]
                gains,step,ad = describe(raw,weights,xyz,ids)
                with torch.inference_mode():
                    orig = head(torch.from_numpy(raw)).numpy()
                np.testing.assert_array_equal(orig,z["head20"])
                target = 1+.5*captured[-1][:,3:].tanh().numpy()
                np.testing.assert_allclose(gains,target,atol=5e-7,rtol=0)
                np.testing.assert_array_equal(cross(orig,step),z["head20_free"])
                np.testing.assert_array_equal(old["manual"],adjust_surface(raw,fraction=.5))
                np.testing.assert_array_equal(conserve(raw,orig),old["head_safe"])
                np.testing.assert_array_equal(refine(raw,weights,boundary="half"),old["half_local"])
                for mode in ("half","adaptive"):
                    a = refine(raw,weights,boundary=mode,candidates=xyz,indices=ids)
                    np.testing.assert_array_equal(a,old[mode+"_cross"])
                lo = np.minimum(raw,retract(raw,.5))
                hi = np.maximum(raw,retract(raw,.5))
                self.assertTrue(((lo-1e-7<=ad)&(ad<=hi+1e-7)).all())


if __name__=="__main__":
    unittest.main()
