"""Three complementary controls without quadratic projection. No fitted coefficients."""
from .refine import N, np, adjust, conserve, cross, describe, retract

SIMPLE = ("t5_gain", "t5_cross", "t5_gain_cross")


def redistribute(half, t, gain):
    p = half[N:].astype("f8")
    q = (p+gain*(t[N:]-p)).astype("f4")
    lo,hi = half.min(0),half.max(0)
    lock = ((p==lo)|(p==hi)|(q<lo)|(q>hi)).any(1)
    y = half.copy()
    y[N:] = np.where(lock[:,None],half[N:],q)
    return y


def simple(raw, weights, candidates=None, indices=None):
    """One geometry pass produces the gain-only control and optional patch controls."""
    g,step,_ = describe(raw,weights,candidates,indices)
    half = retract(raw,.5)
    t = adjust(half)
    moved = redistribute(half,t,g[:,:1])
    results = {"t5_gain":conserve(raw,moved)}
    if step is not None:
        fixed = redistribute(half,t,1.)
        results["t5_cross"] = conserve(raw,cross(fixed,step))
        results["t5_gain_cross"] = conserve(raw,cross(moved,step))
    return results
