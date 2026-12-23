"""Opt-in inference for one anchored B frame. Never overwrites the input or old runs."""
import argparse
from pathlib import Path
import numpy as np
from .refine import (DEFAULT, N, adjust, _project, conserve, cross, describe,
                     gain_weights, retract, surface, validate)
from .simple import SIMPLE, simple

MODES = ("manual_safe", "no_half", "no_quad", "normal_gain", "tangent_gain",
         "half_local", "half_cross", "adaptive_local", "adaptive_cross") + SIMPLE
FIXED = ("manual_safe", "no_half", "no_quad", "t5_cross")


def apply(raw, mode, *, weights=None, candidates=None, indices=None):
    """raw is B before retraction. Supply original patch predictions plus selected
    candidate indices only for modes using cross-patch information.
    """
    validate(raw)
    if mode not in MODES:
        raise ValueError(f"Unknown refinement mode {mode}")
    need_candidates = mode.startswith("adaptive") or mode.endswith("_cross")
    if need_candidates and (candidates is None or indices is None):
        raise ValueError("Cross-patch information requires both candidates and indices")
    if mode in SIMPLE:
        if mode == "t5_cross":
            # Unit gains, no checkpoint required.
            weights = np.zeros((2,10),dtype="f4"), np.zeros(2,dtype="f4")
        elif weights is None:
            weights = gain_weights()
        return simple(raw,weights,candidates if need_candidates else None,
                     indices if need_candidates else None)[mode]
    r = raw if mode == "no_half" or mode.startswith("adaptive") else retract(raw, .5)
    if mode in ("manual_safe", "no_half", "no_quad"):
        t = adjust(r)
        if mode == "no_quad":
            lo,hi = r.min(0),r.max(0)
            lock = ((r==lo)|(r==hi)|(t<lo)|(t>hi)).any(1)
            proposal = np.where(lock[:,None],r,t)
        else:
            proposal = _project(r,t)
    else:
        if weights is None:
            weights = gain_weights()
        g,step,adaptive = describe(raw, weights, candidates if need_candidates else None,
                                   indices if need_candidates else None)
        if mode.startswith("adaptive"):
            r = adaptive
        if mode == "normal_gain":
            g[:,0] = 1
        if mode == "tangent_gain":
            g[:,1] = 1
        proposal = surface(r,g)
        if mode.endswith("_cross"):
            proposal = cross(proposal,step)
    return conserve(raw,proposal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="Pre-retraction B .npy or .npz with B and optional ids")
    parser.add_argument("output",type=Path,help="New .npy file")
    parser.add_argument("--mode",required=True,choices=MODES)
    parser.add_argument("--candidates",type=Path,help="Aligned .npz containing xyz")
    parser.add_argument("--head",type=Path,default=DEFAULT)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npy" or args.output.exists():
        parser.error("Output must be a new .npy path")
    ids = candidates = None
    if args.input.suffix.lower() == ".npz":
        with np.load(args.input,allow_pickle=False) as z:
            raw = z["B"]
            ids = z["ids"] if "ids" in z else None
    else:
        raw = np.load(args.input,allow_pickle=False)
    if args.candidates is not None:
        with np.load(args.candidates,allow_pickle=False) as z:
            candidates = z["xyz"]
    if args.mode == "t5_gain":
        from .features import load_gains
        w = load_gains(args.head)
    else:
        w = None if args.mode in FIXED else gain_weights(args.head)
    out = apply(raw,args.mode,weights=w,candidates=candidates,indices=ids)
    if not np.array_equal(out[:N], raw[:N]):
        raise ValueError("Observation invariant failed")
    with args.output.open("xb") as f:
        np.save(f,out,allow_pickle=False)


if __name__ == "__main__":
    main()
