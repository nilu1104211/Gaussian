"""Training draws, paired evaluation noise and model settings."""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from fluid24_server import common

# Native batch and seed from fluid19, fluid22_pair, fluid23_pair and fluid25_ligapu.
MODELS = {"PU-CRN": (64, 42), "PSCU": (16, 5), "PointPAD": (32, 21),
          "Grad-PU": (32, 21), "ANCF-Net": (32, 21), "RepKPU": (32, 21),
          "SPU-IMR": (8, 2024), "LGSur-Net": (32, 42), "LiGAPU": (20, 21)}
DOMAINS = {"fluid": (6247, 810, 732), "weld": (650, 81, 82)}
FULL = {"PSCU", "SPU-IMR"}
LEVELS = {"clean": 0., "n010": .01, "n020": .02}
MIX = (8, 1, 1)


def settings(domain, name, check=False, local=False):
    batch, initial = MODELS[name]
    n = DOMAINS[domain][0]
    frames = name in FULL
    factor = 1 if frames else {"fluid": 12, "weld": 8}[domain]
    if local and not check:
        raise ValueError("Local caches are for checks only")
    if local:
        batch = 4
    draws = 10 * math.ceil((2 * batch if check else n * factor) / 10)
    return dict(protocol="fluid26-noise9-v1", domain=domain, model=name, check=check,
                local=local, batch=batch, seed=initial, train_seed=common.SEED + 1,
                epochs=100, interval=5, draws=draws, steps=math.ceil(draws / batch),
                scale=4, full_frame=frames, mix=list(MIX), sigma=list(LEVELS.values()),
                inference_step={"Grad-PU": 153, "ANCF-Net": 500, "LiGAPU": 500}.get(name))


def schedule(n, cfg, number):
    ids, sigmas = zip(*common.batches(n, cfg["draws"] // 10, number))
    ids, sigmas = np.concatenate(ids), np.concatenate(sigmas)
    for i in range(0, len(ids), cfg["batch"]):
        yield ids[i:i + cfg["batch"]], sigmas[i:i + cfg["batch"]]


def train_pair(data, name, ids, sigma, generator):
    # All x have unit clean full-frame radius. Each repeat gets a fresh draw.
    if name not in FULL:
        return common.patch(data, ids, sigma, generator)
    obs = common.noisy(data.x[ids], sigma, generator)
    if name == "SPU-IMR":
        lo, hi = obs.amin(1, keepdim=True), obs.amax(1, keepdim=True)
        return (obs - (lo + hi) * .5) / (hi - lo).amax(2, keepdim=True), None
    return obs, data.y[ids]


def inputs(domain, key, x, split):
    if split not in ("test", "val"):
        raise ValueError(split)
    frame = ("new_" if domain == "weld" and key.isdigit() else "") + key
    prefix = "Phys23-Noise-v1" if split == "test" else "Fluid26-Noise8-val-v1"
    token = f"{prefix}/{domain}/{frame}".encode()
    radius = np.linalg.norm(x.astype("f8") - x.mean(0, dtype="f8"), axis=1).max()
    z = np.random.default_rng(int(hashlib.sha256(token).hexdigest()[:16], 16)).standard_normal(x.shape)
    return {label: (x + sigma * radius * z).astype("f4") for label, sigma in LEVELS.items()}


def average(domain, groups, values):
    scores = np.asarray(values, dtype="f8")
    if len(scores) != len(groups) or not len(groups) or not np.isfinite(scores).all():
        raise ValueError("Invalid or missing scores")
    if domain == "fluid":
        groups = np.asarray(groups)
        scores = np.stack([scores[groups == g].mean(0) for g in np.unique(groups)])
    return scores.mean(0)


def frame_seed(domain, key, group):
    from compare.phys_liquid.fluid_test_common import sample_seed
    return sample_seed(group if domain == "fluid" else "weld_new", int(key.rsplit("_", 1)[-1]))
