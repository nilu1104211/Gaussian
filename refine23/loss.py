"""Training-only side labels and joint geometry/direction optimization."""
import numpy as np
import torch
from torch.nn import functional as F

from fluid21.loss import loss_terms
from .head import HOLD, RETRACT, EXPAND


def targets(prep, bounds, tolerance):
    """Convert the signed distance of each face to a label in units of point spacing."""
    y, _, _, face, steps, h = prep
    box = torch.as_tensor(bounds, dtype=torch.float64)
    if (box.shape != (2,3) or not torch.isfinite(box).all() or (box[1] < box[0]).any()
            or not 0 < h.item() < float("inf") or not 0 <= tolerance < 1):
        raise ValueError("Invalid bounds, spacing or hold tolerance")
    # For lower faces, a smaller reference minimum requires outward motion.
    difference = torch.cat((y.amin(0).double()-box[0], box[1]-y.amax(0).double()))/h
    labels = torch.full((6,), HOLD, dtype=torch.long)
    labels[difference < -tolerance] = RETRACT
    labels[difference > tolerance] = EXPAND
    available = torch.bincount(face[steps != 0], minlength=6) > 0
    labels[~available] = -1
    return labels


def balance(rows):
    valid = torch.cat([row["labels"] for row in rows])
    n = torch.bincount(valid[valid>=0], minlength=3)
    if n.sum()==0:
        raise ValueError("No movable boundary coordinates in the training data")
    weights = n.clamp_min(1).float().rsqrt()
    weights *= n.sum()/(weights*n).sum()
    return n.tolist(), weights


def objective(head, row, weights):
    prep, labels = row["prep"], row["labels"]
    scores = head.logits(prep)
    prediction = head.move(prep, head.signed_gain(scores))
    geometric = loss_terms(prediction, row)
    ce = F.cross_entropy(scores, labels, weight=weights, reduction="sum", ignore_index=-1)
    ce = ce / (labels >= 0).sum().clamp_min(1)
    return torch.cat((geometric, ce[None]))


def train_epoch(head, optimizer, rows, pool, cfg, epoch):
    head.train()
    weights = torch.tensor(cfg["class_weights"], dtype=torch.float32)
    def one(i):
        return objective(head, rows[i], weights)

    order = np.random.default_rng(cfg["seed"]+epoch).permutation(len(rows))
    mix = torch.tensor([1., cfg["surface_weight"], cfg["extent_weight"], cfg["direction_weight"]])
    total = np.zeros(4)
    for start in range(0,len(rows),cfg["batch"]):
        ids = order[start:start+cfg["batch"]]
        optimizer.zero_grad(set_to_none=True)
        terms = torch.stack(list(pool.map(one, ids))).mean(0)
        loss = terms @ mix
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite direction objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.classifier.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        total += len(ids)*terms.detach().numpy()
        if (start+len(ids)) % 800 == 0:
            print("epoch", epoch, "train", start+len(ids), "/", len(rows), flush=True)
    return (total/len(rows)).tolist()
