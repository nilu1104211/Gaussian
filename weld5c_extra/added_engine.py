"""Scheme C adapters for the two native Phys-Liquid models. One process per model."""
from contextlib import redirect_stdout
import importlib
import io
import sys

import numpy as np
import torch


class _WeightedCost(torch.autograd.Function):
    """PU-GAT's native EMD treats the soft assignment as fixed during backprop."""

    @staticmethod
    def forward(ctx, pred, target, weight, ops):
        # emd_kernel.cu indexes match[b, target_index, prediction_index].
        # As for the other scheme C models, zero-weight sites may inform matching
        # but their transport edges carry no position error or direct gradient.
        match = ops.approxmatch_forward(pred, target)
        if match.shape != (len(pred), target.shape[1], pred.shape[1]):
            raise ValueError("Unexpected PU-GAT transport matrix")
        match.mul_(weight.unsqueeze(2))
        ctx.ops = ops
        ctx.save_for_backward(pred, target, match)
        return ops.matchcost_forward(pred, target, match)

    @staticmethod
    def backward(ctx, grad):
        pred, target, match = ctx.saved_tensors
        dx, _ = ctx.ops.matchcost_backward(grad.contiguous(), pred, target, match)
        return dx, None, None, None


def gat_emd(pred, target, weight, ops):
    # Native EMD sums the transport cost within a patch and averages over B.
    # Keep this scale while normalizing confidence across both training streams.
    cost = _WeightedCost.apply(pred.contiguous(), target.contiguous(), weight, ops)
    return cost.mean() / weight.mean().clamp_min(1e-8)


def dt_emd(pred, target, weight, emd):
    # PU-DT's auction operator returns squared cost and a target index per query.
    dist, ids = emd(pred.contiguous(), target.contiguous(), 1.0, 512)
    if not ((ids >= 0) & (ids < target.size(1))).all():
        raise ValueError("Invalid PU-DT EMD assignment")
    confidence = weight.gather(1, ids.long())
    # At an exact match choose the zero subgradient of Euclidean distance.
    zero = dist == 0
    norm = dist.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)
    return (confidence * norm).sum() / confidence.sum().clamp_min(1e-8)


def _step(loss, net, optimizer):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite PU-GAT / PU-DT loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
    optimizer.step()


def adversarial(adapter, output, target, weight):
    # D scores entire patches, not individual points. Only the raw stereo half
    # is fully trusted. Compare matched real/fake subsets for both D and G, so
    # estimated and excluded surface positions never serve as real examples.
    trusted = (weight == 1).all(dim=1)
    if not trusted.any():
        raise ValueError("PU-GAT requires a balanced batch with raw stereo patches")
    fake = output[trusted].contiguous()
    real = target[trusted].transpose(1, 2).contiguous()
    d, opt, loss = adapter.discriminator, adapter.optimizer_d, adapter.loss_fn
    d.train()
    opt.zero_grad(set_to_none=True)
    _step(loss.get_discriminator_loss_single(d(fake.detach()), label=False), d, opt)
    # The fluid implementation deliberately keeps fake gradients for step two.
    _step(loss.get_discriminator_loss_single(d(real), label=True), d, opt)
    return loss.get_generator_loss(d(fake))


class AddedEngine:
    def __init__(self, cfg, data, dest):
        import engines

        self.name = cfg["model"]
        if self.name not in ("PU-GAT", "PU-DT"):
            raise ValueError(self.name)
        engines.setup("PSCU")
        # engines.setup('PSCU') adds the shared runtime first. Load these aliases
        # before AddedAdapter prepends a conflicting upstream pointnet2 tree.
        gat = self.name == "PU-GAT"
        self.ops = importlib.import_module(
            "pointnet2.pointnet2_utils" if gat else "pointnet2_ops.pointnet2_utils"
        )
        importlib.import_module("knn_cuda")
        # On Linux the PSCU Chamfer fallback may also bind PUFM's 128-thread
        # auction kernel as "emd". PU-DT must load its own compiled extension.
        if not gat and getattr(sys.modules.get("emd"), "__name__", "").startswith("pufm_emd"):
            del sys.modules["emd"]
        self.emd_ops = importlib.import_module("emd_cuda" if gat else "emd")
        from added_models import AddedAdapter

        # Native architecture, initializer, Adam, loss modules and schedules.
        # The common WeldTrain batch already supplies normalized, rotated pairs.
        self.adapter = AddedAdapter(dict(cfg, gat_use_gan=True))
        self.net = self.adapter.net
        self.optimizer = self.adapter.optimizer
        if not gat:
            from utils import pc_util

            self.pc_util = pc_util
            args = self.adapter.args
            if not args.use_emd or args.use_hd or args.use_repulse or args.use_uniform:
                raise ValueError("Unexpected PU-DT loss configuration")

    def epoch_start(self, epoch):
        self.net.train()
        self.adapter.epoch_start(epoch)

    def epoch_end(self):
        self.adapter.epoch_end()

    def update(self, batch, step, epoch):
        self.net.train()
        device = next(self.net.parameters()).device
        x, gt, w = (batch[k].to(device).contiguous() for k in ("input", "gt", "weight"))
        if x.shape != (len(gt), 256, 3) or gt.shape != (len(x), 1024, 3) or w.shape != gt.shape[:2]:
            raise ValueError("Expected scheme C 256-to-1024 training batch")
        self.optimizer.zero_grad(set_to_none=True)
        a = self.adapter
        with redirect_stdout(io.StringIO()):  # Native PU-DT prints per forward.
            output = self.net(x.transpose(1, 2).contiguous())
        if self.name == "PU-GAT":
            p = a.native_args
            pred = output.transpose(1, 2).contiguous()
            repulsion = a.loss_fn.get_repulsion_loss(pred)
            uniform = a.loss_fn.get_uniform_loss(pred)
            fidelity = gat_emd(pred, gt, w, self.emd_ops)
            gan = adversarial(a, output, gt, w)
            loss = (p["emd_w"] * fidelity + p["repulsion_w"] * repulsion
                    + p["uniform_w"] * uniform + p["gan_w"] * gan)
        else:
            coarse, refined = (dt_emd(y.transpose(1, 2), gt, w, a.loss_fn.emd) for y in output)
            gamma = a.adjust_gamma(a.args.fidelity_feq, epoch - 1)
            loss = a.args.fidelity_w * (coarse + gamma * refined)
            if a.args.use_l2:
                loss = loss + a.loss_fn.get_l2_regular_loss(self.net, a.args.regular_w)
        _step(loss, self.net, self.optimizer)
        return loss.detach().item()

    def _predict_dt(self, x, device):
        # Same 24 seed patches, paired neighbors and shared transforms as
        # compare/phys_liquid/infer_added.py. Keep native one-patch forward order.
        args, pc = self.adapter.args, self.pc_util
        normalized, center, scale = pc.normalize_point_cloud(x)
        points = torch.from_numpy(normalized).to(device)[None]
        fps = self.ops.furthest_point_sample
        ids = fps(points, int(len(x) * args.patch_num_ratio / args.num_point))
        seeds = points[0, ids[0].long()].cpu().numpy()
        order = np.argsort(np.sum((seeds[None] - seeds[:, None]) ** 2, axis=-1))
        patches = pc.extract_knn_patch(seeds, normalized, args.num_point)
        pairs = []
        for i in range(len(seeds)):
            j = i if args.use_big_patch else pc.find_best_neighbor(patches, order[i, 1:4], i)
            pairs.extend((patches[i], patches[j]))
        inputs, centers, scales = pc.normalize_inputs(np.stack(pairs))
        centers = centers.repeat_interleave(2, dim=0).to(device)
        scales = scales.repeat_interleave(2, dim=0).to(device)
        predictions = []
        with redirect_stdout(io.StringIO()):
            for i, block in enumerate(inputs.to(device)):
                y = self.net(block.T.contiguous()[None])[1].transpose(1, 2)
                predictions.append(y * scales[i] + centers[i])
        candidates = torch.cat(predictions).reshape(1, -1, 3)
        candidates = candidates * torch.from_numpy(scale).to(device) + torch.from_numpy(center).to(device)
        idx = fps(candidates.contiguous(), 8192)
        return candidates[0, idx[0].long()]

    @torch.no_grad()
    def predict(self, x):
        self.net.eval()
        if x.shape != (2048, 3) or x.dtype != np.float32:
            raise ValueError("Expected float32 input of shape (2048,3)")
        device = next(self.net.parameters()).device
        if self.name == "PU-DT":
            y = self._predict_dt(x, device)
        else:
            y = self.net(torch.from_numpy(x).to(device).T.contiguous()[None])[0].T
        y = y.contiguous().cpu().numpy()
        if y.shape != (8192, 3) or not np.isfinite(y).all():
            raise ValueError(f"Invalid {self.name} full-frame prediction")
        return y.astype("f4", copy=False)

    def state(self):
        return dict(model=self.net.state_dict(), optimizer=self.optimizer.state_dict(),
                    extra=self.adapter.extra_state(), health=dict(self.adapter.health))

    def restore(self, state):
        self.net.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.adapter.load_extra_state(state["extra"])
        self.adapter.health = dict(state["health"])
