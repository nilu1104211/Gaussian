"""ANCF-Net and PointPAD native objectives on the shared fluid patch dataset.

Keep this separate from training_*.py: the original three-model v2 queue hashes
those files for exact resume, and must remain resumable during this addition.
"""
import importlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrain_adapters import NativeAdapter
from retrain_common import ROOT, stable_seed
from retrain_worker import isolated_rng, seed_all

MODELS = ("ANCF-Net", "PointPAD")


def native_defaults(model, profile):
    if model not in MODELS or profile not in ("pu1k", "pugan"):
        raise ValueError("Unknown extra model/native profile")
    return dict(epochs=100, batch_size=32, model_seed=21, lr=0.001)


class ExtraAdapter(NativeAdapter):
    """Use upstream model/Dataset.__getitem__, Adam groups, loss and scheduler."""

    def __init__(self, config):
        self.config = config
        self.kind, self.dataset = config["model"], config["native_argument_profile"]
        native_defaults(self.kind, self.dataset)
        self.project = ROOT / "n_compare" / f"{self.kind}-main"
        # Fail before the upstream wrappers can silently start a JIT compilation.
        for name in ("pointops_cuda", "chamfer_3D"):
            importlib.import_module(name)
        sys.path.insert(0, str(self.project))
        argv = sys.argv
        try:
            sys.argv = [argv[0]]
            package = "args" if self.kind == "ANCF-Net" else "cfgs.upsampling"
            parser = importlib.import_module(f"{package}.{self.dataset}_args")
            self.args = getattr(parser, f"parse_{self.dataset}_args")()
        finally:
            sys.argv = argv
        vars(self.args).update(seed=config["model_seed"], epochs=config["epochs"],
                              batch_size=config["batch_size"], num_workers=0,
                              h5_file_path=str(Path(config["patch_root"]) / "train.h5"),
                              out_path=config["output"], input_policy="native")
        self.aug = importlib.import_module("dataset.utils")
        self.dataset_class = importlib.import_module("dataset.dataset").PUDataset
        self.utils = importlib.import_module("models.utils")
        self.dataset_adapter = self
        self.backend = "native_pointops_chamfer"
        self.last_prediction, self.query_grad_norm = None, 0.0
        if self.kind == "ANCF-Net":
            self.net = importlib.import_module("models.P2PNet").P2PNet(self.args).cuda()
            self.test_module = importlib.import_module("test")
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.args.lr,
                                               weight_decay=self.args.weight_decay)
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, self.args.lr_decay_step, self.args.gamma)
            self.net.p2p_regressor.mlp_3.register_forward_hook(self._head_probe)
        else:
            self.net = importlib.import_module("models.PointPAD").PointPAD(self.args).cuda()
            deform = [p for n, p in self.net.named_parameters() if "deform" in n]
            other = [p for n, p in self.net.named_parameters() if "deform" not in n]
            self.optimizer = torch.optim.Adam(
                [{"params": other}, {"params": deform, "lr": self.args.lr * .1}],
                lr=self.args.lr, weight_decay=self.args.weight_decay)
            self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 1, 0.05 ** (1 / 150))
        self.health = dict(updates=0, zero_gradient_streak=0)
        self.optimizer.register_step_pre_hook(self._before_step)
        self.optimizer.register_step_post_hook(self._after_step)

    def train_batch(self, batch, step, epoch):
        self.net.train()
        points = batch["input"].cuda().transpose(1, 2).contiguous()
        gt = batch["gt"].cuda().transpose(1, 2).contiguous()
        self.optimizer.zero_grad(set_to_none=True)
        if self.kind == "ANCF-Net":
            interpolated = self.utils.midpoint_interpolate(self.args, points)
            queries = self.utils.get_query_points(interpolated, self.args)
            loss = self.utils.get_p2p_loss(self.args, self.net(interpolated, queries), queries, gt)
            components = {}
        else:
            prediction, regularizer = self.net(points)
            data_loss = self.utils.get_dcd_loss(prediction, gt) * 10
            loss = data_loss if regularizer is None else data_loss + regularizer
            components = dict(dcd_x10=float(data_loss.detach()),
                              regularizer=0.0 if regularizer is None else float(regularizer.detach()))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite native training loss")
        loss.backward()
        self.optimizer.step()
        result = dict(total_loss=float(loss.detach()), **components, **self.health,
                      lr=self.optimizer.param_groups[0]["lr"])
        if self.kind == "ANCF-Net":
            result.update(self.head_health)
        return result

    def epoch_end(self):
        self.scheduler.step()

    def distances(self, first, second):
        return self.utils.chamfer_dist(first, second)

    def predict_patch(self, points):
        training = self.net.training
        flags = [p.requires_grad for p in self.net.parameters()]
        old_truncation = getattr(self.args, "truncate_distance", None)
        try:
            self.net.eval()
            for p in self.net.parameters():
                p.requires_grad_(False)
            points = points.cuda().transpose(1, 2).contiguous()
            if self.kind == "ANCF-Net":
                self.args.truncate_distance = True  # Upstream test CLI default.
                with torch.enable_grad():
                    interpolated = self.utils.midpoint_interpolate(self.args, points)
                    prediction = torch.cat([self.test_module.pcd_update(
                        self.args, self.net, cloud[None]) for cloud in interpolated])
            else:
                with torch.no_grad():
                    prediction = self.net(points)[0]
            prediction = prediction.transpose(1, 2).contiguous()
            if prediction.shape[1:] != (1024, 3) or not torch.isfinite(prediction).all():
                raise ValueError(f"Invalid validation prediction: {prediction.shape}")
            return prediction.detach()
        finally:
            if old_truncation is not None:
                self.args.truncate_distance = old_truncation
            for p, flag in zip(self.net.parameters(), flags):
                p.requires_grad_(flag)
            self.net.train(training)


def gradient_probe(adapter, sample, seed):
    """Check ANCF-Net query gradients without changing training/optimizer/RNG state."""
    if adapter.kind != "ANCF-Net":
        return {}
    training = adapter.net.training
    flags = [p.requires_grad for p in adapter.net.parameters()]
    try:
        adapter.net.eval()
        for p in adapter.net.parameters():
            p.requires_grad_(False)
        with isolated_rng(), torch.enable_grad():
            seed_all(stable_seed(seed, "native-query-probe"))
            points = sample["input"][:2].cuda().transpose(1, 2).contiguous()
            with torch.no_grad():
                interpolated = adapter.utils.midpoint_interpolate(adapter.args, points)
            query = adapter.utils.get_query_points(interpolated, adapter.args).detach().requires_grad_(True)
            distance = adapter.net(interpolated, query)
            gradient, = torch.autograd.grad(distance.sum(), query)
            norm, positive = float(gradient.norm()), float((distance > 0).float().mean())
            if not np.isfinite(norm) or norm <= 0 or positive <= 0:
                raise RuntimeError(f"ANCF-Net distance field inactive: gradient={norm}, positive={positive}")
            return dict(query_gradient_norm=norm, distance_positive_fraction=positive)
    finally:
        for p, flag in zip(adapter.net.parameters(), flags):
            p.requires_grad_(flag)
        adapter.net.train(training)
