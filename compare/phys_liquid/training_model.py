"""Original three model architectures, native losses and augmentation profiles."""
import importlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrain_adapters import NativeAdapter
from retrain_common import ROOT


def pointnet_backend(pointops):
    """Reuse the installed CUDA operators when PointNet++ is not installed."""
    try:
        from pointnet2_ops import pointnet2_utils
        return pointnet2_utils, "pointnet2_ops"
    except ModuleNotFoundError as exc:
        if exc.name not in ("pointnet2_ops", "pointnet2_ops._ext"):
            raise
    utilities = ModuleType("pointnet2_ops.pointnet2_utils")
    utilities.furthest_point_sample = pointops.furthestsampling
    utilities.gather_operation = pointops.gathering
    utilities.grouping_operation = pointops.grouping
    package = ModuleType("pointnet2_ops")
    package.__path__ = []
    package.pointnet2_utils = utilities
    sys.modules["pointnet2_ops"] = package
    sys.modules["pointnet2_ops.pointnet2_utils"] = utilities
    return utilities, "existing_pointops_cuda"


class FluidAdapter(NativeAdapter):
    def __init__(self, config):
        self.backend = "native"
        if config["model"] != "PU-CRN":
            # The upstream argument modules are named pu1k/pugan. This profile
            # selects their former hyperparameters; all data paths are fluid paths.
            native_config = dict(config, dataset="pu1k")
            super().__init__(native_config)
            self.config = config
            self.dataset_class = importlib.import_module("dataset.dataset").PUDataset
            self.dataset_adapter = self
            return
        self.config, self.kind, self.dataset = config, "PU-CRN", "phys_liquid"
        self.last_prediction, self.query_grad_norm = None, 0.0
        sys.argv = [sys.argv[0]]
        # This project supplies the same Chamfer/pointops extensions already used
        # by the other two models, avoiding a second legacy loss-extension build.
        sys.path.insert(0, str(ROOT / "compare/Grad-PU-main"))
        self.utils = importlib.import_module("models.utils")
        ops, self.backend = pointnet_backend(self.utils.pointops)
        self.pointnet_ops = ops
        self.project = ROOT / "baseline/3DVision-main/PointUpsampling/PUCRN"
        sys.path.insert(0, str(self.project))
        from network.PUCRN import CRNet
        self.net = CRNet(up_ratio=4).cuda()
        self.args = SimpleNamespace(lr_init=.001, decay_iter=config["decay_iter"],
                                    jitter=False, jitter_sigma=.005, jitter_max=.01)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=.001, betas=(.9, .999))
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=.7)
        self.health = dict(updates=0, zero_gradient_streak=0)
        self.optimizer.register_step_pre_hook(self._before_step)
        self.optimizer.register_step_post_hook(self._after_step)
        spec = importlib.util.spec_from_file_location("fluid_pucrn_data", self.project / "data.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.dataset_adapter = SimpleNamespace(kind="E0", args=self.args, dataset_class=module.H5Dataset)

    def train_batch(self, batch, step, epoch):
        if self.kind != "PU-CRN":
            return super().train_batch(batch, step, epoch)
        self.net.train()
        self.optimizer.zero_grad(set_to_none=True)
        points = batch["input"].cuda().transpose(1, 2).contiguous()
        target = batch["gt"].cuda().contiguous()
        predictions, _ = self.net(points, gt=target.transpose(1, 2).contiguous())
        indices = self.pointnet_ops.furthest_point_sample(target, predictions[0].shape[1])
        coarse_gt = self.pointnet_ops.gather_operation(
            target.transpose(1, 2).contiguous(), indices).transpose(1, 2).contiguous()
        losses = []
        for prediction, gt in zip(predictions, (coarse_gt, target, target)):
            forward, backward, _, _ = self.utils.chamfer_dist(prediction.contiguous(), gt)
            # Original PU-CRN ChamferLoss uses one half of each directed mean.
            losses.append(.5 * forward.mean() + .5 * backward.mean())
        loss = sum(losses)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite PU-CRN loss")
        loss.backward()
        self.optimizer.step()
        if step and step % self.config["decay_iter"] == 0:
            self.scheduler.step()
        return dict(total_loss=float(loss), cd_1=float(losses[0]), cd_2=float(losses[1]),
                    cd_3=float(losses[2]), lr=self.optimizer.param_groups[0]["lr"], **self.health)

    def predict_patch(self, points):
        """Validation with frozen weights; Grad-PU still differentiates queries."""
        training = self.net.training
        flags = [parameter.requires_grad for parameter in self.net.parameters()]
        old_truncation = getattr(self.args, "truncate_distance", None)
        try:
            self.net.eval()
            for parameter in self.net.parameters():
                parameter.requires_grad_(False)
            points = points.cuda().transpose(1, 2).contiguous()
            if self.kind == "Grad-PU":
                self.args.truncate_distance = True
                with torch.enable_grad():
                    interpolated = self.utils.midpoint_interpolate(self.args, points)
                    # The official patch-extraction/merge routine accepts one
                    # cloud at a time and merges its patch dimension internally.
                    prediction = torch.cat([self.test_module.pcd_update(
                        self.args, self.net, cloud[None]) for cloud in interpolated], dim=0)
            else:
                with torch.no_grad():
                    prediction = self.net(points)
                    if self.kind == "RepKPU":
                        prediction = prediction[0]
            if prediction.shape[1] == 3:
                prediction = prediction.transpose(1, 2)
            if prediction.shape[1:] != (1024, 3) or not torch.isfinite(prediction).all():
                raise ValueError(f"Invalid validation prediction: {prediction.shape}")
            return prediction.detach().contiguous()
        finally:
            if old_truncation is not None:
                self.args.truncate_distance = old_truncation
            for parameter, flag in zip(self.net.parameters(), flags):
                parameter.requires_grad_(flag)
            self.net.train(training)


def cuda_operator_probe(adapter):
    """Check the reused distance values/gradients and grouping operations."""
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(71)
        x = torch.rand(2, 40, 3, device="cuda", requires_grad=True)
        y = torch.rand(2, 60, 3, device="cuda", requires_grad=True)
        native = adapter.utils.chamfer_dist(x, y)[:2]
        actual = .5 * sum(value.mean() for value in native)
        distance = (x[:, :, None] - y[:, None]).square().sum(-1)
        expected = .5 * (distance.min(2).values.mean() + distance.min(1).values.mean())
        first = torch.autograd.grad(actual, (x, y), retain_graph=True)
        second = torch.autograd.grad(expected, (x, y))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
        if adapter.kind == "PU-CRN":
            ops = adapter.pointnet_ops
            xyz = x.detach().contiguous()
            ids = ops.furthest_point_sample(xyz, 10)
            reference = []
            for cloud in xyz:
                distances = torch.full((len(cloud),), 1e10, device="cuda")
                selected, chosen = [], 0
                for _ in range(10):
                    selected.append(chosen)
                    distances = torch.minimum(distances, (cloud - cloud[chosen]).square().sum(-1))
                    chosen = int(distances.argmax())
                reference.append(selected)
            torch.testing.assert_close(ids.long(), torch.tensor(reference, device="cuda"))
            features = torch.rand(2, 5, 40, device="cuda", requires_grad=True)
            neighbors = torch.arange(24, device="cuda", dtype=torch.int32).reshape(1, 6, 4).repeat(2, 1, 1)
            grouped = ops.grouping_operation(features, neighbors)
            index = neighbors.long()[:, None].expand(-1, 5, -1, -1)
            reference_group = torch.gather(features[:, :, None].expand(-1, -1, 6, -1), 3, index)
            torch.testing.assert_close(grouped, reference_group)
            gradient, = torch.autograd.grad(grouped.sum(), features, retain_graph=True)
            reference_gradient, = torch.autograd.grad(reference_group.sum(), features)
            torch.testing.assert_close(gradient, reference_gradient)
    return dict(distance_values=True, distance_gradients=True, backend=adapter.backend)
