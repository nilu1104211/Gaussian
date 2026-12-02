"""Original three model architectures, native losses and augmentation profiles."""
import importlib
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_training_adapter import PublisherAdapter


class FluidAdapter(PublisherAdapter):
    """Use the exact historical native adapter; change only its data source."""

    def __init__(self, config):
        reference = dict(config, model=config["native_model"],
                         dataset=config["native_argument_profile"],
                         data=dict(training_h5=str(Path(config["patch_root"]) / "train.h5")))
        super().__init__(reference)
        self.config = config
        self.public_name = config["model"]
        self.dataset_adapter = self
        self.backend = "historical_native"
        if self.kind == "E0":
            self.pointnet_ops = importlib.import_module("network.point_ops")
            self.loss_module = importlib.import_module("network.model_loss")
            self.backend = ("historical_pointnet2" if self.pointnet_ops._cuda_ops is not None
                            else "historical_torch_reference")

    def distances(self, first, second):
        if self.kind == "E0":
            forward, forward_ids, backward, backward_ids = self.loss_module.nndistance(first, second)
            return forward, backward, forward_ids, backward_ids
        return self.utils.chamfer_dist(first, second)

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
        native = adapter.distances(x, y)[:2]
        actual = .5 * sum(value.mean() for value in native)
        distance = (x[:, :, None] - y[:, None]).square().sum(-1)
        expected = .5 * (distance.min(2).values.mean() + distance.min(1).values.mean())
        first = torch.autograd.grad(actual, (x, y), retain_graph=True)
        second = torch.autograd.grad(expected, (x, y))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
        if adapter.kind == "E0":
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
