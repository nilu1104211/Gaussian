"""LiGAPU training and input-only 4x inference in a dedicated worker process."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch

from .prepare import model_args, prepare


class Adapter:
    def __init__(self, folder, batch, epochs):
        runtime = prepare(folder, local_deps=sys.platform == "win32")
        import torch_cluster
        import torch_geometric
        import torch_scatter
        import torch_sparse
        from models.ligapu import LiGAPU
        from models.pointops.functions.pointops import pointops_cuda
        from models import utils
        from dataset import utils as aug
        # 'test' is also a Python package on some Linux distributions.
        spec = importlib.util.spec_from_file_location("_ligapu_inference", runtime / "test.py")
        inference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(inference)
        for name in ("models.ligapu", "models.FeatureExtractor", "models.CSARegressor",
                     "models.utils", "dataset.utils", "args.pu1k_args"):
            Path(sys.modules[name].__file__).resolve().relative_to(runtime.resolve())
        self.args = model_args()
        self.args.batch_size = batch
        self.args.epochs = epochs
        self.args.seed = int(self.args.seed)
        self.version = {m.__name__:str(m.__version__) for m in
                        (torch, torch_cluster, torch_geometric, torch_scatter, torch_sparse)}
        self.binary = Path(pointops_cuda.__file__)
        self.Model, self.utils, self.aug = LiGAPU, utils, aug
        self.upsample = inference.pcd_upsample
        print("PointOps", self.binary, "versions", self.version, flush=True)

    def build(self):
        return self.Model(self.args).cuda()

    def optim(self, net):
        return torch.optim.Adam(net.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)

    def loss(self, net, x, y):
        # x and y are independent, input-normalized numpy arrays from the training split.
        for i in range(len(x)):
            a, b = self.aug.rotate_point_cloud_and_gt(x[i], y[i])
            x[i], y[i], _ = self.aug.random_scale_point_cloud_and_gt(a, b, scale_low=.8, scale_high=1.2)
        obs, target = (torch.from_numpy(a).transpose(1, 2).contiguous().cuda() for a in (x, y))
        mid = self.utils.midpoint_interpolate(self.args, obs)
        query = self.utils.get_query_points(mid, self.args)
        pred = net(mid, query)
        if pred.shape != (len(x), 1, 1024):
            raise ValueError(f"Invalid distance field: {pred.shape}")
        return self.utils.local_geometric_integrity_loss(self.args, pred, query, target)

    def predict_with_stats(self, net, obs, frame_seed):
        if net.training or obs.shape != (2048, 3):
            raise ValueError("Expected one 2048-point frame in eval mode")
        # Upstream pcd_update freezes parameters in-place, but takes gradients
        # on query positions. Restore flags even on an interrupted validation.
        flags = [(p, p.requires_grad) for p in net.parameters()]
        try:
            with torch.enable_grad():
                y = self.upsample(self.args, net, obs.detach().T.contiguous()[None])
        finally:
            for p, flag in flags:
                p.requires_grad_(flag)
        if y.shape != (1, 3, 8192):
            raise ValueError(f"Invalid 4x inference shape: {y.shape}")
        return y[0].detach().T.contiguous(), dict(passes=1, iterations=self.args.num_iterations)
