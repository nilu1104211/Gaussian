"""Only the selected model is imported in each fresh worker."""
from __future__ import annotations

import importlib
import sys

import numpy as np
import torch

from fluid19.baselines19 import Baseline, _runtime
from fluid24_server import common


class Engine(Baseline):
    # Reuse the original forward, optimizer and evaluation adapters, without
    # opening their static HDF5 dataset or their PU-CRN compatibility loader.
    def __init__(self, cfg, folder, cache):
        if not torch.cuda.is_available():
            raise RuntimeError("All comparison models require CUDA")
        torch.cuda.init()
        self.cfg = cfg
        self.name = name = cfg["model"]
        self.adapter = self.scheduler = self.api = None
        self.health = {}
        self.author_build = None
        self.ligapu = None
        common.seed(cfg["seed"])
        if name == "PU-CRN":
            from .author import load
            self.native, self.author_build = load(cache)
            args = self.native.args
            args.batch_size = cfg["batch"]
            self.net = self.native.CRNet(args.up_ratio).cuda()
            self.model = self.native.Model(self.net, "train", args)
            self.optimizer, self.scheduler = self.model.optimizer, self.model.lr_scheduler
        elif name == "SPU-IMR":
            from fluid22_pair import spu
            self.api = spu
            self.net = spu.build()
            self.optimizer, self.scheduler = spu.optim(self.net, cfg["epochs"])
        elif name == "LGSur-Net":
            from fluid23_pair import lg
            self.api = lg
            self.net = lg.build()
            self.optimizer = lg.optim(self.net)
        elif name == "LiGAPU":
            from fluid25_ligapu.adapter import Adapter
            from fluid25_ligapu.prepare import SOURCE, FILES
            torch.set_num_threads(1)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            # Keep the same published model, query loss and inference as Fluid25.
            # A fresh model is built without loading the old clean-run checkpoint.
            self.api = Adapter(folder / ".ligapu", cfg["batch"], cfg["epochs"])
            a = self.api.args
            if (a.seed, a.up_rate, a.num_points, a.test_step_size, a.num_iterations) != (
                    cfg["seed"], cfg["scale"], 256, cfg["inference_step"], 10):
                raise ValueError("LiGAPU upstream defaults changed")
            self.ligapu = dict(sources={f: common.digest(SOURCE / f) for f in FILES},
                               versions=self.api.version, pointops=str(self.api.binary),
                               pointops_sha256=common.digest(self.api.binary),
                               lr=a.lr, weight_decay=a.weight_decay, lr_step=a.lr_decay_step,
                               gamma=a.gamma, iterations=a.num_iterations, local_sigma=a.local_sigma,
                               k=a.k, loss="local_geometric_integrity_loss")
            common.seed(cfg["seed"])
            self.net = self.api.build()
            self.optimizer = self.api.optim(self.net)
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=a.lr_decay_step, gamma=a.gamma)
        else:
            options = dict(model=name, native_model=name, seed=cfg["seed"], model_seed=cfg["seed"],
                           batch_size=cfg["batch"], epochs=cfg["epochs"], native_argument_profile="pu1k",
                           patch_root=str(folder), output=str(folder))
            with _runtime(name):
                if name == "PSCU":
                    from added_models import AddedAdapter
                    self.adapter = AddedAdapter(options)
                elif name in ("PointPAD", "ANCF-Net"):
                    from extra_models import ExtraAdapter
                    self.adapter = ExtraAdapter(options)
                    if name == "PointPAD":
                        self.adapter.test_module = importlib.import_module("test")
                else:
                    from training_model import FluidAdapter
                    self.adapter = FluidAdapter(options)
                if name != "PSCU":
                    self.scheduler = self.adapter.scheduler
                    if self.adapter.args.use_random_input:
                        raise ValueError("Unexpected random resampling of noisy inputs")
                self.net, self.optimizer = self.adapter.net, self.adapter.optimizer
                self.health = self.adapter.health
        self.net.train()

    def _native_batch(self, obs, clean):
        if self.name == "PU-CRN":
            matrices = np.tile(np.eye(3, dtype="f4"), (len(obs), 1, 1))
            self.native.pc_utils.rotate_point_cloud_and_gt(matrices)
            rot = torch.from_numpy(matrices)
            return (obs.bmm(rot).transpose(1, 2).contiguous(),
                    clean.bmm(rot).transpose(1, 2).contiguous(), torch.ones(len(obs)))
        if self.name == "PSCU":
            return torch.utils.data.default_collate(
                [self.adapter.train_item(x, y) for x, y in zip(obs.numpy(), clean.numpy())])
        # Use upstream __getitem__ on the current paired patches so rotations,
        # scale and radius remain native. The PU1K profile has no input jitter.
        cls = self.adapter.dataset_class
        data = cls.__new__(cls)
        data.args, data.augment = self.adapter.args, True
        data.input_data, data.gt_data = obs.numpy(), clean.numpy()
        data.radius_data = np.ones((len(obs), 1), dtype="f4")
        return torch.utils.data.default_collate([data[i] for i in range(len(obs))])

    def update(self, obs, clean, step, epoch):
        if self.api is None:
            return float(super().step(self._native_batch(obs, clean), step, epoch))
        if self.name == "LGSur-Net":
            progress = step / (self.cfg["steps"] * self.cfg["epochs"])
            if self.cfg["check"]:
                progress = .01 + .005 * step
            for group in self.optimizer.param_groups:
                group["lr"] = self.api.lr_at(progress)
        self.optimizer.zero_grad(set_to_none=True)
        if self.name == "LiGAPU":
            # Adapter.loss applies the original paired rotations and scales in place.
            loss = self.api.loss(self.net, obs.numpy().copy(), clean.numpy().copy())
        else:
            loss = self.api.loss(self.net, obs.cuda(), None if clean is None else clean.cuda())
        if loss.ndim or not torch.isfinite(loss):
            raise FloatingPointError("Bad training objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), float("inf"), error_if_nonfinite=True)
        self.optimizer.step()
        return float(loss.detach())

    def finish(self, epoch):
        if self.name == "SPU-IMR":
            self.scheduler.step(epoch)
        elif self.name == "LiGAPU":
            self.scheduler.step()
        else:
            super().finish_epoch()

    def _distance_prediction(self, x):
        args = self.adapter.args
        step = args.test_step_size
        try:
            args.test_step_size = self.cfg["inference_step"]
            return super()._distance_prediction(x)
        finally:
            args.test_step_size = step

    @torch.no_grad()
    def infer(self, x, seed):
        common.seed(seed)
        self.net.eval()
        if self.api is None:
            pred = super().predict(x)
        else:
            if self.name == "SPU-IMR":
                lo, hi = x.min(0), x.max(0)
                center, scale = (lo + hi) * .5, (hi - lo).max()
            else:
                center = x.mean(0, dtype="f8")
                scale = np.linalg.norm(x - center, axis=1).max()
            obs = torch.as_tensor((x - center) / scale, dtype=torch.float32, device="cuda")
            pred, _ = self.api.predict_with_stats(self.net, obs, seed)
            pred = pred.cpu().numpy() * scale + center
        pred = np.ascontiguousarray(pred, dtype="f4")
        if pred.shape != (8192, 3) or not np.isfinite(pred).all():
            raise ValueError(f"Invalid {self.name} output {pred.shape}")
        return pred

    def state(self):
        return dict(net=self.net.state_dict(), optimizer=self.optimizer.state_dict(),
                    scheduler=self.scheduler.state_dict() if self.scheduler is not None else None,
                    extra=self.extra())

    def restore(self, state):
        self.net.load_state_dict(state["net"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.prepare(None, state["extra"])

    def provenance(self):
        extensions = {k: str(sys.modules[k].__file__) for k in
                      ("pointnet2_ops._ext", "losses", "pointops_cuda", "chamfer_3D", "_emd_ext._emd")
                      if k in sys.modules and getattr(sys.modules[k], "__file__", None)}
        return dict(model=self.name, author_build=self.author_build, extensions=extensions, ligapu=self.ligapu,
                    python=sys.executable, torch=str(torch.__version__), cuda=torch.version.cuda,
                    device=torch.cuda.get_device_name())
