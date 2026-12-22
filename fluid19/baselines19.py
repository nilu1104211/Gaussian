"""One upstream network per process. Use only the training frames or training patches."""
from __future__ import annotations

import copy
import importlib
import importlib.util
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .common import EPOCHS, MODELS, ROOT
from .data19 import read_frames


_ADDED = ("PSCU", "PU-GAT")
_DISTANCE = ("Grad-PU", "ANCF-Net")


@contextmanager
def _runtime(name):
    """Use the installed operator aliases before upstream package names shadow them."""
    argv = sys.argv
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        sys.path.insert(0, str(ROOT / "weld5"))
        from weld5.engines import setup
        if name in _ADDED or name == "PU-CRN":
            setup("PSCU")
        elif name == "PUFM":
            setup("PUFM")
        else:
            setup("PointPAD")  # all four use pointops_cuda and chamfer_3D
        if name in ("PU-CRN", "PSCU", "PU-GAT"):
            _pointnet_ops(gat=name == "PU-GAT")
        if name == "PU-GAT":
            if sys.platform == "win32":
                # Existing Windows build of PU-GAT's earth_movers_distance.
                sys.path.append(str(ROOT / "compare/.physliquid-runtime/weld5c_gat_probe"))
            for mod in ("knn_cuda", "emd_cuda"):
                importlib.import_module(mod)
        yield
    finally:
        sys.argv = argv
        if visible is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible


def _pointnet_ops(gat):
    # Both builds use the same grouping/gather/FPS API, including the CUDA
    # FPS exclusion of points whose squared norm <= 1e-3. Some machines have
    # a separate, interpolation-only "pointnet2" which cannot train PU-GAT.
    preferred, other = ("pointnet2", "pointnet2_ops") if gat else ("pointnet2_ops", "pointnet2")
    for package in (preferred, other):
        try:
            ext = importlib.import_module(package + "._ext")
            if not all(hasattr(ext, k) for k in ("group_points", "gather_points", "furthest_point_sampling")):
                raise ImportError(f"Incomplete PointNet++ extension: {ext.__file__}")
            utils = importlib.import_module(package + ".pointnet2_utils")
        except (ImportError, OSError, RuntimeError) as exc:
            if package == other:
                raise
            print(f"{preferred} unavailable ({exc}), trying {other}", flush=True)
            continue
        if package != preferred:
            sys.modules[preferred] = sys.modules[package]
            sys.modules[preferred + "._ext"] = ext
            sys.modules[preferred + ".pointnet2_utils"] = utils
        print("PointNet++", ext.__file__, flush=True)
        return


@contextmanager
def _crn_imports():
    # Bind the CUDA implementation before importing main, so even an absent
    # or stale binary named "losses" cannot intercept the upstream import.
    # nmdistance.cpp and chamfer_3D have the same order of inputs, distances,
    # indices and gradients. Reduction and autograd stay in network.model_loss.
    chamfer = importlib.import_module("chamfer_3D")
    aliases = {"losses": SimpleNamespace(nmdistance_forward=chamfer.forward,
                                         nmdistance_backward=chamfer.backward)}
    # pc_utils imports these just for optional PLY and coloring functions.
    # The H5/ndarray path only uses its sampling, rotation and normalization.
    if importlib.util.find_spec("matplotlib") is None:
        aliases["matplotlib"] = SimpleNamespace(cm=None)
    if importlib.util.find_spec("plyfile") is None:
        aliases["plyfile"] = SimpleNamespace()
    previous = {key: sys.modules[key] for key in aliases if key in sys.modules}
    try:
        sys.modules.update(aliases)
        yield
    finally:
        for key in aliases:
            sys.modules.pop(key, None)
        sys.modules.update(previous)


class _CRNPatches(Dataset):
    """The upstream rotation writes through a view of the cached GT patch."""

    def __init__(self, native):
        self.native = native

    def __len__(self):
        return len(self.native)

    def __getitem__(self, index):
        # With num_workers=0 an in-place rotation would persist into every later
        # epoch, while the input is resampled from the original unrotated XYZ.
        item = copy.copy(self.native)
        row = slice(index, index + 1)
        item.input_array = self.native.input_array[row].copy()
        item.label_array = {"x4": self.native.label_array["x4"][row].copy()}
        item.data_radius = self.native.data_radius[row].copy()
        return item[0]


class _AddedData(Dataset):
    def __init__(self, adapter, root, patch):
        self.adapter = adapter
        if adapter.kind == "PSCU":
            x, y, _ = read_frames(root, "train")
            center = x.mean(axis=1, keepdims=True)
            radius = np.linalg.norm(x - center, axis=-1).max(axis=1)[:, None, None]
            if not np.isfinite(radius).all() or np.any(radius <= 0):
                raise ValueError("Invalid training frame radius")
            self.x, self.y = (x - center) / radius, (y - center) / radius
        else:
            # PU-GAT's native train_item normalizes both clouds by the GT.
            with h5py.File(patch, "r") as f:
                self.x, self.y = f["poisson_256"][:], f["poisson_1024"][:]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.adapter.train_item(self.x[index], self.y[index])


class Baseline:
    def __init__(self, name, root: Path, patch: Path, device="cuda"):
        if name not in MODELS or name == "B":
            raise ValueError(f"Unknown baseline {name!r}")
        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(f"{name} needs the CUDA point-cloud operators")
        if torch.device(device).index is not None:
            torch.cuda.set_device(device)
        torch.cuda.init()
        self.name = name
        self.scheduler = self.adapter = None
        size, _, seed = MODELS[name]
        patch = Path(patch)
        with _runtime(name):
            if name == "PU-CRN":
                self._crn(patch, size)
            elif name == "PUFM":
                self._pufm(patch)
            else:
                cfg = dict(model=name, native_model=name, seed=seed, model_seed=seed,
                           batch_size=size, epochs=EPOCHS, native_argument_profile="pu1k",
                           patch_root=str(patch.parent), output=str(patch.parent))
                if name in _ADDED:
                    from added_models import AddedAdapter
                    self.adapter = AddedAdapter(dict(cfg, gat_use_gan=True))
                    self.dataset = _AddedData(self.adapter, root, patch)
                    # Both D schedules for PU-GAT and PSCU's nested warmup
                    # scheduler are checkpointed in AddedAdapter.extra_state().
                else:
                    if name in ("ANCF-Net", "PointPAD"):
                        from extra_models import ExtraAdapter
                        self.adapter = ExtraAdapter(cfg)
                        if name == "PointPAD":
                            self.adapter.test_module = importlib.import_module("test")
                    else:
                        from training_model import FluidAdapter
                        self.adapter = FluidAdapter(cfg)
                    self.adapter.args.h5_file_path = str(patch)
                    self.dataset = self.adapter.dataset_class(self.adapter.args)
                    self.scheduler = self.adapter.scheduler
                self.net, self.optimizer = self.adapter.net, self.adapter.optimizer
        if self.adapter is None:
            # Apply the existing finite/zero gradient checks to the two direct
            # upstream optimizers as well. They leave the gradients unchanged.
            from retrain_adapters import NativeAdapter
            self.health = dict(updates=0, zero_gradient_streak=0)
            self.optimizer.register_step_pre_hook(NativeAdapter._before_step.__get__(self))
            self.optimizer.register_step_post_hook(NativeAdapter._after_step.__get__(self))
        else:
            self.health = self.adapter.health

    def _crn(self, patch, size):
        project = ROOT / "baseline/3DVision-main/PointUpsampling/PUCRN"
        sys.path.insert(0, str(project))
        with _crn_imports():
            self.native = main = importlib.import_module("main")
        if Path(main.__file__).resolve() != project / "main.py":
            raise ImportError(f"PU-CRN main module shadowed by {main.__file__}")
        args = main.args
        args.batch_size, args.h5_data = size, str(patch)
        self.net = main.CRNet(args.up_ratio).cuda()
        self.model = main.Model(self.net, "train", args)
        self.optimizer, self.scheduler = self.model.optimizer, self.model.lr_scheduler
        self.dataset = _CRNPatches(main.H5Dataset(args.h5_data, args.num_shape_point, args.num_point,
                                                  batch_size=size, up_ratio=args.up_ratio,
                                                  jitter=args.jitter))

    def _pufm(self, patch):
        sys.path.insert(0, str(ROOT / "n_compare/PUFM-main"))
        import fluid_native as native
        native.cuda_modules(True)
        from emd_assignment.emd_module import emdModule
        from models.diffusion import EMA
        self.native = native
        self.net = native.model_for("pufm_w_attn")
        self.shadow = copy.deepcopy(self.net).eval().requires_grad_(False)
        native.reduce_activation_memory(self.net)
        self.aligner = emdModule()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-4)
        self.scaler = torch.amp.GradScaler("cuda")
        self.ema = EMA(.995)
        self.dataset = native.training_set(patch)

    def prepare(self, loader, state):
        if state is None:
            return
        self.health.update(state["health"])
        if self.name in _ADDED:
            self.adapter.load_extra_state(state["native"])
        elif self.name == "PUFM":
            self.shadow.load_state_dict(state["ema"], strict=True)
            self.ema.step = state["ema_step"]
            self.scaler.load_state_dict(state["scaler"])

    def extra(self):
        state = dict(health=self.health.copy())
        if self.name in _ADDED:
            state["native"] = self.adapter.extra_state()
        elif self.name == "PUFM":
            state.update(ema=self.shadow.state_dict(), ema_step=self.ema.step,
                         scaler=self.scaler.state_dict())
        return state

    def start_epoch(self, epoch):
        if self.name in _ADDED:
            self.adapter.epoch_start(epoch)

    def finish_epoch(self):
        if self.adapter is not None:
            self.adapter.epoch_end()
        # PU-CRN steps its own schedule inside Model.optimize.

    def step(self, batch, step, epoch):
        if self.name == "PU-CRN":
            x, y, radius = batch
            self.model.set_input(x.cuda(), radius.cuda(), label_pc=y.cuda())
            losses, _ = self.model.optimize(step, epoch)
            return float(sum(loss.detach() for loss in losses))
        if self.name == "PUFM":
            loss = self.native.train_step(self.net, self.aligner, self.optimizer, batch, self.scaler)
            self.ema.step_ema(self.shadow, self.net)
            return loss
        if self.name not in _ADDED:
            x, y, radius = batch
            batch = dict(input=x.float(), gt=y.float(), radius=radius.float())
        return self.adapter.train_batch(batch, step, epoch)["total_loss"]

    @torch.inference_mode(False)
    @torch.no_grad()
    def predict(self, x):
        training = self.net.training
        try:
            self.net.eval()
            if self.name == "PU-CRN":
                main = self.native
                points, center, radius = main.pc_utils.normalize_point_cloud(x[None].copy())
                tensor = torch.from_numpy(points).transpose(2, 1).cuda().float()
                _, patches, _ = main.pc_prediction(self.net, tensor, main.args.patch_num_ratio)
                _, pred = main.operations.fps_subsample(torch.cat(patches, dim=-1), 8192, NCHW=True)
                return (pred.transpose(2, 1).cpu().numpy() * radius + center)[0]
            if self.name == "PUFM":
                return self.native.predict(self.net, x)
            if self.name in _ADDED:
                return self.adapter.predict(torch.from_numpy(x)[None])[0].cpu().numpy()
            if self.name in _DISTANCE:
                return self._distance_prediction(x)
            return self.adapter.infer(x)
        finally:
            self.net.train(training)

    def _distance_prediction(self, x):
        a = self.adapter
        flags = [p.requires_grad for p in self.net.parameters()]
        truncate = a.args.truncate_distance
        try:
            self.net.requires_grad_(False)
            a.args.truncate_distance = True
            points = torch.as_tensor(x, device=next(self.net.parameters()).device).T.contiguous()[None]
            points, center, radius = a.utils.normalize_point_cloud(points)
            # Native pcd_upsample differentiates the query positions at each
            # iteration. The PU1K test_step_size stays at its published 500.
            with torch.enable_grad():
                pred = a.test_module.pcd_upsample(a.args, self.net, points)
            return (center + pred * radius)[0].T.contiguous().cpu().numpy()
        finally:
            a.args.truncate_distance = truncate
            for p, flag in zip(self.net.parameters(), flags):
                p.requires_grad_(flag)
