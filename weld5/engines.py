"""One process per model: upstream modules have conflicting names (models, network, utils)."""
import copy
import importlib
import importlib.util
import os
import sys
from types import SimpleNamespace

from weldset import ROOT, geometry
import numpy as np
import torch

COMMON = ROOT / "compare"
sys.path[:0] = [str(COMMON / "phys_liquid"), str(COMMON)]


def preload_linux_ops(name):
    """Resolve the native aliases in this worker before importing any upstream model."""
    required = ("pointops_cuda", "chamfer_3D") if name == "PointPAD" else ("chamfer_3D",)
    missing = []
    for key in required:
        try:
            importlib.import_module(key)
        except (ImportError, OSError) as exc:
            print(f"{name}: {key} unavailable ({exc})", flush=True)
            missing.append(key)
    if not missing:
        return

    # The two upstream pointops trees have identical kernels and bindings. PUFM
    # removes the obsolete THC declarations and stages the modern stream headers.
    # Import just its extension loader: importing PUFM's 'models' would shadow
    # PointPAD/PSCU's packages for the rest of the process.
    path = ROOT / "n_compare/PUFM-main/fluid_native.py"
    spec = importlib.util.spec_from_file_location("_weld_native_ops", path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native._linux_extensions(training="chamfer_3D" in missing)
    for key in required:
        module = importlib.import_module(key)
        print(f"{name}: {key} -> {module.__file__}", flush=True)


def setup(name):
    if name in ("PointPAD", "PSCU", "PUFM"):
        runtime = COMMON / ".physliquid-runtime"
        paths = [runtime / "added_networks/python", COMMON / ".pugaussian-runtime/python",
                 runtime / "python"]
        if sys.platform == "win32":
            paths.insert(0, runtime / "added_inference_windows")
        sys.path[:0] = [str(p) for p in paths if p.is_dir()]
        os.environ["PATH"] = str(runtime / "added_networks/python/bin") + os.pathsep + os.environ["PATH"]
        if sys.platform.startswith("linux") and name in ("PointPAD", "PSCU"):
            preload_linux_ops(name)
    sys.argv = sys.argv[:1]


class Engine:
    def __init__(self, cfg, root, out):
        self.name = name = cfg["model"]
        setup(name)
        self.adapter = self.scheduler = None
        params = dict(cfg, patch_root=str(root / "train"), output=str(out), native_model="E0",
                      native_argument_profile="pu1k", model_seed=cfg["seed"], stage1_epochs=0)
        if name == "PU-CRN":
            from training_model import FluidAdapter
            self.adapter = FluidAdapter(params)
            self.adapter.pointnet_ops._cuda_ops = None
        elif name == "PointPAD":
            from extra_models import ExtraAdapter
            self.adapter = ExtraAdapter(params)
            self.adapter.test_module = importlib.import_module("test")
        elif name == "PSCU":
            from added_models import AddedAdapter
            self.adapter = AddedAdapter(params)
        elif name == "B":
            sys.path.insert(0, str(ROOT / "our/PUCRN-Fluid"))
            from fluid10_direction import build_net
            from train_fluid import ChamferLoss, point_ops
            point_ops._cuda_ops = None
            self.net = build_net("B").cuda()
            self.criterion = ChamferLoss()
            self.args = SimpleNamespace(seed=cfg["seed"], arm="L3", device="cuda", pair=False)
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1.e-3)
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.7)
            self.interval = cfg["decay_iter"]
        elif name == "PUFM":
            sys.path.insert(0, str(ROOT / "n_compare/PUFM-main"))
            import fluid_native as native
            native.cuda_modules(True)
            from emd_assignment.emd_module import emdModule
            from models.diffusion import EMA
            self.native = native
            self.net = native.model_for("pufm_w_attn")
            native.reduce_activation_memory(self.net)
            self.aligner = emdModule()
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1.e-4)
            self.scaler = torch.amp.GradScaler("cuda")
            self.ema = EMA(.995)
            self.shadow = copy.deepcopy(self.net).eval().requires_grad_(False)
        else:
            raise ValueError(name)
        if self.adapter:
            self.net, self.optimizer = self.adapter.net, self.adapter.optimizer
            self.scheduler = self.adapter.scheduler

    def prepare(self, loader, state):
        if self.name == "B":
            from fluid8_l3_train import calibration_weight
            self.geom = geometry(loader.dataset, self.args.seed)
            self.weight = (state["extra"]["lambda_curve"] if state else
                           calibration_weight(self.args, self.net, loader, self.geom, self.criterion))
            if not np.isfinite(self.weight) or self.weight <= 0:
                raise ValueError("Invalid L3 calibration")
            print("B lambda_curve", self.weight, flush=True)
        if state:
            self.net.load_state_dict(state["model"])
            self.optimizer.load_state_dict(state["optimizer"])
            extra = state["extra"]
            if self.name == "PSCU":
                self.adapter.load_extra_state(extra)
            elif self.name == "PUFM":
                self.shadow.load_state_dict(extra["ema"])
                self.ema.step = extra["ema_step"]
                self.scaler.load_state_dict(extra["scaler"])
            else:
                self.scheduler.load_state_dict(extra["scheduler"])

    def extra(self):
        if self.name == "PSCU":
            return self.adapter.extra_state()
        if self.name == "PUFM":
            return dict(ema=self.shadow.state_dict(), ema_step=self.ema.step, scaler=self.scaler.state_dict())
        result = dict(scheduler=self.scheduler.state_dict())
        if self.name == "B":
            result.update(lambda_curve=self.weight)
        return result

    def step(self, batch, step, epoch):
        if self.name in ("PU-CRN", "PointPAD"):
            info = self.adapter.train_batch(batch, step, epoch)
            if self.name == "PU-CRN":
                return sum(info[key] for key in ("cd1", "cd2", "cd3"))
            return info["total_loss"]
        if self.name == "PUFM":
            loss = self.native.train_step(self.net, self.aligner, self.optimizer,
                                          (None, batch["gt"], None, batch["input"]), self.scaler)
            self.ema.step_ema(self.shadow, self.net)
            return loss
        self.optimizer.zero_grad(set_to_none=True)
        if self.name == "B":
            from fluid10_objective import terms
            cd, curve, _, counts, _, _ = terms(self.args, self.net, batch, self.geom, self.criterion)
            self.fits += int(counts[1])
            loss = cd + self.weight * curve
        else:
            # PSCU takes whole frames. Keep the native three scales and latent penalty.
            # Do not pull all output points into the sparse subset of visible anchors.
            pred = self.net(batch["input"].cuda())
            y, w = batch["gt"].cuda(), batch["weight"].cuda()
            losses = []
            for stage in pred[:3]:
                d = self.adapter.distances(y.contiguous(), stage.contiguous())[0]
                losses.append(((w * d).sum(1) / w.sum(1)).mean())
            loss = 1000 * (sum(losses) + pred[3].square().mean())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{self.name} nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), float("inf"), error_if_nonfinite=True)
        self.optimizer.step()
        if self.name == "B" and step and step % self.interval == 0:
            self.scheduler.step()
        if self.name == "PSCU" and self.adapter.warmup_steps <= self.adapter.native_args["warmup_steps"]:
            self.scheduler.step()
            self.adapter.warmup_steps += 1
        return loss.detach().item()

    def finish_epoch(self):
        if self.name == "B" and not self.fits:
            raise ValueError("No valid L3 prediction fits")
        if self.name in ("PointPAD", "PSCU"):
            self.adapter.epoch_end()

    @torch.no_grad()
    def predict(self, x):
        self.net.eval()
        if self.name == "B":
            from frame import patch_candidates, merge_frame
            cloud = merge_frame(x, patch_candidates(self.net, x), "anchored")
            clipped = np.clip(cloud, x.min(0), x.max(0))
            y = clipped + .5 * (cloud - clipped)
            if not np.array_equal(y[:2048], x):
                raise ValueError("B lost the observed points")
        elif self.name == "PSCU":
            y = self.net(torch.from_numpy(x).cuda()[None])[2][0].cpu().numpy()
        elif self.name == "PUFM":
            y = self.native.predict(self.net, x)
        else:
            y = self.adapter.infer(x)
        if y.shape != (8192, 3) or not np.isfinite(y).all():
            raise ValueError("Invalid full-frame 4x prediction")
        return y.astype("f4", copy=False)
