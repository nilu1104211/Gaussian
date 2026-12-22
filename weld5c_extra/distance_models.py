"""Grad-PU and ANCF-Net on scheme C. Each upstream project needs its own worker."""
import importlib
import math
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
PROJECTS = {
    "Grad-PU": ROOT / "compare/Grad-PU-main",
    "ANCF-Net": ROOT / "n_compare/ANCF-Net-main",
}


def distance_loss(predicted, queries, gt, weight, utils):
    """Native PU1K L1, with scheme C confidence attached to the closest GT position."""
    with torch.no_grad():
        nearest, ids = utils.get_knn_pts(1, gt, queries, return_idx=True)
        target = torch.linalg.vector_norm(nearest.squeeze(-1) - queries, dim=1)
        # An unsupported nearest site turns off this query. Do not relabel it with a
        # more distant supported point across a hole in the reference surface.
        confidence = weight.gather(1, ids.squeeze(-1).long())
    if predicted.shape != (len(queries), 1, queries.shape[2]):
        raise ValueError("Expected one predicted distance for each query")
    errors = (predicted[:, 0] - target).abs()
    # Upstream sums over queries and averages over blocks. A single weighted
    # denominator for both streams preserves that scale without amplifying weak blocks.
    return (errors * confidence).sum() / confidence.sum().clamp_min(1e-8) * errors.shape[1]


@torch.no_grad()
def refine(net, utils, args, points):
    """The two native test.py routines use the same 24-block coordinate update."""
    normalized, center, radius = utils.normalize_point_cloud(points)
    mid = utils.midpoint_interpolate(args, normalized)
    count = mid.shape[-1]
    patch_size = args.num_points * args.up_rate
    seeds = utils.FPS(mid, int(count / patch_size * args.patch_rate))
    patches = utils.extract_knn_patch(patch_size, mid, seeds)
    patches, centers, scales = utils.normalize_point_cloud(patches)
    global_features, local_features = net.extract_feature(patches)
    updated = patches.clone()
    norms = []
    for _ in range(args.num_iterations):
        with torch.enable_grad():
            query = updated.detach().requires_grad_(True)
            distance = net.regress_distance(patches, query, global_features, local_features)
            # Truncation is a native inference option only. The mean is over ALL
            # patches, so splitting them into separate backward passes changes the step.
            objective = distance.clamp(max=args.max_dist).mean()
            gradient = torch.autograd.grad(objective, query)[0]
        norms.append(gradient.norm())
        updated = query - args.test_step_size * gradient
    max_norm = float(torch.stack(norms).max())
    if not math.isfinite(max_norm) or max_norm == 0:
        raise FloatingPointError(f"Inactive distance-field refinement, max query gradient {max_norm}")
    merged = (centers + updated * scales).permute(1, 0, 2).reshape(1, 3, -1).contiguous()
    return center + radius * utils.FPS(merged, count)


class DistanceEngine:
    def __init__(self, cfg, data, dest):
        import engines

        name = cfg["model"]
        project = PROJECTS[name]
        # PointPAD's loader preloads exactly the two extensions imported by both
        # projects (pointops_cuda and chamfer_3D), including the modern Linux build.
        engines.setup("PointPAD")
        sys.path.insert(0, str(project))
        module = importlib.import_module("models.P2PNet")
        if Path(module.__file__).resolve() != project / "models/P2PNet.py":
            raise ImportError(f"Start {name} in a fresh worker to isolate upstream models packages")
        self.utils = importlib.import_module("models.utils")
        args = importlib.import_module("args.pu1k_args").parse_pu1k_args()
        model_seed = int(cfg["model_seed"])
        args.seed = model_seed
        args.batch_size = cfg["batch_size"]
        args.epochs = cfg["epochs"]
        args.test_step_size = cfg["distance_step"]
        args.out_path = str(dest)
        self.args = args
        if (args.use_smooth_loss or args.truncate_distance or args.num_points != 256
                or args.up_rate != 4 or args.patch_rate != 3 or args.num_iterations != 10
                or not 0 < args.test_step_size < math.inf):
            raise ValueError("Unexpected PU1K distance regression or refinement settings")
        # Preserve the original fluid model initialization independently of the
        # balanced sampling, patch rotations and CUDA query noise streams.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(model_seed)
            net = module.P2PNet(args)
        self.net = net.cuda()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, args.lr_decay_step, args.gamma)
        self.zero_gradient_streak = 0

    def epoch_start(self, epoch):
        self.net.train()

    def update(self, batch, step, epoch):
        self.optimizer.zero_grad(set_to_none=True)
        device = next(self.net.parameters()).device
        points, gt = (batch[k].to(device).transpose(1, 2).contiguous() for k in ("input", "gt"))
        weight = batch["weight"].to(device)
        mid = self.utils.midpoint_interpolate(self.args, points)
        queries = self.utils.get_query_points(mid, self.args)
        prediction = self.net(mid, queries)
        loss = distance_loss(prediction, queries, gt, weight, self.utils)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite distance loss at step {step}")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), math.inf, error_if_nonfinite=True)
        self.zero_gradient_streak = self.zero_gradient_streak + 1 if float(norm) == 0 else 0
        if self.zero_gradient_streak >= 3:
            raise RuntimeError(f"Three zero-gradient updates at step {step}, check the ReLU distance head")
        self.optimizer.step()
        return loss.item()

    def epoch_end(self):
        self.scheduler.step()

    @torch.inference_mode(False)
    def predict(self, x):
        if x.shape != (2048, 3) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError("Expected a finite 2048-point float32 input")
        self.net.eval()
        flags = [(p, p.requires_grad) for p in self.net.parameters()]
        try:
            self.net.requires_grad_(False)
            points = torch.as_tensor(x, device=next(self.net.parameters()).device).T.contiguous()[None]
            result = refine(self.net, self.utils, self.args, points)
            y = result[0].T.contiguous().cpu().numpy()
            if y.shape != (8192, 3) or y.dtype != np.float32 or not np.isfinite(y).all():
                raise ValueError("Invalid merged distance-model prediction")
            return y
        finally:
            for parameter, enabled in flags:
                parameter.requires_grad_(enabled)

    def state(self):
        return dict(
            model=self.net.state_dict(),
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            zero_gradient_streak=self.zero_gradient_streak,
        )

    def restore(self, state):
        self.net.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.zero_gradient_streak = state["zero_gradient_streak"]
