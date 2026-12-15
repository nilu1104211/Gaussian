"""Check the B/C/D training and evaluation environment without using data or checkpoints."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

import fluid10_train
import fluid10_validate
import fluid10_evaluate
from fluid10_direction import DESCRIPTION, build_net
from fluid10_objective import terms
from network import model_loss, point_ops


def check_model(group):
    torch.manual_seed(42)
    net = build_net(group).cuda()
    xyz = .02 * torch.randn(1, 256, 3)
    xyz[0, -1] = .7
    batch = dict(input=xyz, gt=.02 * torch.randn(1, 1024, 3), patch_index=torch.tensor([0]),
                 radius=torch.ones(1), pair_center=xyz.repeat_interleave(2, dim=1),
                 pair_radius=torch.full((1, 512), .01), pair_h=torch.full((1, 512), .02),
                 pair_valid=(torch.arange(512) >= 510)[None])
    geom = dict(indices=torch.arange(4)[None], radius=torch.tensor([.08]),
                inv_metric_radius=torch.ones(1), quantiles=[.1, 2.])
    args = SimpleNamespace(arm="L3", device="cuda", pair=DESCRIPTION[group]["pair_supervision"])
    cd, curve, pair, counts, stats, _ = terms(args, net, batch, geom, fluid10_train.ChamferLoss())
    if not counts[0].item() or (args.pair and not stats[3].item()):
        raise RuntimeError(f"{group} did not exercise the requested losses")
    loss = cd + .0004 * curve + .000001 * pair
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), float("inf"), error_if_nonfinite=True)
    with torch.inference_mode():
        output = net.eval()(xyz.transpose(1, 2).cuda())
    if not torch.isfinite(loss) or output.shape != (1, 1024, 3) or not torch.isfinite(output).all():
        raise RuntimeError(f"{group} failed the training or inference check")
    print(f"{group} CUDA forward, loss, backward and inference OK")


def check_metrics():
    import numpy as np
    import open3d as o3d
    from thickness_geometry import cast

    metrics = fluid10_validate.metrics
    mesh = o3d.geometry.TriangleMesh.create_box()
    scene = metrics.scene_in_saved_coordinates(np.asarray(mesh.vertices), np.asarray(mesh.triangles),
                                               np.zeros(3), 1.)
    point = np.array([[.25, .35, 2.]])
    distance = metrics.traditional.p2f_scores(point, scene)["P2F"]
    hits, _ = cast(scene, point, np.array([[0., 0., -1.]]))
    np.testing.assert_allclose([distance, hits[0]], [1., 1.], atol=1e-5)
    probes = o3d.core.Tensor(np.array([[.4, .3, .2], [.4, .3, 1.2]], dtype=np.float32))
    occupied = scene.compute_occupancy(probes, nthreads=1, nsamples=3)
    np.testing.assert_array_equal(occupied.numpy(), [1, 0])
    print(f"Open3D {o3d.__version__} surface distance, occupancy and ray casting OK")


def main():
    print("Python", sys.executable)
    for package in ("torch", "numpy", "scipy", "h5py", "open3d", "plyfile"):
        module = sys.modules[package]
        print(package, getattr(module, "__version__", ""), module.__file__)
    for mod in (fluid10_train, fluid10_validate, fluid10_evaluate):
        if Path(mod.__file__).resolve().parent != Path(__file__).resolve().parent:
            raise RuntimeError(f"Wrong checkout for {mod.__name__}: {mod.__file__}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected environment")
    point_ops._cuda_ops = None
    extension = model_loss.losses
    print("CD backend", extension.__file__ if hasattr(extension, "nmdistance_forward") else "PyTorch reference")
    for group in DESCRIPTION:
        check_model(group)
    check_metrics()
    for mod in tuple(sys.modules.values()):
        path = getattr(mod, "__file__", None)
        if path and {".pugaussian-runtime", ".physliquid-runtime"}.intersection(Path(path).parts):
            raise RuntimeError(f"Legacy package was imported: {path}")
    print("FLUID10_ENV_OK")


if __name__ == "__main__":
    main()
