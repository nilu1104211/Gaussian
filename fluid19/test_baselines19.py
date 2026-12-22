"""Small, CPU-only checks for the boundary between the worker and native models."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import h5py
import numpy as np
import torch

from . import baselines19 as b


class BaselineTests(unittest.TestCase):
    def test_pscu_uses_training_input_for_both_clouds(self):
        x = np.array([[[10., 2., 1.], [14., 2., 1.]]], dtype=np.float32)
        y = x + 6
        adapter = SimpleNamespace(kind="PSCU", train_item=lambda a, b: (a, b))
        with patch.object(b, "read_frames", return_value=(x, y, ["frame"])) as read:
            ds = b._AddedData(adapter, Path("weld"), None)
            read.assert_called_once_with(Path("weld"), "train")
        sparse, target = ds[0]
        np.testing.assert_array_equal(sparse[:, 0], [-1., 1.])
        np.testing.assert_array_equal(target, sparse + 3)

    def test_gat_delegates_raw_patches_to_original_augmentation(self):
        x = np.full((2, 256, 3), 7, dtype=np.float32)
        y = np.full((2, 1024, 3), 9, dtype=np.float32)
        adapter = SimpleNamespace(kind="PU-GAT", train_item=lambda a, b: (a, b))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.h5"
            with h5py.File(path, "w") as f:
                f["poisson_256"], f["poisson_1024"] = x, y
            ds = b._AddedData(adapter, None, path)
        sparse, target = ds[1]
        np.testing.assert_array_equal(sparse, x[1])
        np.testing.assert_array_equal(target, y[1])

    def test_crn_rotation_does_not_mutate_training_cache(self):
        class Rotate:
            input_array = np.array([1, 2])
            label_array = {"x4": np.array([3, 4])}
            data_radius = np.ones(2)

            def __getitem__(self, i):
                self.label_array["x4"][i] *= -1
                return self.input_array[i], self.label_array["x4"][i]

        patches = b._CRNPatches(Rotate())
        self.assertEqual(patches[1], (2, -4))
        self.assertEqual(patches[1], (2, -4))

    def test_crn_scopes_legacy_extension_alias_to_upstream_import(self):
        ops = SimpleNamespace(forward=Mock(), backward=Mock())
        old = object()
        with patch.dict(sys.modules, {"chamfer_3D": ops, "losses": old}), \
                patch.object(b.importlib.util, "find_spec", return_value=None):
            with b._crn_imports():
                captured = sys.modules["losses"]
                self.assertIs(captured.nmdistance_forward, ops.forward)
                self.assertIs(captured.nmdistance_backward, ops.backward)
            self.assertIs(sys.modules["losses"], old)

    def test_distance_prediction_restores_gradients_and_mode(self):
        def update(args, model, points):
            self.assertTrue(args.truncate_distance)
            self.assertFalse(model.training)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            q = points.clone().requires_grad_(True)
            q.square().sum().backward()
            return q.grad

        for name in ("Grad-PU", "ANCF-Net"):
            with self.subTest(model=name):
                engine = b.Baseline.__new__(b.Baseline)
                engine.net = torch.nn.Linear(3, 3)
                engine.net.bias.requires_grad_(False)
                engine.name = name
                args = SimpleNamespace(truncate_distance=False)
                engine.adapter = SimpleNamespace(
                    args=args, utils=SimpleNamespace(normalize_point_cloud=lambda x: (x, 0, 1)),
                    test_module=SimpleNamespace(pcd_upsample=update))
                x = np.ones((4, 3), dtype=np.float32)
                with torch.inference_mode():
                    np.testing.assert_array_equal(engine.predict(x), 2 * x)
                self.assertTrue(engine.net.training and engine.net.weight.requires_grad)
                self.assertFalse(args.truncate_distance or engine.net.bias.requires_grad)
                engine.adapter.test_module.pcd_upsample = Mock(side_effect=RuntimeError("probe"))
                with self.assertRaisesRegex(RuntimeError, "probe"):
                    engine.predict(x)
                self.assertTrue(engine.net.training and engine.net.weight.requires_grad)
                self.assertFalse(args.truncate_distance or engine.net.bias.requires_grad)

    def test_pointnet_fallback_rejects_interpolation_only_build(self):
        ops = SimpleNamespace(__file__="complete", group_points=True, gather_points=True,
                              furthest_point_sampling=True)
        modules = {"pointnet2._ext": SimpleNamespace(__file__="interpolation"),
                   "pointnet2_ops": object(), "pointnet2_ops._ext": ops,
                   "pointnet2_ops.pointnet2_utils": object()}
        with patch.dict(sys.modules, modules):
            b._pointnet_ops(gat=True)
            self.assertIs(sys.modules["pointnet2._ext"], ops)
            self.assertIs(sys.modules["pointnet2.pointnet2_utils"],
                          modules["pointnet2_ops.pointnet2_utils"])

    def test_gat_extra_state_includes_discriminator_and_schedulers(self):
        engine = b.Baseline.__new__(b.Baseline)
        engine.name, engine.health = "PU-GAT", {"updates": 4}
        engine.adapter = Mock()
        native = {"discriminator": {}, "optimizer_d": {}, "schedulers": [{}, {}]}
        engine.adapter.extra_state.return_value = native
        saved = engine.extra()
        engine.health["updates"] = 0
        engine.prepare(None, saved)
        self.assertEqual(engine.health["updates"], 4)
        engine.adapter.load_extra_state.assert_called_once_with(native)


if __name__ == "__main__":
    unittest.main()
