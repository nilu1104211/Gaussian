"""Regression checks for fluid patch membership, provenance and native budgets."""
import json
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phys_liquid"))
from sample_train_val import write_csv
from training_data import SPLITS, FluidDataset, aggregate_validation, frame_rows, local_patches, prepare
entry_path = Path(__file__).resolve().parents[1] / "phys_liquid/train.py"
entry_spec = importlib.util.spec_from_file_location("fluid_training_entry_test", entry_path)
entry = importlib.util.module_from_spec(entry_spec)
entry_spec.loader.exec_module(entry)
MODELS, model_config = entry.MODELS, entry.model_config


def fixture_frames(base):
    splits = base / "splits" / SPLITS
    splits.mkdir(parents=True)
    for split, sequence in (("train", "A"), ("val", "B"), ("test", "C")):
        (splits / f"{split}_sequences.txt").write_text(sequence + "\n")
    assignments = []
    for split, sequence in (("train", "A"), ("val", "B")):
        root = base / "processed" / f"{split}_full_boundary_2048_8192_v1"
        (root / "pairs" / sequence).mkdir(parents=True)
        rows = []
        for frame in (1, 2):
            gt = np.random.default_rng(frame).normal(size=(8192, 3)).astype("f4")
            ids = np.random.default_rng(12).choice(8192, 2048, replace=False)
            relative = f"pairs/{sequence}/{frame}.npz"
            np.savez_compressed(root / relative, gt=gt, input=gt[ids], input_indices=ids)
            rows.append(dict(sequence_id=sequence, frame_id=frame, split=split,
                             status="success", bundle_path=relative))
            assignments.append(dict(sequence_id=sequence, frame_id=frame, split=split, exclude_empty="False"))
        write_csv(root / "sample_manifest.csv", rows)
        (root / "sampling_config.json").write_text(json.dumps(dict(split=split)))
        (root / "generation_summary.json").write_text(json.dumps(
            dict(complete=True, failed=0, full_split_complete=False)))
    write_csv(splits / "frame_assignments.csv", assignments)


class FluidTrainingTests(unittest.TestCase):
    def setUp(self):
        self.workspace_tmp = Path(__file__).resolve().parents[2] / "tmp"
        self.workspace_tmp.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="fluid_unit_", dir=self.workspace_tmp)
        self.folder = Path(self.temporary.name)

    def tearDown(self):
        assert self.folder.resolve().is_relative_to(self.workspace_tmp.resolve())
        self.temporary.cleanup()

    def test_patch_subset_and_deterministic_center_selection(self):
        gt = np.random.default_rng(6).normal(size=(8192, 3)).astype("f4")
        first, second = local_patches(gt, 3, 11), local_patches(gt, 3, 11)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
        sparse, dense, centers, indices, subset = first
        assert len(np.unique(centers)) == 3
        np.testing.assert_array_equal(dense, gt[indices])
        np.testing.assert_array_equal(sparse, np.take_along_axis(dense, subset[:, :, None], axis=1))
        assert sparse.shape == (3, 256, 3) and dense.shape == (3, 1024, 3)


    def test_formal_training_rejects_diagnostic_and_cross_split_frames(self):
        tmp_path = self.folder
        fixture_frames(tmp_path)
        with self.assertRaisesRegex(ValueError, "Diagnostic"):
            frame_rows(tmp_path, "train")
        root, rows = frame_rows(tmp_path, "val", diagnostic=True)
        rows[0]["sequence_id"] = "A"
        write_csv(root / "sample_manifest.csv", rows)
        with self.assertRaisesRegex(ValueError, "membership"):
            frame_rows(tmp_path, "val", diagnostic=True)


    def test_shared_compressed_patches_reuse_and_reject_changed_source(self):
        tmp_path = self.folder
        fixture_frames(tmp_path)
        cache = tmp_path / "processed/patches"
        manifest = prepare(tmp_path, cache, 2, 2, diagnostic=True)
        assert manifest == prepare(tmp_path, cache, 2, 2, diagnostic=True)
        with h5py.File(cache / "train.h5") as file:
            assert file["poisson_1024"].shape == (4, 1024, 3)
            assert file["poisson_1024"].chunks[0] == 1
            assert file["poisson_256"].compression == "gzip"
        dataset = FluidDataset(cache, manifest, "val", None)
        try:
            first, second = dataset[0], dataset[0]
            np.testing.assert_array_equal(first["input"], second["input"])
            assert first["input"].shape == (256, 3) and first["gt"].shape == (1024, 3)
            assert abs(float(first["input"].mean(0).abs().max())) < 1e-6
        finally:
            dataset.close()
        source = tmp_path / "processed/train_full_boundary_2048_8192_v1/pairs/A/1.npz"
        with source.open("ab") as stream:
            stream.write(b"changed source")
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare(tmp_path, cache, 2, 2, diagnostic=True)


    def test_validation_sequences_have_equal_weight(self):
        info = dict(frames=[dict(sequence_id="A"), dict(sequence_id="A"), dict(sequence_id="B")])
        assert aggregate_validation({0: [1, 1], 1: [3, 3], 2: [9, 9]}, info) == 5.5

    def test_training_step_and_scheduler_use_the_historical_adapter(self):
        from native_training_adapter import PublisherAdapter
        from training_model import FluidAdapter
        assert FluidAdapter.train_batch is PublisherAdapter.train_batch
        assert FluidAdapter.epoch_end is PublisherAdapter.epoch_end


    def test_three_native_training_budgets_and_final_selection(self):
        from native_training_protocol import make_config
        tmp_path = self.folder
        (tmp_path / "manifest.json").write_text("{}")
        args = SimpleNamespace(batch_size=None, seed=20261130, epochs=None, diagnostic=False,
                               log_every=100, val_every=5, native_profile="pu1k")
        manifest = dict(train=dict(sha256="train"), val=dict(sha256="val"))
        for profile in ("pu1k", "pugan"):
            args.native_profile = profile
            for model in MODELS:
                config = model_config(model, args, tmp_path, tmp_path, manifest, False)
                reference_model = "E0" if model == "PU-CRN" else model
                reference = make_config(reference_model, profile, tmp_path, {}, seed=42)
                for key in ("epochs", "batch_size", "model_seed", "decay_iter", "grad_lr",
                            "grad_head_bias", "input_policy", "seed"):
                    assert config[key] == reference[key], (model, profile, key)
                assert config["native_model"] == reference_model
                assert config["dataset"] == "phys_liquid" and config["native_argument_profile"] == profile
                assert config["selection"].startswith("fixed_final_epoch")
                assert model_config(model, args, tmp_path, tmp_path, manifest, True)["epochs"] == 1
        args.native_profile, args.batch_size = "pu1k", 32
        assert model_config("PU-CRN", args, tmp_path, tmp_path, manifest, False)["decay_iter"] == 100000


if __name__ == "__main__":
    unittest.main()
