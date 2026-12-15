"""Independent CPU tests of train-only mesh targets and historical E0 parity."""
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from fluid10_geometry import PairPatches, _components, pair_geometry
from fluid7_train import IndexedPatches
from native_data import H5Dataset
from retrain_common import sha256, stable_seed
from training_data import local_patches


def training_fixture(base):
    """Sparse second component with only nine GT points and shuffled patches."""
    root = base / "train_full_boundary_2048_8192_v1"
    root.mkdir()
    vertices = np.vstack([np.zeros(3), np.eye(3)])
    vertices = np.vstack([vertices, vertices * .05 + np.array([5., 0., 0.])])
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    faces = np.vstack([faces, faces + 4])
    with (root / "mesh.obj").open("w", encoding="utf8") as f:
        for v in vertices:
            print("v", *v, file=f)
        for face in faces + 1:
            print("f", *face, file=f)
    rng = np.random.default_rng(7)
    bary = rng.dirichlet(np.ones(3), 8192)
    face = rng.integers(4, size=8192)
    face[-9:] += 4
    raw = (vertices[faces[face]] * bary[:, :, None]).sum(axis=1)
    origin = np.array([.7, -.1, .2])
    gt = ((raw - origin) / 3).astype(np.float32)
    refs = 2 * np.arange(1, 9)
    np.savez(root / "pair.npz", gt=gt, gt_raw=raw, gt_barycentric=bary, center=origin, scale=3.,
             gt_source_face_ids_1based=refs[face], reference_face_source_ids_1based=refs)
    row = dict(sequence_id="liquid", frame_id=1, bundle_path="pair.npz")
    sample = dict(**row, reference_mesh_path="mesh.obj", status="success", split="train")
    with (root / "sample_manifest.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=sample.keys())
        writer.writeheader()
        writer.writerow(sample)
    row["sha256"] = sha256(root / "pair.npz")
    seed, count = 113, 4
    _, dense, centers, _, _ = local_patches(gt, count, stable_seed(seed, "train", "liquid", 1, "patches"))
    with h5py.File(base / "train.h5", "w") as f:
        f.attrs["split"] = "train"
        f["poisson_1024"] = dense
        f["center_index"] = centers[None]
    return dict(train=dict(frames=[row], patches_per_frame=count, patch_count=count),
                config=dict(seed=seed))


class GeometryChecks(unittest.TestCase):
    def test_cache_sampling_and_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifest = training_fixture(base)
            args = SimpleNamespace(processed=base, output=base / "C")
            config = dict(patch_manifest_sha256="synthetic-manifest")
            labels = pair_geometry(args, base, manifest, config)
            self.assertGreater(int(labels["sparse_count"]), 0)
            args.output = base / "D"
            again = pair_geometry(args, base, manifest, config)
            for k in labels:
                np.testing.assert_array_equal(labels[k], again[k])
            adapter = SimpleNamespace(dataset_adapter=SimpleNamespace(
                kind="E0", dataset_class=H5Dataset,
                args=SimpleNamespace(jitter=False, jitter_sigma=.005, jitter_max=.01)),
                config={"model_seed": 42})
            old = IndexedPatches(base, manifest, "train", adapter)
            new = PairPatches(base, manifest, "train", adapter, labels=labels)
            seen_small = 0
            try:
                for epoch in (1, 3, 50, 100):
                    old.epoch = new.epoch = epoch
                    for i in range(len(new)):
                        previous = old[i]
                        before = np.random.get_state()
                        item = new[i]
                        after = np.random.get_state()
                        for left, right in zip(before, after):
                            np.testing.assert_array_equal(left, right)
                        for k in ("input", "gt", "radius"):
                            self.assertTrue(torch.equal(item[k], previous[k]), k)
                        self.assertEqual(item["pair_center"].shape, (512, 3))
                        self.assertTrue(item["pair_valid"].all())
                        for k in ("pair_center", "pair_h", "pair_radius"):
                            self.assertTrue(torch.equal(item[k][::2], item[k][1::2]), k)
                        d = (item["input"].repeat_interleave(2, dim=0) - item["pair_center"]).norm(dim=-1)
                        self.assertTrue((d <= item["pair_radius"] + 1e-5).all())
                        seen_small += (item["pair_radius"] < .05).sum().item()
                        # Frame h uses the full physical mesh, independent of patch rotation.
                        first_area = ((3. + np.sqrt(3.)) / 2) * (1 + .05**2)
                        expected_h = np.sqrt(first_area / 8192.) / 3
                        self.assertAlmostEqual(labels["h"][0], expected_h, places=12)
                        raw = new.native.reader.read("poisson_1024", i)[0]
                        scale = np.linalg.norm(raw - raw.mean(0), axis=1).max()
                        self.assertAlmostEqual(float(item["pair_h"][0]), expected_h / scale, places=6)
                self.assertGreater(seen_small, 0)
            finally:
                old.close()
                new.close()
            with self.assertRaisesRegex(ValueError, "provenance"):
                pair_geometry(args, base, manifest, dict(patch_manifest_sha256="other"))

    def test_invalid_contacts(self):
        v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                      [0., 0., 1.], [-1., 0., 0.]])
        for faces in ([[0, 1, 2], [0, 3, 4]],  # single-vertex contact
                      [[0, 1, 2], [0, 1, 3], [0, 1, 4]]):  # nonmanifold edge
            _, _, valid, _ = _components(v, np.asarray(faces, dtype=np.int32), np.array([0]))
            self.assertFalse(valid.any())

    def test_no_inexact_h5_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifest = training_fixture(base)
            args = SimpleNamespace(processed=base, output=base / "D")
            with h5py.File(base / "train.h5", "a") as f:
                f["poisson_1024"][0, 0, 0] += 1e-6
            with self.assertRaisesRegex(ValueError, "H5"):
                pair_geometry(args, base, manifest, dict(patch_manifest_sha256="synthetic-manifest"))


if __name__ == "__main__":
    unittest.main()
