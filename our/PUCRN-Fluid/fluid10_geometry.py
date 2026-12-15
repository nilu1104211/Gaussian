"""Training-only provenance for the Fluid10 C and D point-pair losses.

The H5 targets keep the original, shuffled order. The 256 points sampled on
each visit specify the source mesh components for the 512 stage-one parents.
"""
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from project import METRICS
from evaluate_main_metrics import sequence_configuration
from fluid7_train import IndexedPatches
from geometry_metrics import read_obj
from native_data import H5Dataset, pc_utils
from native_io_cache import cache_lock
from retrain_common import read_json, sha256, stable_seed, write_json
from sample_train_val import read_csv, require
from training_data import local_patches


def _components(vertices, faces, sample_faces):
    """Vertex-connected components, excluding nonmanifold edges and point contacts."""
    n = len(vertices)
    # The undirected edge key may exceed 2**31 even for ordinary fluid meshes.
    faces = np.asarray(faces, dtype=np.int64)
    require(faces.ndim == 2 and faces.shape[1] == 3 and faces.size > 0
            and faces.min() >= 0 and faces.max() < n and np.isfinite(vertices).all(),
            "Invalid training mesh topology")
    a = faces.ravel()
    b = np.roll(faces, -1, axis=1).ravel()
    graph = coo_matrix((np.ones(len(a), dtype=np.uint8), (a, b)), shape=(n, n))
    count, ids = connected_components(graph, directed=False)
    # Also check edge adjacency. Distinct sheets touching only at one vertex do
    # not give an unambiguous supervision region for a source point.
    edge = np.minimum(a, b) * n + np.maximum(a, b)
    order = edge.argsort()
    edge = edge[order]
    shared = edge[1:] == edge[:-1]
    neighbors = coo_matrix((np.ones(shared.sum(), dtype=np.uint8),
                            (order[1:][shared] // 3, order[:-1][shared] // 3)),
                           shape=(len(faces), len(faces)))
    _, sheet = connected_components(neighbors, directed=False)
    first = np.full(count, -1)
    face_component = ids[faces[:, 0]]
    first[face_component] = sheet
    valid = np.ones(count, dtype=bool)
    valid[face_component[first[face_component] != sheet]] = False
    crowded = order[1:-1][shared[1:] & shared[:-1]]
    valid[ids[a[crowded]]] = False

    # Vertex average and max distance cover every triangle in each component.
    centers = np.stack([np.bincount(ids, weights=axis) for axis in vertices.T], axis=1)
    centers /= np.bincount(ids)[:, None]
    radii = np.zeros(count)
    np.maximum.at(radii, ids, np.linalg.norm(vertices - centers[ids], axis=1))
    used, gt_to_component = np.unique(face_component[sample_faces], return_inverse=True)
    require(np.all(radii[used] > 0), "Degenerate sampled mesh component")
    return centers[used], radii[used], valid[used], gt_to_component.astype(np.uint16)


def _frame(root, row, source):
    path = root / row["bundle_path"]
    require(row["bundle_path"] == source["bundle_path"] and sha256(path) == source["sha256"],
            f"Training bundle differs from patch manifest: {path}")
    vertices, faces = read_obj(root / row["reference_mesh_path"])
    with np.load(path, allow_pickle=False) as saved:
        ref = saved["reference_face_source_ids_1based"]
        src = saved["gt_source_face_ids_1based"]
        local = np.searchsorted(ref, src)
        require(len(ref) == len(faces) and (local < len(ref)).all()
                and np.array_equal(ref[local], src), f"Bad triangle source IDs: {path}")
        # Verify the reference OBJ and GT provenance together. No nearest-point
        # association is performed, including where two surfaces are very close.
        reconstructed = (vertices[faces[local]] * saved["gt_barycentric"][:, :, None]).sum(axis=1)
        raw = saved["gt_raw"]
        gt = saved["gt"]
        origin, scale = saved["center"], float(saved["scale"])
        # Permit only double-precision roundoff across CPU/NumPy builds. The
        # original saved transform and all patch rows must still agree exactly.
        tolerance = 16 * np.finfo(np.float64).eps * np.abs(vertices).max()
        require(np.isfinite(scale) and scale > 0
                and np.allclose(reconstructed, raw, rtol=0, atol=tolerance)
                and np.array_equal(((raw - origin) / scale).astype(np.float32), gt),
                f"Training mesh and GT provenance differ: {path}")
    centers, radii, valid, component = _components((vertices - origin) / scale, faces, local)
    return gt, scale, centers, radii, valid, component


def _prepare(root, patches, manifest, dest):
    info = manifest["train"]
    rows = sorted(read_csv(root / "sample_manifest.csv"),
                  key=lambda r: (r["sequence_id"], int(r["frame_id"])))
    keys = [(r["sequence_id"], int(r["frame_id"])) for r in rows]
    require(keys == [(r["sequence_id"], r["frame_id"]) for r in info["frames"]]
            and len(set(keys)) == len(keys) and len(keys)
            and all(r["split"] == "train" and r["status"] == "success" for r in rows),
            "Training sample manifest and patch frames disagree")
    cfg = sequence_configuration(root, rows)
    per_frame = info["patches_per_frame"]
    total = info["patch_count"]
    patch_ids = np.empty((total, 1024), dtype=np.uint16)
    components = np.empty((len(rows), 8192), dtype=np.uint16)
    h = np.empty(len(rows), dtype=np.float64)
    starts = [0]
    centers, radii, valid, sparse, other = [], [], [], [], []
    with h5py.File(patches / "train.h5", "r") as file:
        require(len(rows) * per_frame == total == len(file["poisson_1024"])
                and file.attrs["split"] == "train", "Expected original train H5 layout")
        for i, row in enumerate(rows):
            gt, scale, c, r, ok, ids = _frame(root, row, info["frames"][i])
            seq = row["sequence_id"]
            h[i] = cfg[seq]["radii_over_L"][0] * cfg[seq]["L"] / (3 * scale)
            seed = stable_seed(manifest["config"]["seed"], "train", seq, row["frame_id"], "patches")
            _, dense, center_ids, indices, _ = local_patches(gt, per_frame, seed)
            begin = i * per_frame
            block = slice(begin, begin + per_frame)
            stored = file["poisson_1024"][block]
            if not np.array_equal(stored, dense):
                # Earlier diagnostic H5s precede the patch permutation. Accept
                # only exact, unique GT rows with the same per-patch ID sets.
                actual = cKDTree(gt).query(stored)[1]
                require(len(np.unique(gt, axis=0)) == len(gt)
                        and np.array_equal(np.sort(actual, axis=1), np.sort(indices, axis=1)),
                        f"Replayed patch membership differs from train H5: {keys[i]}")
                indices = actual
            require(np.array_equal(file["center_index"][i], center_ids)
                    and np.array_equal(gt[indices], stored),
                    f"Cannot recover exact train H5 row provenance: {keys[i]}")
            patch_ids[block] = indices
            components[i] = ids
            starts.append(starts[-1] + len(r))
            centers.append(c)
            radii.append(r)
            valid.append(ok)
            # Calibration can prioritize patches containing very small sampled
            # components. These indices do not modify the training sampler.
            counts = np.bincount(ids)
            patch_labels = ids[indices]
            rare = ((counts < 12) & ok)[patch_labels].any(axis=1)
            mixed = np.ptp(patch_labels, axis=1) > 0
            sparse.extend(begin + np.flatnonzero(rare))
            other.extend(begin + np.flatnonzero(mixed & ~rare))
            if (i + 1) % 250 == 0 or i + 1 == len(rows):
                print(f"Pair targets: {i+1}/{len(rows)} train frames, "
                      f"{len(sparse)} patches containing sparse components", flush=True)
    staged = dest.with_suffix(".partial.npz")
    np.savez_compressed(staged, patch_ids=patch_ids, components=components, h=h,
                        starts=np.array(starts, dtype=np.int64), centers=np.concatenate(centers),
                        radii=np.concatenate(radii), valid=np.concatenate(valid),
                        candidates=np.asarray(sparse + other, dtype=np.int64),
                        sparse_count=np.int64(len(sparse)))
    staged.replace(dest)


def pair_geometry(args, patches, manifest, config):
    """Prepare once for C/D. The trainer has already verified the H5 hashes."""
    root = args.processed / "train_full_boundary_2048_8192_v1"
    cache = args.output.parent / "pair_geometry"
    path, record = cache / "train_pairs.npz", cache / "config.json"
    signature = dict(patch_manifest=config["patch_manifest_sha256"],
                     train_manifest=sha256(root / "sample_manifest.csv"),
                     generator=sha256(Path(__file__)),
                     dependencies={name: sha256(METRICS / name) for name in
                                   ("geometry_metrics.py", "evaluate_main_metrics.py", "training_data.py")})
    with cache_lock(cache / "prepare.lock"):
        if record.exists():
            meta = read_json(record)
            require(meta.get("signature") == signature and meta.get("sha256") == sha256(path),
                    f"Training pair provenance or cache changed: {cache}")
        else:
            _prepare(root, patches, manifest, path)
            meta = dict(signature=signature, sha256=sha256(path))
            write_json(record, meta)
        config["pair_geometry_sha256"] = meta["sha256"]
        with np.load(path, allow_pickle=False) as data:
            labels = {name: data[name] for name in data.files}
    info = manifest["train"]
    require(labels["patch_ids"].shape == (info["patch_count"], 1024)
            and labels["components"].shape == (len(info["frames"]), 8192)
            and all(np.isfinite(labels[k]).all() for k in ("centers", "radii", "h"))
            and (labels["h"] > 0).all(), "Invalid pair geometry cache")
    print(f"Pair targets: {len(labels['candidates'])} candidate patches, "
          f"{int(labels['sparse_count'])} with sparse components, "
          f"{int((~labels['valid']).sum())} ambiguous components excluded", flush=True)
    return labels


class PairPatches(IndexedPatches):
    """E0 train adapter, carrying source centers through the same rotation as X."""
    def __init__(self, cache, manifest, split, adapter, limit=None, *, labels):
        native = adapter.dataset_adapter
        require(split == "train" and native.kind == "E0" and native.dataset_class is H5Dataset
                and not native.args.jitter, "PairPatches requires the E0 no-jitter training protocol")
        super().__init__(cache, manifest, split, adapter, limit)
        self.labels = labels

    def __getitem__(self, index):
        if not 0 <= index < self.count:
            raise IndexError(index)
        frame = index // self.info["patches_per_frame"]
        labels = self.labels
        raw = self.native.reader.read("poisson_1024", index)
        center = raw.mean(axis=1, keepdims=True)
        target = raw - center
        norm = np.sqrt((target**2).sum(axis=-1)).max(axis=1, keepdims=True)
        require(np.isfinite(norm).all() and norm.item() > 1e-12, f"Invalid patch {index}")
        target = target / norm[..., None]

        # Reproduce PublisherDataset + H5Dataset's one native draw. Carry the
        # source centers as a second xyz triplet through the original augmenter.
        state = np.random.get_state()
        np.random.seed(stable_seed(self.native.seed, "publisher-augmentation", self.epoch, index))
        try:
            np.random.randint(1)  # H5Dataset.curr_scales == [4]
            selection = pc_utils.nonuniform_sampling(1024, sample_num=256)
            ids = labels["patch_ids"][index, selection]
            local = labels["components"][frame, ids].astype(np.int64)
            component = labels["starts"][frame] + local
            c = (labels["centers"][component] - center) / norm[..., None]
            packed = np.concatenate((target[:, selection], c.astype(np.float32)), axis=2)
            packed, target = pc_utils.rotate_point_cloud_and_gt(packed, target)
        finally:
            np.random.set_state(state)
        # Stage one emits consecutive children for each input (factor two).
        x = torch.from_numpy(packed[0, :, :3].copy()).clamp(-1, 1)
        src = torch.from_numpy(packed[0, :, 3:].repeat(2, axis=0))
        parent = component.repeat(2)
        return dict(input=x, gt=torch.from_numpy(target[0]), radius=torch.tensor([1.]),
                    patch_index=index, frame_index=frame, pair_center=src,
                    pair_radius=torch.from_numpy((labels["radii"][parent] / norm.item()).astype(np.float32)),
                    pair_h=torch.full((512,), float(labels["h"][frame] / norm.item()), dtype=torch.float32),
                    pair_valid=torch.from_numpy(labels["valid"][parent]))
