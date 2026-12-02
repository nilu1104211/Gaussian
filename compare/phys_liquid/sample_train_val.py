"""Sample Phys-Liquid train/val with the existing full-boundary sampling core."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import csv
import hashlib
import importlib
import json
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
sys.dont_write_bytecode = True

SPLIT_NAME = "sequence_80_10_10_seed20261130"
CORE_FILES = ("sample_full_boundary_test.py", "audit_phys_liquid.py")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    path = Path(path)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select_frames(data_root, split_root, requested, limit):
    """Resolve portable CSV paths and check all sequence assignments first."""
    summary = json.loads((split_root / "split_summary.json").read_text(encoding="utf-8-sig"))
    sequences = {
        name: (split_root / f"{name}_sequences.txt").read_text(encoding="utf-8-sig").splitlines()
        for name in ("train", "val", "test")
    }
    all_sequences = [seq for values in sequences.values() for seq in values]
    require(len(all_sequences) == len(set(all_sequences)) == 100,
            "Sequence lists must contain 100 distinct, disjoint sequences")
    require([len(sequences[name]) for name in ("train", "val", "test")] == [80, 10, 10],
            "Expected the existing 80/10/10 sequence split")
    records = read_csv(split_root / "frame_assignments.csv")
    keys = [(row["sequence_id"], int(row["frame_id"])) for row in records]
    require(len(keys) == len(set(keys)), "Duplicate sequence/frame assignment")
    require(all(row["split"] in sequences and row["sequence_id"] in sequences[row["split"]]
                for row in records), "Frame and sequence assignments disagree")
    result = {}
    for split in requested:
        rows = sorted((row for row in records if row["split"] == split),
                      key=lambda row: (row["sequence_id"], int(row["frame_id"])))
        stats = summary["split_statistics"][split]
        require(len(rows) == stats["raw_obj_count"], f"Wrong raw frame count for {split}")
        require({row["sequence_id"] for row in rows} == set(sequences[split]),
                f"Missing sequences in {split} frame assignments")
        selected, excluded = [], []
        for original in rows:
            row = dict(original)
            seq, frame = row["sequence_id"], int(row["frame_id"])
            relative = PurePosixPath(row["obj_relative_path"])
            require(relative.as_posix() == f"{seq}/OBJ/mesh/fluid_mesh_{frame:04d}.obj",
                    f"Unexpected OBJ relative path: {relative}")
            source = (data_root / Path(*relative.parts)).resolve()
            require(data_root in source.parents, f"OBJ is outside data root: {source}")
            require(source.is_file(), f"Missing uploaded OBJ: {source}")
            row["obj_path"] = str(source)
            flag = row["exclude_empty"].strip().lower()
            require(flag in ("true", "false"), f"Invalid empty-frame flag: {flag}")
            if flag == "true":
                excluded.append(row)
            else:
                selected.append(row)
        require(len(excluded) == stats["excluded_empty"], f"Wrong empty-frame count for {split}")
        require(len(selected) == stats["nonempty_candidates"], f"Wrong candidate count for {split}")
        result[split] = dict(frames=selected[:limit] if limit else selected,
                             excluded=excluded, full_candidate_samples=len(selected),
                             raw_frames=len(rows), sequence_count=len(sequences[split]))
    return result


@contextmanager
def output_lock(path):
    """Use OS locks so a terminated process does not leave a stale lock."""
    with Path(path).open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            stream.write(b"0")
            stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def load_core(scripts):
    sys.path.insert(0, str(scripts))
    importlib.import_module("sample_full_boundary_test")


def verify_pair(job, row):
    """Read back the saved points, transform and exact mesh provenance."""
    import numpy as np
    from audit_phys_liquid import read_obj

    out = Path(job["output"])
    require(row["split"] == job["split"] and row["sequence_id"] == job["sequence_id"]
            and int(row["frame_id"]) == job["frame_id"], "Wrong saved sample identity")
    require(sha256(job["source_obj"]) == row["source_sha256"] == job["source_sha256"],
            "Raw OBJ changed since preflight")
    with np.load(out / row["bundle_path"], allow_pickle=False) as bundle:
        inp, gt, scr = (bundle[key] for key in ("input", "gt", "scr_reference"))
        raw, ids = bundle["gt_raw"], bundle["input_indices"]
        center, scale = bundle["center"], float(bundle["scale"])
        require(inp.shape == (2048, 3) and gt.shape == scr.shape == raw.shape == (8192, 3),
                "Wrong saved point count")
        require(inp.dtype == gt.dtype == scr.dtype == np.float32 and raw.dtype == np.float64,
                "Wrong saved point dtype")
        require(all(np.isfinite(value).all() for value in (inp, gt, scr, raw, center))
                and np.isfinite(scale) and scale > 0, "Nonfinite points or transform")
        require(ids.shape == (2048,) and np.issubdtype(ids.dtype, np.integer)
                and len(np.unique(ids)) == 2048 and ids.min() >= 0 and ids.max() < 8192,
                "Invalid input subset indices")
        require(np.array_equal(inp, gt[ids]), "Input is not the exact GT subset")
        require(len(np.unique(gt, axis=0)) == 8192, "GT has duplicate points")
        require(np.array_equal(raw[ids].mean(axis=0), center)
                and float(np.linalg.norm(raw[ids] - center, axis=1).max()) == scale,
                "Transform was not computed from Input")
        require(np.array_equal(((raw - center) / scale).astype(np.float32), gt),
                "GT uses a different normalization")
        for name, points in (("input_path", inp), ("gt_path", gt)):
            require(np.array_equal(np.loadtxt(out / row[name], dtype=np.float32), points),
                    f"XYZ/NPZ mismatch: {name}")
        vertices, faces, *details = read_obj(out / row["reference_mesh_path"])
        require(not details[-1], "Reference mesh parse error")
        references = bundle["reference_face_source_ids_1based"]
        source_ids = bundle["gt_source_face_ids_1based"]
        local_ids = np.searchsorted(references, source_ids)
        require((local_ids < len(references)).all()
                and np.array_equal(references[local_ids], source_ids), "Invalid source face IDs")
        bary = bundle["gt_barycentric"]
        require(bary.shape == (8192, 3) and np.isfinite(bary).all() and (bary >= 0).all()
                and np.allclose(bary.sum(axis=1), 1, rtol=0, atol=1e-14),
                "Invalid barycentric coordinates")
        require(np.array_equal((vertices[faces[local_ids]] * bary[:, :, None]).sum(axis=1), raw),
                "GT does not lie on its saved reference triangles")
    metadata = json.loads((out / row["metadata_path"]).read_text(encoding="utf-8"))
    require(metadata["split"] == job["split"] and metadata["source_obj"] == job["source_obj"],
            "Metadata source or split mismatch")


def record_path(job):
    return (Path(job["output"]) / ".sample_records" / job["sequence_id"]
            / f"fluid_mesh_{job['frame_id']:04d}.json")


def sample_job(job):
    from sample_full_boundary_test import make_sample

    try:
        result = make_sample(job)
        result["row"]["split"] = job["split"]
        if not result["success"]:
            return result
        metadata = result.pop("metadata")
        metadata["split"] = job["split"]
        out = Path(job["output"])
        write_json(out / result["row"]["metadata_path"], metadata)
        verify_pair(job, result["row"])
        result["output_sha256"] = {
            result["row"][key]: sha256(out / result["row"][key])
            for key in ("input_path", "gt_path", "bundle_path", "reference_mesh_path", "metadata_path")
        }
        write_json(record_path(job), result)
        return result
    except Exception as exc:
        return dict(success=False, row=dict(sequence_id=job["sequence_id"], frame_id=job["frame_id"],
                    split=job["split"], status="failed", source_obj=job["source_obj"],
                    error=f"{type(exc).__name__}: {exc}"))


def cached_result(job):
    path = record_path(job)
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        require(result["success"], "Incomplete sample record")
        for relative, expected in result["output_sha256"].items():
            require(sha256(Path(job["output"]) / relative) == expected, "Saved file hash mismatch")
        verify_pair(job, result["row"])
        return result
    except (ValueError, OSError, KeyError, IndexError):
        return None


def sample_split(args, split, selection, scripts, environment):
    started = time.monotonic()
    out = args.output_root / f"{split}_full_boundary_2048_8192_v1"
    require(out != args.data_root and args.data_root not in out.parents
            and out not in args.data_root.parents, "Output overlaps raw data")
    require(out != args.split_root and args.split_root not in out.parents
            and out not in args.split_root.parents, "Output overlaps split files")
    print(json.dumps(dict(phase="hash_sources", split=split, samples=len(selection["frames"]))), flush=True)
    jobs = [dict(sequence_id=row["sequence_id"], frame_id=int(row["frame_id"]), split=split,
                 source_obj=row["obj_path"], source_sha256=sha256(row["obj_path"]),
                 output=str(out), gt_count=8192, input_count=2048, scr_count=8192,
                 base_seed=args.seed, init_factor=5) for row in selection["frames"]]
    source_tree = hashlib.sha256(json.dumps(
        [(job["sequence_id"], job["frame_id"], job["source_sha256"]) for job in jobs]
    ).encode()).hexdigest()
    config = dict(protocol="full_liquid_boundary_poisson8192_randomsubset2048_v1", split=split,
                  source_data_root=str(args.data_root), split_root=str(args.split_root),
                  expected_samples=len(jobs), full_candidate_samples=selection["full_candidate_samples"],
                  diagnostic_subset=bool(args.limit), base_seed=args.seed, input_points=2048,
                  gt_points=8192, scr_reference_points=8192, poisson_init_factor=5,
                  normalization="Input centroid and max radius, shared by Input/GT/SCR",
                  seed_namespace="Existing full_boundary_test_v1 namespace, keyed by sequence/frame",
                  generator_sha256=sha256(__file__),
                  core_sha256={name: sha256(scripts / name) for name in CORE_FILES},
                  split_sha256={name: sha256(args.split_root / name) for name in
                                ("frame_assignments.csv", "split_summary.json", "train_sequences.txt",
                                 "val_sequences.txt", "test_sequences.txt")},
                  source_tree_sha256=source_tree, environment=environment)
    if out.exists():
        require(args.resume, f"Output already exists; use --resume: {out}")
        require(json.loads((out / "sampling_config.json").read_text(encoding="utf-8")) == config,
                f"Sampling config, sources or environment changed; choose a new output root: {out}")
    else:
        out.mkdir(parents=True)
        write_json(out / "sampling_config.json", config)
    write_json(out / "generation_summary.json", dict(split=split, state="running", complete=False))
    write_json(out / "verification_summary.json", dict(split=split, state="running", complete=False))
    write_csv(out / "excluded_frames.csv", selection["excluded"])
    results, pending = [], []
    for index, job in enumerate(jobs, 1):
        cached = cached_result(job) if args.resume else None
        if cached is None:
            pending.append(job)
        else:
            results.append(cached)
        if args.resume and index % 100 == 0:
            print(json.dumps(dict(phase="resume_check", split=split, checked=index,
                                  total=len(jobs), reused=len(results))), flush=True)
    print(json.dumps(dict(phase="start", split=split, expected=len(jobs),
                          reused=len(results), to_generate=len(pending), output=str(out))), flush=True)
    executor = ProcessPoolExecutor(max_workers=args.workers, initializer=load_core,
                                   initargs=(str(scripts),), mp_context=multiprocessing.get_context("spawn"))
    active, iterator = {}, iter(pending)
    try:
        for _ in range(min(len(pending), args.workers * 2)):
            job = next(iterator)
            active[executor.submit(sample_job, job)] = job
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                active.pop(future)
                result = future.result()
                results.append(result)
                if not result["success"]:
                    print(json.dumps(dict(phase="sample_failed", **result["row"])), flush=True)
                if len(results) % 20 == 0 or len(results) == len(jobs):
                    print(json.dumps(dict(phase="sampling", split=split, done=len(results),
                                          total=len(jobs), seconds=round(time.monotonic() - started, 1))), flush=True)
                job = next(iterator, None)
                if job is not None:
                    active[executor.submit(sample_job, job)] = job
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    results.sort(key=lambda item: (item["row"]["sequence_id"], item["row"]["frame_id"]))
    good = [item for item in results if item["success"]]
    bad = [item for item in results if not item["success"]]
    write_csv(out / "sample_manifest.csv", [item["row"] for item in results])
    write_csv(out / "failures.csv", [item["row"] for item in bad])
    write_csv(out / "component_sampling.csv", [row for item in good for row in item["components"]])
    write_csv(out / "normal_orientation_sampling.csv", [row for item in good for row in item["orientations"]])
    counts = Counter(item["row"]["sequence_id"] for item in good)
    write_csv(out / "sequence_summary.csv", [dict(sequence_id=seq, success=count)
                                            for seq, count in sorted(counts.items())])
    complete = not bad and len(good) == len(jobs)
    summary = dict(split=split, state="completed" if complete else "failed", expected=len(jobs),
                   success=len(good), failed=len(bad), complete=complete,
                   full_split_complete=complete and not args.limit, diagnostic_subset=bool(args.limit),
                   excluded_empty_frames=len(selection["excluded"]), sequence_count=len(counts),
                   elapsed_seconds=round(time.monotonic() - started, 2), output=str(out))
    write_json(out / "verification_summary.json", dict(
        split=split, diagnostic_subset=bool(args.limit),
        checked_samples=len(good), failed_samples=len(bad), complete=complete,
        checks=["source_sha256", "split_membership", "point_counts_and_finite_values",
                "unique_GT_and_input_indices", "exact_input_subset", "input_derived_normalization",
                "XYZ_NPZ_readback", "exact_mesh_barycentric_provenance", "saved_file_hashes"]))
    write_json(out / "generation_summary.json", summary)
    print(json.dumps(dict(phase="complete", **summary)), flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/home/zk/fluid_resampling/Phys-Liquid"))
    parser.add_argument("--split-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--sampling-scripts", type=Path)
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=["train", "val"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--limit", type=int, help="Diagnostic frames per split; use a separate output root")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Check paths/splits without generating point clouds")
    args = parser.parse_args()
    require(args.workers > 0 and (args.limit is None or args.limit > 0), "Workers/limit must be positive")
    require(len(args.splits) == len(set(args.splits)), "Repeated split")
    args.data_root = args.data_root.resolve()
    base = args.data_root.parent
    args.split_root = (args.split_root or base / "splits" / SPLIT_NAME).resolve()
    args.output_root = (args.output_root or base / "processed").resolve()
    scripts = (args.sampling_scripts or base / "scripts/phys_liquid_audit").resolve()
    for name in CORE_FILES:
        require((scripts / name).is_file(), f"Missing uploaded sampling core: {scripts / name}")
    selected = select_frames(args.data_root, args.split_root, args.splits, args.limit)
    for split, item in selected.items():
        print(json.dumps(dict(phase="plan", split=split, raw_frames=item["raw_frames"],
                              excluded_empty=len(item["excluded"]), samples=len(item["frames"]),
                              sequences=item["sequence_count"], diagnostic_subset=bool(args.limit),
                              output=str(args.output_root / f"{split}_full_boundary_2048_8192_v1"))), flush=True)
    if args.plan:
        return
    load_core(scripts)
    import numpy
    import scipy
    import open3d
    environment = dict(numpy=numpy.__version__, scipy=scipy.__version__, open3d=open3d.__version__)
    args.output_root.mkdir(parents=True, exist_ok=True)
    with output_lock(args.output_root / ".train_val_sampling.lock"):
        complete = [sample_split(args, split, item, scripts, environment) for split, item in selected.items()]
    if not all(complete):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
