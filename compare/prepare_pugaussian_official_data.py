"""Run the three upstream data scripts unchanged, in a separate output tree."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from retrain_common import ROOT, read_json, sha256, write_json

PROJECT = ROOT / 'compare/PU-Gaussian-main'
SCRIPTS = ('prepare_pugan.py', 'prepare_pu1k.py', 'generate_dataset.py')


def first_directory(root, candidates, required):
    found = [root / name for name in candidates if (root / name).is_dir()]
    if not found and required:
        raise FileNotFoundError('Missing mesh directory: ' + ', '.join(str(root / n) for n in candidates))
    return (found[0] if found else root / candidates[0]).resolve()


def plan(args, *, check_inputs=False):
    data, output = args.data_root.resolve(), args.output_root.resolve()
    pugan = first_directory(data, ('PUGAN/PU-GAN', 'PU-GAN', 'PUGAN'), check_inputs)
    pu1k = first_directory(data, ('PU1K/PU1K_raw_meshes', 'PU1K_raw_meshes'),
                           check_inputs and 'pu1k' in args.datasets)
    meshes = {'pugan': [p for group in ('simple', 'complex', 'medium')
                        for p in (pugan / group).glob('*.off')]}
    if 'pu1k' in args.datasets:
        meshes['pu1k'] = list((pu1k / 'train/train_meshes').glob('*.off'))
    if check_inputs:
        for name, paths in meshes.items():
            expected = 120 if name == 'pugan' else 900
            if len(paths) != expected or len({p.stem for p in paths}) != expected:
                raise ValueError(f'{name}: expected {expected} meshes with unique filenames, found {len(paths)}. '
                                 'Use the upstream directory layout; meshes are not silently regrouped.')
        for source in (pugan, pu1k, PROJECT):
            if output == source or output.is_relative_to(source):
                raise ValueError(f'Output must be separate from mesh/source directories: {output}')
    pugan_work, pu1k_work = output / 'PU-GAN', output / 'PU1K'
    dense = Path('train_pointcloud/input_2048_20X/gt_40960')
    jobs = []
    for name, script, source, work in [('pugan', 'prepare_pugan.py', pugan_work, pugan_work),
                                       ('pu1k', 'prepare_pu1k.py', pu1k, pu1k_work)]:
        if name == 'pu1k' and name not in args.datasets:
            continue
        prepare = [sys.executable, '-B', '-u', str(PROJECT / script), '--mode', 'train',
                   '--input_pts_num', '2048', '--gt_pts_num', '40960',
                   '--dataset_dir', str(source), '--save_dir', str(work)]
        # Upstream prepare_pugan.py ignores --save_dir and writes below dataset_dir.
        # Its dataset_dir is therefore an isolated tree containing only mesh links.
        jobs.append(dict(name=name + '_surface', dataset=name, kind='xyz', work=str(work), command=prepare))
        generate = [sys.executable, '-B', '-u', str(PROJECT / 'generate_dataset.py'),
                    '--dataset', name, '--num_points', '256', '--up_rate', '20',
                    '--' + name + '_input_dir', str(work / dense), '--save_dir', str(work / 'train')]
        if name == 'pu1k':
            generate += ['--pugan_h5', str(pugan_work / 'train/pugan_x20.h5')]
        jobs.append(dict(name=name + '_patches', dataset=name, kind='h5', work=str(work), command=generate))
    return dict(output_root=str(output), pugan_mesh_root=str(pugan), pu1k_mesh_root=str(pu1k),
                datasets=list(args.datasets), jobs=jobs,
                meshes={name: [str(p.resolve()) for p in paths] for name, paths in meshes.items()},
                randomness='Unmodified upstream scripts; no seed injection or glob reordering',
                purpose='Official data generation only; no model training or benchmark evaluation')


def verify_outputs(job, mesh_paths):
    import h5py
    import numpy as np
    work = Path(job['work'])
    if job['kind'] == 'xyz':
        files = []
        names = {Path(p).stem for p in mesh_paths}
        for points in (2048, 40960):
            folder = work / f'train_pointcloud/input_2048_20X/{"input" if points == 2048 else "gt"}_{points}'
            paths = list(folder.glob('*.xyz'))
            if {p.stem for p in paths} != names:
                raise ValueError(f'Incomplete upstream XYZ output: {folder}')
            for path in paths:
                values = np.loadtxt(path, dtype=np.float32, ndmin=2)
                if values.shape != (points, 3) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid upstream point cloud: {path}')
            files.extend(paths)
    else:
        path = work / f'train/{job["dataset"]}_x20.h5'
        count = 24000 if job['dataset'] == 'pugan' else 69000
        with h5py.File(path, 'r') as file:
            for size in (256, 1024, 1536, 5120):
                array = file[f'poisson_{size}']
                if array.shape != (count, size, 3) or array.dtype != np.dtype('float32'):
                    raise ValueError(f'Unexpected upstream H5 shape/dtype: {path}/{size}')
                for start in range(0, count, 128):
                    if not np.isfinite(array[start:start + 128]).all():
                        raise ValueError(f'Nonfinite upstream H5 values: {path}/{size}/{start}')
        files = [path]
    return {str(p): sha256(p) for p in files}


def run(args):
    details = plan(args, check_inputs=True)
    output = Path(details['output_root'])
    sources = {name: sha256(PROJECT / name) for name in SCRIPTS}
    inputs = {path: sha256(path) for paths in details['meshes'].values() for path in paths}
    identity = dict(plan=details, upstream_scripts_sha256=sources, mesh_sha256=inputs)
    marker = output / 'official_data_manifest.json'
    if args.resume:
        saved = read_json(marker)
        if saved['identity'] != identity:
            raise ValueError('Mesh inputs, upstream scripts, output paths or options changed since generation')
    elif output.exists():
        raise FileExistsError(f'Output already exists: {output}. Use a new directory or --resume for this entry.')
    else:
        saved = dict(identity=identity, status='preflight', completed={})

    import fcntl
    lock = ROOT / 'compare/.pugaussian-runtime/training.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another training/data preparation queue is running') from None
        # Reuse the server's checked CUDA extensions and isolated dependencies.
        from run_retraining import environment
        env = environment()
        sys.path.insert(0, str(ROOT / 'compare/.pugaussian-runtime/python'))
        if not args.resume:
            output.mkdir(parents=True, exist_ok=False)
        write_json(marker, saved)
        staged = output / 'PU-GAN'
        staged.mkdir(exist_ok=True)
        for group in ('simple', 'complex', 'medium'):
            source, target = Path(details['pugan_mesh_root']) / group, staged / group
            if source.is_dir():
                if target.is_symlink() and target.resolve() == source.resolve():
                    continue
                if target.exists() or target.is_symlink():
                    raise FileExistsError(f'Unexpected staging path: {target}')
                target.symlink_to(source, target_is_directory=True)
        try:
            for job in details['jobs']:
                # No source edits may occur between stages of a single data build.
                if {name: sha256(PROJECT / name) for name in SCRIPTS} != sources:
                    raise ValueError('Upstream data scripts changed during generation')
                completed = saved['completed'].get(job['name'])
                if completed is not None:
                    if any(not Path(p).is_file() or sha256(p) != digest for p, digest in completed.items()):
                        raise ValueError(f'Completed stage output changed: {job["name"]}')
                    print('Skipping verified stage:', job['name'], flush=True)
                    continue
                saved.update(status='running', current_stage=job['name'])
                saved.pop('error', None)
                write_json(marker, saved)
                print('OFFICIAL:', ' '.join(job['command']), flush=True)
                with (output / (job['name'] + '.log')).open('a', encoding='utf-8') as log:
                    subprocess.run(job['command'], cwd=PROJECT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, check=True)
                saved['completed'][job['name']] = verify_outputs(job, details['meshes'][job['dataset']])
                write_json(marker, saved)
            saved.update(status='completed', current_stage=None)
            write_json(marker, saved)
        except BaseException as error:
            saved.update(status='failed', error=str(error))
            write_json(marker, saved)
            raise
    print('OFFICIAL DATA READY:', output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--datasets', choices=('pugan', 'pu1k'), nargs='+', default=['pugan', 'pu1k'])
    parser.add_argument('--plan', action='store_true', help='Print commands without data generation or CUDA imports')
    parser.add_argument('--resume', action='store_true', help='Resume this entry; verify and skip completed stages')
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets):
        parser.error('Duplicate datasets')
    # The official PU1K generator appends the PU-GAN H5, so PU-GAN always runs first.
    args.datasets = ['pugan'] + (['pu1k'] if 'pu1k' in args.datasets else [])
    if args.plan:
        print(json.dumps(plan(args), indent=2, ensure_ascii=False))
    else:
        run(args)


if __name__ == '__main__':
    main()
