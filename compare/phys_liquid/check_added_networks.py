"""Read-only server preflight for PSCU, PU-DT and PU-GAT.

Inspect native-module specs without executing package initializers: some of
these packages start a CUDA compilation as a side effect of ordinary import.
This does not install packages, compile operators, or launch a training job.
"""
import argparse
import hashlib
import importlib.machinery
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = ROOT/'compare/.physliquid-runtime/added_networks'

def find_without_import(name, search_path=None):
    """Walk module search paths without importing parent packages."""
    search = list(sys.path if search_path is None else search_path)
    spec = None
    parts = name.split('.')
    for index, part in enumerate(parts):
        spec = importlib.machinery.PathFinder.find_spec('.'.join(parts[:index+1]), search)
        if spec is None:
            return None
        if index < len(parts)-1:
            if spec.submodule_search_locations is None:
                return None
            search = list(spec.submodule_search_locations)
    return spec

def inspect_module(name):
    spec = find_without_import(name)
    if spec is None:
        return dict(present=False)
    origin = spec.origin
    binary = isinstance(spec.loader, importlib.machinery.ExtensionFileLoader)
    return dict(present=True, origin=origin, compiled_binary=binary)

def command_version(executable):
    if not executable:
        return None
    result = subprocess.run([executable, '--version'], capture_output=True, text=True,
                            errors='replace', timeout=15)
    return dict(returncode=result.returncode, output=(result.stdout+result.stderr).strip())

def smoke_record_valid(path, torch_version):
    """A saved PASS applies only to the same native binaries and Python sources."""
    try:
        record = json.loads(Path(path).read_text(encoding='utf-8'))
        if (not record.get('passed') or record.get('torch') != torch_version
                or not record.get('native_binary_sha256') or not record.get('source_sha256')):
            return False
        for name, expected in record['native_binary_sha256'].items():
            spec = find_without_import(name)
            if spec is None or not isinstance(spec.loader, importlib.machinery.ExtensionFileLoader):
                return False
            if hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest() != expected:
                return False
        for relative, expected in record['source_sha256'].items():
            source = (ROOT/relative).resolve()
            if ROOT not in source.parents or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    paths = [RUNTIME/'python', ROOT/'compare/.pugaussian-runtime/python',
             ROOT/'compare/.physliquid-runtime/python']
    sys.path[:0] = [str(path) for path in paths if path.is_dir()]
    report = dict(read_only=True, packages_installed=False, cuda_compiled=False,
        training_started=False, platform=platform.platform(), python=sys.version,
        executable=sys.executable, runtime_search_paths=[str(path) for path in paths],
        nvcc=shutil.which('nvcc'), cxx=shutil.which('c++') or shutil.which('g++') or shutil.which('cl'),
        CUDA_HOME_environment=os.environ.get('CUDA_HOME'),
        existing_training_lock=str(ROOT/'compare/.pugaussian-runtime/training.lock'))
    try:
        import torch
        report['torch'] = dict(version=str(torch.__version__), cuda=torch.version.cuda,
                              location=torch.__file__, cuda_available=torch.cuda.is_available())
        if torch.cuda.is_available():
            report['torch']['gpus'] = [dict(index=index, name=torch.cuda.get_device_name(index),
                capability=list(torch.cuda.get_device_capability(index))) for index in range(torch.cuda.device_count())]
        include = Path(torch.__file__).parent/'include'
        report['torch_headers'] = {name:(include/name).is_file() for name in
                                  ('THC/THC.h', 'c10/cuda/CUDAException.h')}
    except Exception as exc:
        report['torch'] = dict(error=f'{type(exc).__name__}: {exc}')
    report['nvcc_version'] = command_version(report['nvcc'])
    report['cxx_version'] = command_version(report['cxx'])
    dependencies = ['numpy', 'scipy', 'h5py', 'open3d', 'einops', 'torchvision', 'cv2',
                    'PIL', 'matplotlib', 'sklearn', 'tqdm', 'tensorboard', 'tensorboardX',
                    'easydict', 'transforms3d', 'ninja', 'knn_cuda',
                    'pointops_cuda', 'chamfer_3D', 'pointnet2_ops', 'pointnet2_ops._ext',
                    'pointnet2', 'pointnet2._ext', 'emd', 'emd_cuda', 'knn']
    report['modules'] = {name:inspect_module(name) for name in dependencies}
    report['distribution_versions'] = {}
    for name in ('torch', 'numpy', 'open3d', 'torchvision', 'tensorboardX', 'easydict',
                 'transforms3d', 'KNN-CUDA', 'pointnet2-ops'):
        try:
            report['distribution_versions'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    required = {
        'PSCU': ['chamfer_3D', 'pointnet2_ops._ext', 'tensorboardX', 'easydict', 'transforms3d', 'cv2'],
        'PU-DT': ['chamfer_3D', 'pointnet2_ops._ext', 'knn_cuda', 'knn', 'emd', 'tensorboard'],
        'PU-GAT': ['chamfer_3D', 'pointnet2._ext', 'knn_cuda', 'knn', 'emd_cuda', 'torchvision']}
    native_binaries = {'chamfer_3D', 'pointnet2_ops._ext', 'pointnet2._ext', 'emd', 'emd_cuda', 'knn'}
    report['models'] = {model:dict(missing=[name for name in names if not report['modules'][name]['present']
        or (name in native_binaries and not report['modules'][name].get('compiled_binary'))],
        import_and_cuda_execution_verified=smoke_record_valid(RUNTIME/f'smoke-operators-{model}.json', report['torch'].get('version'))
            and smoke_record_valid(RUNTIME/f'smoke-{model}.json', report['torch'].get('version')),
        fluid_training_entry_available=(ROOT/'compare/phys_liquid/train_added.py').is_file(),
        real_data_smoke_required_before_formal_training=True)
        for model,names in required.items()}
    report['notes'] = ['Module presence does not establish successful CUDA execution.',
        'No knn_cuda/pointnet2 package initialization is executed by this preflight.',
        'Keep the existing torch/numpy environment; install additions only after reviewing missing items.',
        'The original KNN URL is unavailable; setup_added_networks.py uses the vendored pinned fork, with operator reference checks.',
        'train_added.py integrates these three models separately; every model must pass its own real-data smoke before formal training.',
        'PSCU uses whole 2048/8192 frames; PU-DT and PU-GAT use 256/1024 patches with native augmentation.']
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
