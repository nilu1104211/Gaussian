"""Build isolated Linux dependencies for PSCU, PU-DT and PU-GAT.

Preserves the active torch/NumPy installation and the old training runtimes.
--install --create-toolchain creates a private CUDA 12.1 / GCC 11 prefix,
builds the supplied native operators, then runs operator/model smoke checks.
This does not create a formal training run or modify model/loss definitions.
"""
import argparse
from contextlib import contextmanager, ExitStack
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import site
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT/'compare/.physliquid-runtime/added_networks'
TARGET = RUNTIME/'python'
TOOLCHAIN = RUNTIME/'toolchain'
BUILD = RUNTIME/'build'
SMALL_PACKAGES = ['ninja==1.11.1.4', 'tensorboardX==2.6.2.2', 'easydict==1.13',
                  'transforms3d==0.4.2', 'opencv-python-headless==4.10.0.84']
CUDA_PACKAGES = ['cuda-nvcc=12.1.105', 'cuda-cudart-dev=12.1.105',
                 'cuda-cccl=12.1.109', 'gxx_linux-64=11']
CHANNELS = ['--override-channels', '--strict-channel-priority',
            '-c', 'nvidia/label/cuda-12.1.1', '-c', 'conda-forge']
MODEL_EXTENSIONS = {'PSCU': ['pointnet2_ops._ext'],
                    'PU-DT': ['pointnet2_ops._ext', 'emd', 'knn'],
                    'PU-GAT': ['pointnet2._ext', 'emd_cuda', 'knn']}

@contextmanager
def training_lock(wait=False):
    """Wait before imports, compilation or runtime mutation if training is active."""
    from sample_train_val import output_lock
    lock = ROOT/'compare/.pugaussian-runtime/training.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        waiting = False
        while True:
            try:
                stack.enter_context(output_lock(lock))
                break
            except OSError as exc:
                if not wait or exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if not waiting:
                    print('Waiting for current training to finish; dependency installation has not started.', flush=True)
                    waiting = True
                time.sleep(15)
        yield

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run(command, env=None):
    print('+ '+shlex.join([str(value) for value in command]), flush=True)
    subprocess.run([str(value) for value in command], env=env, check=True)

def runtime_environment():
    env = dict(os.environ)
    paths = [TARGET, ROOT/'compare/.pugaussian-runtime/python', ROOT/'compare/.physliquid-runtime/python']
    additions = [str(path) for path in paths if path.is_dir()]
    env['PYTHONPATH'] = os.pathsep.join(additions + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    env['PATH'] = str(TARGET/'bin')+os.pathsep+env.get('PATH', '')
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MAX_JOBS='2')
    return env

def conda_executable():
    executable = os.environ.get('CONDA_EXE') or shutil.which('conda')
    if not executable:
        raise RuntimeError('Conda executable not found. Activate scdata-v3 first.')
    return executable

def toolchain_command(action, packages):
    if action not in ('create', 'install'):
        raise ValueError('Unsupported toolchain action')
    return [conda_executable(), action, '-y', '--prefix', str(TOOLCHAIN), *CHANNELS, *packages]

def header_directories(prefix):
    directories = [prefix/'include', prefix/'targets/x86_64-linux/include']
    for root in [Path(value) for value in site.getsitepackages()]+[TARGET]:
        nvidia = root/'nvidia'
        if nvidia.is_dir():
            directories.extend(sorted(nvidia.glob('*/include')))
    return [path for path in directories if path.is_dir()]

def configure_toolchain(create, env, torch):
    prefix = TOOLCHAIN
    nvcc = prefix/'bin/nvcc'
    if not nvcc.is_file():
        if not create:
            raise RuntimeError('Private nvcc not found; run with --install --create-toolchain.')
        if shutil.disk_usage(ROOT).free < 4*1024**3:
            raise RuntimeError('Less than 4 GiB free on the project volume; free space before installing the compiler.')
        if prefix.exists() and not (prefix/'conda-meta').is_dir():
            raise RuntimeError(f'Non-Conda directory already exists: {prefix}; no directory is deleted automatically.')
        run(toolchain_command('install' if prefix.exists() else 'create', CUDA_PACKAGES))
    if not str(torch.version.cuda).startswith('12.1'):
        raise RuntimeError(f'This pinned setup targets torch CUDA 12.1; found {torch.version.cuda}.')
    version = subprocess.check_output([str(nvcc), '--version'], text=True)
    if not re.search(r'release 12\.1\b', version):
        raise RuntimeError(f'Private nvcc does not match CUDA 12.1: {version}')
    gcc = prefix/'bin/x86_64-conda-linux-gnu-gcc'
    gxx = prefix/'bin/x86_64-conda-linux-gnu-g++'
    if not gxx.is_file():
        gxx = prefix/'bin/x86_64-conda-linux-gnu-c++'
    if not (gcc.is_file() and gxx.is_file()):
        raise RuntimeError(f'Private GCC/G++ compiler missing under {prefix}/bin')
    env.update(CUDA_HOME=str(prefix), CUDA_PATH=str(prefix), CC=str(gcc), CXX=str(gxx),
               CUDAHOSTCXX=str(gxx), PATH=str(prefix/'bin')+os.pathsep+env['PATH'])
    arch = torch.cuda.get_device_capability(0)
    env['TORCH_CUDA_ARCH_LIST'] = f'{arch[0]}.{arch[1]}'
    required = {'cuda_runtime.h':'cuda-cudart-dev', 'cublas_v2.h':'libcublas-dev',
                'cusparse.h':'libcusparse-dev', 'cusolverDn.h':'libcusolver-dev',
                'curand_kernel.h':'libcurand-dev'}
    includes = header_directories(prefix)
    missing = {header:package for header,package in required.items()
               if not any((directory/header).is_file() for directory in includes)}
    if missing:
        if not create:
            raise RuntimeError(f'CUDA development headers missing: {missing}')
        run(toolchain_command('install', sorted(set(missing.values()))))
        includes = header_directories(prefix)
        absent = [header for header in required if not any((directory/header).is_file() for directory in includes)]
        if absent:
            raise RuntimeError(f'CUDA headers still missing: {absent}')
    return dict(prefix=str(prefix), nvcc_version=version.strip(), gcc=str(gcc), gxx=str(gxx),
                arch=env['TORCH_CUDA_ARCH_LIST'], includes=[str(path) for path in includes])

def copy_package(source, destination):
    def unchanged_copy(src, dst):
        if not Path(dst).is_file() or Path(src).read_bytes() != Path(dst).read_bytes():
            shutil.copy2(src, dst)
        return dst
    shutil.copytree(source, destination, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', 'build', 'dist', '_ext', '*.so', '*.pyd', '*.o'),
                    copy_function=unchanged_copy)
    if not (destination/'__init__.py').exists():
        (destination/'__init__.py').write_text('', encoding='utf-8')

def stage_sources():
    pscu = ROOT/'n_compare/PSCU-main/pointnet2_ops_lib/pointnet2_ops'
    gat = ROOT/'n_compare/PU-GAT-main/pointnet2'
    knn = HERE/'vendor/knn_cuda'
    manifest = json.loads((knn/'SOURCE.json').read_text())
    for relative, expected in manifest['sha256'].items():
        content = (knn/relative).read_bytes()
        if expected not in (hashlib.sha256(content).hexdigest(),
                            hashlib.sha256(content.replace(b'\r\n', b'\n')).hexdigest()):
            raise RuntimeError(f'Pinned KNN source hash mismatch: {relative}')
    copy_package(pscu, TARGET/'pointnet2_ops')
    copy_package(gat, TARGET/'pointnet2')
    copy_package(knn, TARGET/'knn_cuda')
    wrapper = TARGET/'knn_cuda/__init__.py'
    content = wrapper.read_text(encoding='utf-8')
    if content.count('_knn = load_cpp_ext("knn")') != 1:
        raise RuntimeError('Unexpected pinned KNN loader; refusing an unreviewed rewrite')
    wrapper.write_text(content.replace('_knn = load_cpp_ext("knn")',
        'import knn as _knn  # Built once by setup_added_networks.py; native KNN API unchanged.'), encoding='utf-8')
    manifest['installed_wrapper_change'] = 'Load the prebuilt knn extension; no first-import JIT build.'
    return manifest

def extension_specs(includes):
    pscu = TARGET/'pointnet2_ops/_ext-src'
    gat = TARGET/'pointnet2/_ext_src'
    dt = ROOT/'n_compare/PU-DT-main/emd_module'
    emd_gat = ROOT/'n_compare/PU-GAT-main/upsampling/loss/earth_movers_distance'
    knn = TARGET/'knn_cuda/csrc/cuda'
    def sources(folder):
        return [str(path) for path in sorted(folder.iterdir()) if path.suffix in ('.cpp', '.cu')]
    definitions = [
        ('pointnet2_ops._ext', sources(pscu/'src'), [str(pscu/'include')]),
        ('pointnet2._ext', sources(gat/'src'), [str(gat/'include')]),
        ('emd', [str(dt/'emd.cpp'), str(dt/'emd_cuda.cu')], []),
        ('emd_cuda', [str(emd_gat/'emd.cpp'), str(emd_gat/'emd_kernel.cu')], []),
        ('knn', [str(knn/'knn.cpp'), str(knn/'knn.cu')], [])]
    return [dict(name=name, sources=files, include_dirs=paths+includes)
            for name,files,paths in definitions]

def render_setup(specs):
    return ('from setuptools import setup\n'
            'from torch.utils.cpp_extension import BuildExtension, CUDAExtension\n'
            f'specs = {specs!r}\n'
            'setup(name="fluid_added_native_ops", version="0.1", packages=[],\n'
            ' ext_modules=[CUDAExtension(**spec, extra_compile_args={"cxx":["-O2"],"nvcc":["-O2"]}) for spec in specs],\n'
            ' cmdclass={"build_ext":BuildExtension.with_options(use_ninja=True)})\n')

def stage_colliding_sources(spec):
    """Give same-stem C++/CUDA files distinct Unix object targets.

    BuildExtension uses distutils object_filenames for setup.py builds, which
    maps both knn.cpp and knn.cu to knn.o. Stage byte-identical copies only for
    collisions; leave the pinned vendor files and installed wrappers intact.
    """
    groups = {}
    for source in spec['sources']:
        key = str(Path(source).resolve().with_suffix(''))
        groups.setdefault(key, []).append(source)
    collisions = {source for values in groups.values() if len(values) > 1 for source in values}
    if not collisions:
        return spec, []
    directory = BUILD/'sources'/spec['name'].replace('.', '_')
    directory.mkdir(parents=True, exist_ok=True)
    files, includes, staged = [], list(spec['include_dirs']), []
    for index, source in enumerate(spec['sources']):
        original = Path(source)
        if source not in collisions:
            files.append(source)
            continue
        suffix = original.suffix
        destination = directory/f'{index:03d}_{original.stem}_{suffix[1:]}{suffix}'
        if not destination.is_file() or destination.read_bytes() != original.read_bytes():
            shutil.copy2(original, destination)
        files.append(str(destination))
        includes.append(str(original.resolve().parent))
        staged.append(dict(original=str(original), build_source=str(destination), sha256=sha(original)))
    return dict(spec, sources=files, include_dirs=list(dict.fromkeys(includes))), staged

def build_extension(spec, env):
    spec, staged = stage_colliding_sources(spec)
    label = spec['name'].replace('.', '_')
    setup = BUILD/f'setup-{label}.py'
    setup.write_text(render_setup([spec]), encoding='utf-8')
    log = BUILD/f'build-{label}.log'
    command = [sys.executable, str(setup), 'build_ext', '--build-lib', str(TARGET),
               '--build-temp', str(BUILD/'objects')]
    print('+ '+shlex.join(command), flush=True)
    with log.open('w', encoding='utf-8') as stream:
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, errors='replace', bufsize=1)
        for line in process.stdout:
            print(line, end='', flush=True)
            stream.write(line)
        code = process.wait()
    if code:
        raise RuntimeError(f"{spec['name']} build failed; first compiler errors are in {log}")
    return dict(passed=True, log=str(log), staged_sources=staged)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', action='store_true')
    parser.add_argument('--create-toolchain', action='store_true')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--models', nargs='+', choices=list(MODEL_EXTENSIONS), default=list(MODEL_EXTENSIONS))
    parser.add_argument('--allow-partial', action='store_true', help='Continue with models that pass when another model fails')
    parser.add_argument('--wait-for-training', action='store_true',
                        help='Wait for the active training queue before installing or using CUDA')
    args = parser.parse_args()
    if args.plan or not args.install:
        print(json.dumps(dict(action='plan_only', active_environment_modified=False,
            runtime=str(RUNTIME), python_target=str(TARGET), private_toolchain=str(TOOLCHAIN),
            cuda_packages=CUDA_PACKAGES, small_packages=SMALL_PACKAGES,
            models=args.models, operators=list(dict.fromkeys(name for model in args.models for name in MODEL_EXTENSIONS[model])),
            final_checks=args.models, formal_training_started=False), indent=2))
        return
    if sys.platform != 'linux':
        raise RuntimeError('Run installation on the Linux server in scdata-v3. --plan works on other platforms.')
    with training_lock(args.wait_for_training):
        install(args)

def install(args):
    TARGET.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    env = runtime_environment()
    sys.path[:0] = [str(TARGET), str(ROOT/'compare/.pugaussian-runtime/python'), str(ROOT/'compare/.physliquid-runtime/python')]
    import torch
    import numpy as np
    initial = dict(torch=str(torch.__version__), torch_file=torch.__file__, numpy=np.__version__, numpy_file=np.__file__)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in the active Python environment')
    report = dict(state='installing', initial=initial, runtime=str(RUNTIME), formal_training_started=False,
        native_training_protocol_validated=False, training_source_review_notes=[
            'PSCU uses a different native input-size/data pipeline; it is not automatically attached to the old 256-point patch queue.',
            'PU-DT supplied CLI omits extraction and defaults to an unsupported up_module; synthetic smoke explicitly uses the implemented dual/ps branches.',
            'PU-GAT original G_scheduler is bound to optimizer_D; this setup does not change optimizer/scheduler behavior.',
            'PU-GAT uniform-loss FPS input layout needs separate training-protocol review.'])
    def save():
        (RUNTIME/'setup-report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    save()
    try:
        install_selected(args, env, torch, report, save)
    except BaseException as exc:
        report.update(state='failed', error=f'{type(exc).__name__}: {exc}')
        save()
        raise

def install_selected(args, env, torch, report, save):
        report['toolchain'] = configure_toolchain(args.create_toolchain, env, torch)
        run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps',
             '--only-binary=:all:', '--upgrade', '--target', str(TARGET), *SMALL_PACKAGES], env)
        run([sys.executable, '-c',
             'import cv2,easydict,transforms3d,tensorboardX,ninja,torchvision; print("SMALL_DEPENDENCY_IMPORTS_PASSED")'], env)
        report['knn_source'] = stage_sources()
        specs = {spec['name']:spec for spec in extension_specs(report['toolchain']['includes'])}
        built, statuses = {}, {}
        for model in args.models:
            try:
                for name in MODEL_EXTENSIONS[model]:
                    if name not in built:
                        try:
                            built[name] = build_extension(specs[name], env)
                        except Exception as exc:
                            built[name] = dict(passed=False, error=str(exc))
                    if not built[name]['passed']:
                        raise RuntimeError(built[name]['error'])
                run([sys.executable, '-B', '-u', str(HERE/'smoke_added_networks.py'),
                     '--model', 'operators', '--for-model', model], env)
                run([sys.executable, '-B', '-u', str(HERE/'smoke_added_networks.py'), '--model', model], env)
                statuses[model] = dict(passed=True)
                print(f'MODEL_ENVIRONMENT_PASSED {model}', flush=True)
            except Exception as exc:
                statuses[model] = dict(passed=False, error=f'{type(exc).__name__}: {exc}')
                print(f'MODEL_ENVIRONMENT_FAILED {model}: {exc}', flush=True)
            report.update(state='checking_models', operators=built, models=statuses)
            save()
        run([sys.executable, '-B', str(HERE/'check_added_networks.py'),
             '--output', str(RUNTIME/'preflight-after-install.json')], env)
        verification = subprocess.check_output([sys.executable, '-c',
            'import json,torch,numpy;print(json.dumps(dict(torch=str(torch.__version__),torch_file=torch.__file__,numpy=numpy.__version__,numpy_file=numpy.__file__)))'],
            env=env, text=True)
        report['after'] = json.loads(verification)
        if report['after'] != report['initial']:
            raise RuntimeError('Active torch or NumPy installation changed')
        passed = [model for model,status in statuses.items() if status['passed']]
        failed = [model for model,status in statuses.items() if not status['passed']]
        report.update(state='completed' if not failed else 'partial', ready_models=passed, failed_models=failed,
            native_operator_and_model_smoke_passed=not failed,
            active_torch_numpy_unchanged=True,
            fluid_training_entry_available=(HERE/'train_added.py').is_file(),
            real_data_smoke_required_before_formal_training=True)
        save()
        if not passed or (failed and not args.allow_partial):
            raise RuntimeError(f'Model checks incomplete: ready={passed}, failed={failed}. Other model records have been retained.')
        print('ADDED_NETWORK_ENVIRONMENT_CHECKS_PASSED' if not failed else
              'ADDED_NETWORK_ENVIRONMENT_PARTIAL '+json.dumps(passed), flush=True)
        print('Environment and synthetic smoke only; formal fluid training has not started.', flush=True)

if __name__ == '__main__':
    main()
