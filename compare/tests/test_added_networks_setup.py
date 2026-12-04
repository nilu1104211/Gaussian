"""Setup isolation, source pinning and generated compiler configuration."""
import ast
from contextlib import contextmanager
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

FILE = Path(__file__).resolve().parents[1]/'phys_liquid/setup_added_networks.py'
SPEC = importlib.util.spec_from_file_location('added_network_setup_under_test', FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

class SetupTests(unittest.TestCase):
    def test_wait_retries_busy_training_lock_before_entering_body(self):
        events = []
        @contextmanager
        def lock(path):
            events.append('acquire')
            if events == ['acquire']:
                raise BlockingIOError(errno.EAGAIN,'busy')
            try:
                yield
            finally:
                events.append('release')
        with tempfile.TemporaryDirectory() as folder,patch.object(MODULE,'ROOT',Path(folder)), \
             patch.dict(sys.modules,{'sample_train_val':SimpleNamespace(output_lock=lock)}), \
             patch.object(MODULE.time,'sleep') as sleep:
            with MODULE.training_lock(wait=True):
                events.append('install')
        self.assertEqual(events,['acquire','acquire','install','release'])
        sleep.assert_called_once_with(15)

    def test_busy_lock_without_wait_fails_immediately(self):
        @contextmanager
        def lock(path):
            raise BlockingIOError(errno.EAGAIN,'busy')
            yield
        with tempfile.TemporaryDirectory() as folder,patch.object(MODULE,'ROOT',Path(folder)), \
             patch.dict(sys.modules,{'sample_train_val':SimpleNamespace(output_lock=lock)}), \
             patch.object(MODULE.time,'sleep') as sleep:
            with self.assertRaises(BlockingIOError):
                with MODULE.training_lock(wait=False):
                    self.fail('Must not install while busy')
        sleep.assert_not_called()

    def test_wait_does_not_retry_installation_errors(self):
        events = []
        @contextmanager
        def lock(path):
            events.append('acquire')
            try:
                yield
            finally:
                events.append('release')
        with tempfile.TemporaryDirectory() as folder,patch.object(MODULE,'ROOT',Path(folder)), \
             patch.dict(sys.modules,{'sample_train_val':SimpleNamespace(output_lock=lock)}), \
             patch.object(MODULE.time,'sleep') as sleep:
            with self.assertRaises(BlockingIOError):
                with MODULE.training_lock(wait=True):
                    raise BlockingIOError(errno.EAGAIN,'installation failure')
        self.assertEqual(events,['acquire','release'])
        sleep.assert_not_called()

    def test_install_entrypoint_acquires_lock_before_initialization(self):
        events = []
        @contextmanager
        def lock(wait):
            self.assertTrue(wait)
            events.append('lock')
            try:
                yield
            finally:
                events.append('release')
        with patch.object(sys,'argv',['setup_added_networks.py','--install','--wait-for-training']), \
             patch.object(sys,'platform','linux'),patch.object(MODULE,'training_lock',side_effect=lock), \
             patch.object(MODULE,'install',side_effect=lambda args:events.append('install')):
            MODULE.main()
        self.assertEqual(events,['lock','install','release'])

    def test_same_stem_cpp_cuda_have_distinct_unix_object_files(self):
        # Exercise the same Unix object-name mapping used by setup.py, rather
        # than JIT's different .cuda.o mapping. No CUDA compiler is needed.
        from setuptools._distutils.unixccompiler import UnixCCompiler
        compiler = UnixCCompiler()
        compiler.src_extensions = [*compiler.src_extensions, '.cu']
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cpp, cuda = root/'knn.cpp', root/'knn.cu'
            cpp.write_bytes(b'// original bindings\n')
            cuda.write_bytes(b'// original kernel\n')
            spec = dict(name='knn',sources=[str(cpp),str(cuda)],include_dirs=['existing/include'])
            old_objects = compiler.object_filenames(spec['sources'], output_dir=str(root/'objects'))
            self.assertEqual(old_objects[0],old_objects[1])
            with patch.object(MODULE,'BUILD',root/'build'):
                actual, staged = MODULE.stage_colliding_sources(spec)
                again, _ = MODULE.stage_colliding_sources(spec)
            objects = compiler.object_filenames(actual['sources'],output_dir=str(root/'objects'))
            self.assertEqual(len(objects),len(set(objects)))
            self.assertEqual(actual,again)
            self.assertEqual(spec['sources'],[str(cpp),str(cuda)])
            self.assertEqual(len(staged),2)
            for old,new in zip(spec['sources'],actual['sources']):
                self.assertEqual(Path(old).read_bytes(),Path(new).read_bytes())
            self.assertIn(str(root.resolve()),actual['include_dirs'])

    def test_noncolliding_sources_keep_original_build_paths(self):
        spec = dict(name='emd',sources=['/source/emd.cpp','/source/emd_cuda.cu'],include_dirs=[])
        actual, staged = MODULE.stage_colliding_sources(spec)
        self.assertIs(actual,spec)
        self.assertEqual(staged,[])

    def test_knn_build_uses_staged_copies_of_pinned_sources(self):
        vendor = MODULE.HERE/'vendor/knn_cuda/csrc/cuda'
        spec = dict(name='knn',sources=[str(vendor/'knn.cpp'),str(vendor/'knn.cu')],include_dirs=[])
        with tempfile.TemporaryDirectory() as folder:
            build = Path(folder)/'build'
            process = SimpleNamespace(stdout=[],wait=lambda:0)
            with patch.object(MODULE,'BUILD',build),patch.object(MODULE.subprocess,'Popen',return_value=process):
                report = MODULE.build_extension(spec,{})
            tree = ast.parse((build/'setup-knn.py').read_text(encoding='utf-8'))
            assignment = next(node for node in tree.body if isinstance(node,ast.Assign)
                              and any(isinstance(target,ast.Name) and target.id=='specs' for target in node.targets))
            rendered = ast.literal_eval(assignment.value)[0]
            self.assertEqual(len(report['staged_sources']),2)
            self.assertNotEqual(Path(rendered['sources'][0]).stem,Path(rendered['sources'][1]).stem)
            for original,staged in zip(spec['sources'],rendered['sources']):
                self.assertEqual(Path(original).read_bytes(),Path(staged).read_bytes())
            self.assertTrue(report['passed'])

    def test_all_installs_have_a_private_prefix_or_target(self):
        with patch.object(MODULE, 'conda_executable', return_value='/example/conda'):
            command = MODULE.toolchain_command('create', MODULE.CUDA_PACKAGES)
        self.assertEqual(command[command.index('--prefix')+1], str(MODULE.TOOLCHAIN))
        self.assertNotIn('-n', command)
        self.assertNotIn('torch', MODULE.CUDA_PACKAGES)
        self.assertTrue(all(not item.startswith(('torch', 'numpy')) for item in MODULE.SMALL_PACKAGES))

    def test_runtime_environment_does_not_mutate_parent(self):
        with patch.dict(os.environ, {'PATH':'/original/bin', 'PYTHONPATH':'/original/modules'}, clear=True):
            before = dict(os.environ)
            env = MODULE.runtime_environment()
            self.assertEqual(dict(os.environ), before)
        self.assertEqual(env['MAX_JOBS'], '2')
        self.assertTrue(env['PATH'].startswith(str(MODULE.TARGET/'bin')))

    def test_compiler_plan_contains_separate_emd_implementations(self):
        with patch.object(MODULE, 'TARGET', MODULE.ROOT/'n_compare/PSCU-main/pointnet2_ops_lib'):
            # Source folders are created by stage_sources; just inspect generated
            # setup syntax independently from any CUDA compiler or installation.
            source = MODULE.render_setup([
                dict(name='emd', sources=['auction.cpp', 'auction.cu'], include_dirs=[]),
                dict(name='emd_cuda', sources=['approxmatch.cpp', 'approxmatch.cu'], include_dirs=[])])
        tree = ast.parse(source)
        self.assertIsInstance(tree, ast.Module)
        self.assertIn("'emd'", source)
        self.assertIn("'emd_cuda'", source)

    def test_pinned_knn_source_is_intact(self):
        root = MODULE.HERE/'vendor/knn_cuda'
        manifest = json.loads((root/'SOURCE.json').read_text())
        self.assertEqual(manifest['revision'], '8b21dbfc86988f56588a5ed8ca3cc354122c5656')
        for name, expected in manifest['sha256'].items():
            content = (root/name).read_bytes().replace(b'\r\n', b'\n')
            self.assertEqual(hashlib.sha256(content).hexdigest(), expected, name)

    def test_failed_extension_does_not_block_independent_models(self):
        initial = dict(torch='unchanged',numpy='unchanged')
        report = dict(initial=initial)
        args = SimpleNamespace(create_toolchain=False,models=['PU-GAT','PSCU','PU-DT'],allow_partial=True)
        names = set(name for values in MODULE.MODEL_EXTENSIONS.values() for name in values)
        built = []
        def build(spec,env):
            built.append(spec['name'])
            if spec['name']=='emd_cuda':raise RuntimeError('Expected compiler failure')
            return dict(passed=True)
        with patch.object(MODULE,'configure_toolchain',return_value=dict(includes=[])), \
             patch.object(MODULE,'stage_sources',return_value={}), \
             patch.object(MODULE,'extension_specs',return_value=[dict(name=n) for n in names]), \
             patch.object(MODULE,'build_extension',side_effect=build),patch.object(MODULE,'run'), \
             patch.object(MODULE.subprocess,'check_output',return_value=json.dumps(initial)):
            MODULE.install_selected(args,{},None,report,lambda:None)
        self.assertEqual(report['ready_models'],['PSCU','PU-DT'])
        self.assertEqual(report['failed_models'],['PU-GAT'])
        self.assertEqual(built.count('pointnet2_ops._ext'),1)

if __name__ == '__main__':
    unittest.main()
