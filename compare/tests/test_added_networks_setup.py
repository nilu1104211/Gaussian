"""Setup isolation, source pinning and generated compiler configuration."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

FILE = Path(__file__).resolve().parents[1]/'phys_liquid/setup_added_networks.py'
SPEC = importlib.util.spec_from_file_location('added_network_setup_under_test', FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

class SetupTests(unittest.TestCase):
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
