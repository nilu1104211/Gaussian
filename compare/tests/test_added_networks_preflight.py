"""A dependency check must not execute native-package import/JIT code."""
import importlib.util
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

FILE = Path(__file__).resolve().parents[1]/'phys_liquid/check_added_networks.py'
SPEC = importlib.util.spec_from_file_location('added_network_preflight', FILE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

class ModuleDiscoveryTests(unittest.TestCase):
    def test_nested_package_is_found_without_running_initializer(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder)/'dangerous_native_package'
            package.mkdir()
            (package/'__init__.py').write_text("raise RuntimeError('initializer must not run')")
            (package/'_ext.py').write_text("raise RuntimeError('extension must not run')")
            found = MODULE.find_without_import('dangerous_native_package._ext', [folder])
            self.assertEqual(Path(found.origin), package/'_ext.py')

    def test_missing_submodule_does_not_execute_package(self):
        with tempfile.TemporaryDirectory() as folder:
            package = Path(folder)/'dangerous_native_package'
            package.mkdir()
            (package/'__init__.py').write_text("raise RuntimeError('initializer must not run')")
            self.assertIsNone(MODULE.find_without_import('dangerous_native_package._ext', [folder]))

    def test_plain_module_has_no_submodules(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'plain.py').write_text("raise RuntimeError('module must not run')")
            self.assertIsNone(MODULE.find_without_import('plain._ext', [folder]))

    def test_smoke_pass_invalidated_by_source_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root/'smoke.py'
            source.write_text('original source')
            binary = root/('native'+importlib.machinery.EXTENSION_SUFFIXES[0])
            binary.write_bytes(b'not executed by the checker')
            spec = importlib.util.spec_from_file_location('native', binary)
            report = root/'record.json'
            report.write_text(json.dumps(dict(passed=True, torch='2.5.1+cu121',
                native_binary_sha256={'native':hashlib.sha256(binary.read_bytes()).hexdigest()},
                source_sha256={'smoke.py':hashlib.sha256(source.read_bytes()).hexdigest()})))
            with patch.object(MODULE, 'ROOT', root), patch.object(MODULE, 'find_without_import', return_value=spec):
                self.assertTrue(MODULE.smoke_record_valid(report, '2.5.1+cu121'))
                self.assertFalse(MODULE.smoke_record_valid(report, 'another torch version'))
                source.write_text('changed source')
                self.assertFalse(MODULE.smoke_record_valid(report, '2.5.1+cu121'))

    def test_smoke_pass_invalidated_by_binary_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root/'smoke.py'
            source.write_text('original source')
            binary = root/('native'+importlib.machinery.EXTENSION_SUFFIXES[0])
            binary.write_bytes(b'original binary')
            spec = importlib.util.spec_from_file_location('native', binary)
            report = root/'record.json'
            report.write_text(json.dumps(dict(passed=True, torch='same',
                native_binary_sha256={'native':hashlib.sha256(binary.read_bytes()).hexdigest()},
                source_sha256={'smoke.py':hashlib.sha256(source.read_bytes()).hexdigest()})))
            binary.write_bytes(b'changed binary')
            with patch.object(MODULE, 'ROOT', root), patch.object(MODULE, 'find_without_import', return_value=spec):
                self.assertFalse(MODULE.smoke_record_valid(report, 'same'))

if __name__ == '__main__':
    unittest.main()
