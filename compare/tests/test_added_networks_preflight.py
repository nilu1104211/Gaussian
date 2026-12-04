"""A dependency check must not execute native-package import/JIT code."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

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

if __name__ == '__main__':
    unittest.main()
