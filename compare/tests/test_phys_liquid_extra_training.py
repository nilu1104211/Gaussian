"""Guard native budgets, upload dependencies and the ongoing v2 resume boundary."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parents[1] / "phys_liquid"
sys.path.insert(0, str(HERE))


def load_entry(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


entry = load_entry("fluid_extra_entry_test", "train_extra.py")


class ExtraTrainingTests(unittest.TestCase):
    def test_budgets_match_all_four_upstream_argument_profiles(self):
        code = (
            "import importlib,json,sys; "
            "package,profile=sys.argv[1:]; sys.argv=[sys.argv[0]]; "
            "m=importlib.import_module(package+'.'+profile+'_args'); "
            "a=getattr(m,'parse_'+profile+'_args')(); "
            "print(json.dumps({k:getattr(a,k) for k in ['epochs','batch_size','seed','lr']}))"
        )
        for model in entry.MODELS:
            for profile in ("pu1k", "pugan"):
                with self.subTest(model=model, profile=profile):
                    package = "args" if model == "ANCF-Net" else "cfgs.upsampling"
                    text = subprocess.check_output(
                        [sys.executable, "-B", "-c", code, package, profile],
                        cwd=entry.ROOT / "n_compare" / f"{model}-main", text=True)
                    upstream = json.loads(text)
                    defaults = entry.native_defaults(model, profile)
                    for key in ("epochs", "batch_size", "lr"):
                        self.assertEqual(defaults[key], upstream[key])
                    self.assertEqual(defaults["model_seed"], upstream["seed"])

    def test_new_sources_do_not_change_original_v2_resume_fingerprint(self):
        original = load_entry("fluid_original_entry_extra_test", "train.py")
        old_sources, new_sources = original.sources(), entry.sources()
        self.assertFalse(any(name.startswith("n_compare/") for name in old_sources))
        self.assertNotIn("compare/phys_liquid/extra_models.py", old_sources)
        self.assertNotIn("compare/phys_liquid/train_extra.py", old_sources)
        for name in ("ANCF-Net-main/models/P2PNet.py", "PointPAD-main/models/PointPAD.py",
                     "PointPAD-main/models/kernel_points/dispositions/k_015_center.ply"):
            self.assertIn("n_compare/" + name, new_sources)
        self.assertFalse(any("/output/" in name or "/build/" in name for name in new_sources))

    def test_checkpoint_selection_and_explicit_budget_overrides(self):
        workspace_tmp = entry.ROOT / "tmp"
        workspace_tmp.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="fluid_extra_unit_", dir=workspace_tmp) as folder:
            cache = Path(folder)
            (cache / "manifest.json").write_text("{}")
            args = SimpleNamespace(native_profile="pu1k", epochs=None, batch_size=None,
                                   seed=20261130, diagnostic=False, log_every=100, val_every=5)
            manifest = dict(train=dict(sha256="train"), val=dict(sha256="val"))
            for model in entry.MODELS:
                config = entry.model_config(model, args, cache, cache, manifest, False)
                self.assertEqual((config["epochs"], config["batch_size"], config["model_seed"]), (100, 32, 21))
                self.assertTrue(config["selection"].startswith("fixed_final_epoch"))
                args.epochs, args.batch_size = 2, 2
                config = entry.model_config(model, args, cache, cache, manifest, False)
                self.assertEqual((config["epochs"], config["batch_size"]), (2, 2))
                self.assertEqual(entry.model_config(model, args, cache, cache, manifest, True)["epochs"], 1)
                args.epochs, args.batch_size = None, None


if __name__ == "__main__":
    unittest.main()
