"""CPU-only checks of B/C/D validation budgets, ranking and checkpoint isolation."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import fluid10_evaluate as evaluate
import fluid10_validate as validate
from fluid10_direction import DESCRIPTION, build_net
from fluid10_queue import destinations
from retrain_common import read_json, sha256, write_json


def ranking(group, epochs):
    common = dict(n_frames=810, MCFE_valid_frames=810, CD_x1000=1.,
                  extent_RMSE_percent=1., bilateral_recovery_percent=100.)
    rows = [dict(common, model="v1-e100-half", checkpoint_epoch=100, MCFE=.6)]
    for e in epochs:
        rows.append(dict(common, model=f"{group}-scratch-e{e:02d}-half", checkpoint_epoch=e,
                         MCFE=.2 if e == 10 else .5, extent_RMSE_percent=1. if e == 20 else 2.))
    return rows


class EvaluationChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def args(self, group, budget, *, testing=False, smoke=False):
        entry = evaluate if testing else validate
        argv = [entry.__file__, "--group" if testing else "--direction", group,
                "--processed", str(self.root/"data"), "--output", str(self.root/"runs"),
                "--device", "cpu", "--epochs", str(budget)]
        if smoke:
            argv.append("--smoke")
        with patch.object(sys, "argv", argv):
            return entry.options(entry.__doc__, workers=4 if testing else 2)

    def test_budget_paths(self):
        for group in ("B", "C", "D"):
            for budget in range(10, 101, 10):
                val = self.args(group, budget)
                test = self.args(group, budget, testing=True)
                self.assertEqual(val.output, self.root/"runs"/group)
                self.assertEqual(val.epochs, list(range(10, budget+1, 10)))
                self.assertEqual(test.epochs, val.epochs)
                self.assertEqual(test.validation, val.validation)
                self.assertEqual(val.validation, val.output/("validation-"+"-".join(map(str, val.epochs))))
                self.assertEqual(test.evaluation, val.output/("test" if budget == 100 else f"test-e{budget}"))
                preview = self.args(group, budget, testing=True, smoke=True)
                self.assertEqual(preview.epochs, [2])
                self.assertEqual(preview.validation, self.root/"runs"/"smoke"/group/"validation-2")
                self.assertEqual(preview.evaluation, preview.output/"val_preview")
                for invocation in (val, test, preview):
                    epochs, paths = destinations(invocation.output, budget, invocation.smoke)
                    self.assertEqual(epochs, invocation.epochs)
                    self.assertEqual(paths["validate"], invocation.validation)
                    self.assertEqual(paths["evaluate"], invocation.evaluation)

    def test_ranking(self):
        for group in ("B", "C", "D"):
            for budget in (50, 100):
                epochs = self.args(group, budget).epochs
                rows = ranking(group, epochs)
                winner, choices, reason = evaluate.choose(rows, epochs, 810, group)
                self.assertEqual(choices, validate.selection(rows, epochs, group))
                self.assertEqual((winner["checkpoint_epoch"], reason), (20, "passed_v1_filter"))
                rows[2]["MCFE_valid_frames"] -= 1
                winner, _, reason = evaluate.choose(rows, epochs, 810, group)
                self.assertEqual((winner["checkpoint_epoch"], reason), (10, "supplementary_no_passing_epoch"))
                self.assertEqual(evaluate.choose(rows[1:], epochs, 810, group)[2], "supplementary_no_v1_reference")
                with self.assertRaises(ValueError):
                    evaluate.choose(rows[:-1], epochs, 810, group)
                for row in rows[1:]:
                    row["MCFE_valid_frames"] = 809
                with self.assertRaises(ValueError):
                    evaluate.choose(rows, epochs, 810, group)

    def training_record(self, args, completed):
        dest = args.output / "train"
        manifest = args.processed/"training_patches_256_1024_v1"/"manifest.json"
        write_json(manifest, {"test_fixture": True})
        cfg = dict(direction=args.direction, **DESCRIPTION[args.direction], arm="L3", variant="consensus",
                   fit_center="GT_anchor", initialization="random", smooth_l1_beta=1.,
                   diagnostic=args.smoke, epochs=2 if args.smoke else 100,
                   initial_model_sha256="fixture", sources={}, patch_manifest_sha256=sha256(manifest))
        write_json(dest/"config.json", cfg)
        write_json(dest/"status.json", dict(state="completed", epoch=completed, diagnostic=args.smoke,
                                            initial_model_sha256=cfg["initial_model_sha256"]))
        return cfg

    def test_longer_run_and_foreign_group(self):
        args = self.args("B", 50)
        cfg = self.training_record(args, 100)
        paths, _ = validate.candidates(args, controls=False)
        self.assertEqual(list(paths), [f"B-scratch-e{e:02d}" for e in (10, 20, 30, 40, 50)])
        self.training_record(args, 50)
        with self.assertRaises(ValueError):
            validate.candidates(self.args("B", 100), controls=False)
        write_json(args.output/"train/config.json", dict(cfg, direction="D"))
        with self.assertRaises(ValueError):
            validate.candidates(args, controls=False)

    def test_checkpoint_and_hash_checks(self):
        args = self.args("D", 50, testing=True)
        cfg = self.training_record(args, 50)
        paths, _ = validate.candidates(args, controls=False)
        val = args.validation
        args.evaluation.mkdir(parents=True)
        manifest = args.processed/"val_full_boundary_2048_8192_v1"/"sample_manifest.csv"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("fixture", encoding="utf-8")
        rows = ranking("D", args.epochs)
        write_json(val/"selection.json", validate.selection(rows, args.epochs, "D"))
        write_json(val/"diagnostics.json", rows)
        source = paths["D-scratch-e20"]
        torch.save(dict(config=cfg, epoch=20, model=build_net("D").state_dict()), source)
        name = "D-scratch-e20-half"
        write_json(val/"protocol.json", dict(split="val", frames=810, direction="D", diagnostic=False,
                   candidates=args.epochs, manifest_sha256=sha256(manifest), metric_source={},
                   checkpoints={name: sha256(source)}))
        write_json(val/"status.json", dict(state="completed", frames=810, direction="D", diagnostic=False, budget=50,
                   protocol_sha256=sha256(val/"protocol.json"), diagnostics_sha256=sha256(val/"diagnostics.json")))
        plan, saved = evaluate.freeze(args)
        self.assertEqual(plan["model"], name)
        self.assertEqual(plan["budget"], 50)
        self.assertEqual(plan["checkpoint_sha256"], sha256(args.evaluation/"best.pth"))
        self.assertEqual(read_json(args.evaluation/"selection.json"), plan)
        build_net("D").load_state_dict(saved["model"], strict=True)
        with self.assertRaises(RuntimeError):
            build_net("C").load_state_dict(saved["model"], strict=True)
        with source.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Selected checkpoint differs"):
            evaluate.freeze(args)
        write_json(val/"diagnostics.json", rows[:-1])
        with self.assertRaisesRegex(ValueError, "incompatible"):
            evaluate.freeze(args)


if __name__ == "__main__":
    unittest.main()
