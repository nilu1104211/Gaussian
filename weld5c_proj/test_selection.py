"""CPU regression checks for the two-arm, validation-only selection."""
import csv
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment as exp
import selection as s
from picks import checkpoints


DATA = Path(os.environ.get("WELD5C_DATA", exp.ROOT / "data/weld5c_v1"))


def mock_metrics():
    base = dict.fromkeys(s.METRICS + s.EXTENT, 1.0)
    result = {tag: base.copy() for tag in s.REFS}
    for name in exp.ARMS:
        for e in exp.EPOCHS:
            result[f"{name}_e{e:03d}"] = dict(base, extent_RMSE_percent=1.2)
    # A CD tie goes to the earlier epoch, independent of joint selection.
    for e in (5, 15):
        result[f"{exp.HALF}_e{e:03d}"]["CD_x1000"] = 0.8
    for e in (40, 50):
        result[f"{exp.HALF}_e{e:03d}"].update(MCFE=0.75, extent_RMSE_percent=1.02)
    # Arm 2 has no eligible candidate. Save the least-violating model for diagnosis only.
    result[f"{exp.PROJ}_e095"].update(MCFE=0.8, extent_RMSE_percent=1.03)
    result[f"{exp.PROJ}_e100"]["CD_x1000"] = 0.85
    return result


class SelectionTests(unittest.TestCase):
    def test_two_selections_and_integrity(self):
        import torch

        summary = mock_metrics()
        rows = [dict(frame="fixture", model=tag, **metrics) for tag, metrics in summary.items()]
        fixture = (summary, rows, ["fixture"], np.ones((1, 1024), dtype=bool))
        with tempfile.TemporaryDirectory() as tmp, patch.object(exp, "OUT", Path(tmp)), \
                patch.object(s, "SHAPE", (1, 3, 3)), patch.object(s, "verify_refs"), \
                patch.object(s, "score_validation", return_value=fixture) as score:
            for arm in exp.ARMS:
                dest = exp.OUT / arm
                cfg = exp.config(arm)
                (dest / "epochs").mkdir(parents=True)
                (dest / "val").mkdir()
                exp.record(dest / "config.json", cfg)
                history = []
                for e in range(1, 101):
                    row = dict(epoch=e, step=80 * e, val_CD_x1000=None)
                    history.append(row)
                    if e not in exp.EPOCHS:
                        continue
                    cd = row["val_CD_x1000"] = summary[f"{arm}_e{e:03d}"]["CD_x1000"]
                    ck = dest / "epochs" / f"e{e:03d}.pth"
                    torch.save(dict(config=cfg, epoch=e, model={"x": torch.tensor(e)}), ck)
                    path = dest / "val" / f"e{e:03d}.npy"
                    np.save(path, np.full(s.SHAPE, e, dtype="f4"))
                    exp.record(path.with_suffix(".json"), dict(
                        checkpoint=exp.digest(ck), prediction=exp.digest(path), split="val",
                        half=False, merge="anchored", CD_x1000=cd,
                    ))
                s.write(dest / "epochs.csv", history)
            (Path(tmp) / "frames.csv").write_text("frame,split,family\nfixture,val,template_0583\n")
            picks = s.select(Path(tmp), 1)
            self.assertEqual(len(score.call_args.args[2]), 40)
            for arm, expected in ((exp.HALF, [5, 40, 100]), (exp.PROJ, [100, 95, 100])):
                dest = exp.OUT / arm
                self.assertEqual([e for _, _, e in checkpoints(dest, arm)], expected)
                self.assertEqual(exp.digest(dest / "best.pth"), exp.digest(dest / "best_joint.pth"))
                self.assertEqual(picks[arm], exp.read(dest / "selection.json"))
                self.assertEqual(picks[arm]["last5_extent_median_percent"], 1.2)
            self.assertTrue(picks[exp.HALF]["passes"])
            self.assertEqual(picks[exp.HALF]["eligible_epochs"], 2)
            self.assertFalse(picks[exp.PROJ]["passes"])
            self.assertEqual(picks[exp.PROJ]["eligible_epochs"], 0)
            self.assertEqual(picks[exp.PROJ]["recommendation"], "B60")
            dest = exp.OUT / "validation"
            with (dest / "summary.csv").open(encoding="utf-8-sig") as f:
                records = list(csv.DictReader(f))
            self.assertEqual(len(records), 45)
            self.assertEqual(sum(r["selection"] == "frozen_historical" for r in records), 5)
            self.assertTrue((dest / "per_frame.csv").is_file())
            with (dest / "by_source.csv").open(encoding="utf-8-sig") as f:
                self.assertEqual({r["source"] for r in csv.DictReader(f)}, {"template"})
            with np.load(dest / "masks.npz") as masks:
                self.assertEqual(masks["mask"].sum(), 1024)
            # Both candidate and training provenance are mandatory even on a rerun.
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Stale prediction"):
                s.check_candidates(exp.PROJ)
            exp.record(exp.OUT / exp.HALF / "config.json", dict(exp.config(exp.HALF), seed=43))
            with self.assertRaisesRegex(ValueError, "configuration"):
                s.check_candidates(exp.HALF)

    def test_corrupt_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / s.REF_FILE
            with ZipFile(path, "w") as f:
                for tag in s.REFS:
                    f.writestr(f"{tag}.npy", b"altered")
            with self.assertRaisesRegex(ValueError, "Changed historical"):
                s._validate_archive(path)

    @unittest.skipUnless((DATA / "val" / s.REF_FILE).is_file(), "no validation reference package")
    def test_real_common_mask(self):
        # One real frame checks the six-way mask, anchored input and spawn-safe worker.
        refs = s.verify_refs(DATA)
        with tempfile.TemporaryDirectory() as tmp, patch.object(s, "SHAPE", (1, 8192, 3)):
            pred = Path(tmp) / "candidate.npy"
            with np.load(refs) as arrays:
                np.save(pred, arrays["E0_cd"])
            scores, rows, frames, masks = s.score_validation(DATA, refs, {"copy": pred}, 1)
            self.assertEqual(scores["copy"], scores["E0_cd"])
            self.assertEqual(len(frames), 1)
            self.assertEqual(len(rows), 6)
            self.assertGreaterEqual(masks.sum(), 717)
            self.assertEqual({r["common_anchors"] for r in rows}, {masks.sum()})


if __name__ == "__main__":
    unittest.main()
