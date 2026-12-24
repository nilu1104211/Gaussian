"""Direction diagnostics on known negative and positive sides, without any target files."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from fluid19.common import read
from .audit import audit


class FakeHead:
    def actions(self, prep):
        return torch.tensor([1, 2, 2, 1, 0, 0])

    def __call__(self, prep):
        previous, idx, _, face, steps, _ = prep
        direction = torch.tensor([0., -1., 1.])[self.actions(prep)]
        return previous.flatten().index_add(0, idx, direction[face]*steps).view_as(previous)


def frame(i):
    p = torch.zeros(8192, 3)
    p[2048], p[2049] = -1., 1.
    indices = torch.arange(2048*3, 2050*3)
    steps = torch.tensor([-.25, -.50, 0., .25, .125, .125])
    prep = p, indices, None, torch.arange(6), steps, torch.tensor(.5)
    return dict(id=str(i), group="g", x=p[:2048].numpy(), prep=prep, factor=.5,
                span=np.array([.75, 1.25, 1.]))


class AuditTests(unittest.TestCase):
    def test_faces_and_counts(self):
        rows = [frame(1), frame(2)]
        # Moving in the desired direction can still overshoot the target.
        rows[1]["span"][:2] = [.95, 1.05]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            result = audit("weld", None, "val", rows, FakeHead(), out)
            self.assertEqual(result, read(out/"direction_summary.json"))
            self.assertEqual(result["face_decisions"], dict(hold=4, retract=4, expand=4))
            self.assertEqual(result["active_face_decisions"], dict(hold=4, retract=4, expand=2))
            self.assertEqual(result["coordinate_motion"], dict(hold=4, retract=4, expand=2))
            self.assertEqual(result["blocked_coordinates"], 2)
            self.assertEqual(result["by_face"]["Y-"]["coordinate_motion"]["expand"], 2)
            self.assertEqual(result["by_face"]["X+"]["coordinate_motion"]["retract"], 2)
            axes = result["axis_spans"]
            self.assertEqual(axes["X"]["over"]["smaller"], 2)
            self.assertEqual(axes["Y"]["under"]["larger"], 2)
            self.assertEqual(axes["all"]["over"]["improved"], 1)
            self.assertEqual(axes["all"]["under"]["worsened"], 1)
            self.assertEqual(axes["all"]["exact"]["unchanged"], 2)
            with (out/"directions.csv").open(encoding="utf-8-sig") as file:
                detail = list(csv.DictReader(file))
            self.assertEqual(len(detail), 12)
            self.assertEqual(detail[2]["decision"], "expand")
            self.assertEqual(detail[2]["actual_expand"], "0")

    def test_no_eligible_points(self):
        row = frame(0)
        p, i, _, f, s, h = row["prep"]
        row["prep"] = p, i[:0], None, f[:0], s[:0], h
        with tempfile.TemporaryDirectory() as temp:
            result = audit("fluid", None, "test", [row], FakeHead(), temp)
            self.assertEqual(sum(result["face_decisions"].values()), 6)
            self.assertEqual(sum(result["coordinate_motion"].values()), 0)
            self.assertEqual(result["axis_spans"]["all"]["under"]["unchanged"], 1)
            with self.assertRaises(ValueError):
                audit("fluid", None, "train", [row], FakeHead(), temp)
