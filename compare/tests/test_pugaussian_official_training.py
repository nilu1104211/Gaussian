"""Check the author-specified sampling boundary without loading CUDA projects."""
import ast
import contextlib
import csv
import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

COMPARE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPARE / 'PU-Gaussian-main'))
from checkpoint_selection import ValidationCDCheckpoints


class OfficialStageSamplingTests(unittest.TestCase):
    def test_official_loop_changes_sampling_at_epoch_101_and_keeps_stage_state_aligned(self):
        source = Path(__file__).resolve().parents[1] / 'PU-Gaussian-main/train.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        train = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'train')
        loop = next(node for node in train.body if isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name) and node.target.id == 'epoch')
        transition = next(node for node in loop.body if isinstance(node, ast.If)
                          and 'stage_1_max_epochs' in ast.unparse(node.test))
        sampling = [node for node in loop.body if isinstance(node, ast.Assign)
                    and any(ast.unparse(target).endswith('num_samples') for target in node.targets)]
        self.assertEqual(len(sampling), 2)
        body = ast.Module(body=[transition, *sampling], type_ignores=[])
        code = compile(ast.fix_missing_locations(body), str(source), 'exec')
        config = SimpleNamespace(training_stage=1, stage_1_max_epochs=100, num_samples=20)
        gaussian = SimpleNamespace(num_samples=20)
        model = SimpleNamespace(training_stage=1, net=SimpleNamespace(training_stage=1, Gaussian=gaussian))
        state = dict(config=config, model=model, print=lambda *args: None)
        for epoch, expected_stage, expected_samples in [(0, 1, 20), (99, 1, 20), (100, 2, 6), (199, 2, 6)]:
            state['epoch'] = epoch
            exec(code, state)
            self.assertEqual((config.training_stage, model.training_stage, model.net.training_stage),
                             (expected_stage,) * 3)
            self.assertEqual((config.num_samples, gaussian.num_samples), (expected_samples,) * 2)

    def test_validation_cd_weights_short_last_batch_by_sample_count(self):
        tree = ast.parse((COMPARE / 'PU-Gaussian-main/train.py').read_text(encoding='utf-8'))
        train = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'train')
        loop = next(node for node in train.body if isinstance(node, ast.For)
                    and isinstance(node.target, ast.Name) and node.target.id == 'epoch')
        validation = next(node for node in loop.body if isinstance(node, ast.With))
        average = next(node for node in loop.body if isinstance(node, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == 'avg_val_loss' for t in node.targets))
        code = compile(ast.fix_missing_locations(ast.Module(body=[validation, average], type_ignores=[])),
                       '<actual validation loop>', 'exec')
        class Batch(list):
            def to(self, device): return self
        values = iter((2., 10.))
        state = dict(val_losses=[], val_examples=0, valid_loader=[(Batch(range(32)), None), (Batch(range(5)), None)],
                     config=SimpleNamespace(val_h5_path='fixture', device='cuda'),
                     torch=SimpleNamespace(no_grad=contextlib.nullcontext),
                     model=SimpleNamespace(set_input=lambda *a, **kw: None,
                                           validate=lambda: SimpleNamespace(item=lambda: next(values))))
        exec(code, state)
        self.assertEqual(state['val_examples'], 37)
        self.assertAlmostEqual(state['avg_val_loss'], (32 * 2 + 5 * 10) / 37)


class ValidationSelectionTests(unittest.TestCase):
    @staticmethod
    def save(state, path):
        Path(path).write_text(json.dumps(state), encoding='utf-8')

    def test_best_is_stage_two_minimum_while_final_keeps_last_epoch_and_ties_keep_first(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection = ValidationCDCheckpoints(root, self.save)
            self.assertFalse(selection.observe({'weight': 0}, epoch=100, stage=1, validation_cd=.01))
            self.assertFalse((root / 'best.pth').exists())
            self.assertTrue(selection.observe({'weight': 1}, epoch=101, stage=2, validation_cd=.4))
            self.assertTrue(selection.observe({'weight': 2}, epoch=102, stage=2, validation_cd=.3))
            self.assertFalse(selection.observe({'weight': 3}, epoch=103, stage=2, validation_cd=.3))
            self.assertFalse(selection.observe({'weight': 4}, epoch=200, stage=2, validation_cd=.5, final_epoch=True))
            self.assertEqual(json.loads((root / 'best.pth').read_text())['weight'], 2)
            self.assertEqual(json.loads((root / 'final.pth').read_text())['weight'], 4)
            metadata = json.loads((root / 'checkpoint_selection.json').read_text())
            self.assertEqual(metadata['best']['epoch'], 102)
            self.assertEqual(metadata['final']['epoch'], 200)
            self.assertFalse(metadata['test_used_for_selection'])
            for label in ('best', 'final'):
                self.assertEqual(hashlib.sha256((root / f'{label}.pth').read_bytes()).hexdigest(),
                                 metadata[label]['sha256'])
            with self.assertRaises(FileExistsError):
                ValidationCDCheckpoints(root, self.save)

    def test_nonfinite_cd_or_untrained_final_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            selection = ValidationCDCheckpoints(directory, self.save)
            for value in (float('nan'), float('inf'), -1):
                with self.assertRaises(ValueError):
                    selection.observe({}, epoch=101, stage=2, validation_cd=value)
            with self.assertRaises(ValueError):
                selection.observe({}, epoch=1, stage=1, validation_cd=.1, final_epoch=True)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_launcher_summary_keeps_both_epochs_and_selection_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            for dataset in ('pugan', 'pu1k'):
                selection = ValidationCDCheckpoints(run / dataset / 'checkpoints', self.save)
                selection.observe({'weight': 1}, epoch=101, stage=2, validation_cd=.2)
                selection.observe({'weight': 2}, epoch=200, stage=2, validation_cd=.3, final_epoch=True)
                for label in ('best', 'final'):
                    path = run / dataset / f'test/{label}/metrics/summary.csv'
                    path.parent.mkdir(parents=True)
                    with path.open('w', newline='') as stream:
                        writer = csv.DictWriter(stream, fieldnames=['model', 'dataset', 'CD_x1000'])
                        writer.writeheader()
                        writer.writerow(dict(model=f'PU-Gaussian-{label}', dataset=dataset, CD_x1000=1))
            shell = (COMPARE / 'run_pugaussian_official_training.sh').read_text(encoding='utf-8')
            script = re.findall(r"<<'PY'\n(.*?)\nPY", shell, re.S)[-1]
            with patch.object(sys, 'argv', ['-', str(run), str(COMPARE)]), patch.object(sys, 'path', sys.path.copy()):
                exec(compile(script, '<actual summary script>', 'exec'), {})
            with (run / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 4)
            self.assertEqual([r['epoch'] for r in rows], ['101', '200', '101', '200'])
            self.assertEqual([r['selection'] for r in rows],
                             ['minimum_stage2_validation_CD', 'fixed_final_epoch'] * 2)
            completed = json.loads((run / 'completed.json').read_text(encoding='utf-8'))
            self.assertEqual(set(completed['checkpoints']['pugan']), {'best', 'final'})


if __name__ == '__main__':
    unittest.main()
