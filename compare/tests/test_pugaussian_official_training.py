"""Check the author-specified sampling boundary without loading CUDA projects."""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace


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


if __name__ == '__main__':
    unittest.main()
