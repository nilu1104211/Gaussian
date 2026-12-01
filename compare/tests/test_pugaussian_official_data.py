"""Check official command routing and protection of existing mesh/data trees."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_pugaussian_official_data import plan, run, PROJECT
from retrain_common import read_json, sha256


class OfficialDataRoutingTests(unittest.TestCase):
    def settings(self, root, datasets=('pugan', 'pu1k')):
        return SimpleNamespace(data_root=root / 'data', output_root=root / 'new-official-data',
                               datasets=list(datasets), resume=False)

    def meshes(self, args):
        folder = args.data_root / 'PUGAN/PU-GAN/simple'
        folder.mkdir(parents=True)
        for index in range(120):
            (folder / f'{index}.off').write_text('mesh fixture', encoding='utf-8')

    def test_plan_invokes_original_files_and_appends_official_pugan_before_pu1k(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.settings(Path(directory))
            result = plan(args)
            self.assertEqual([job['name'] for job in result['jobs']],
                             ['pugan_surface', 'pugan_patches', 'pu1k_surface', 'pu1k_patches'])
            for job in result['jobs']:
                self.assertEqual(Path(job['command'][3]).parent, PROJECT)
            generate = result['jobs'][-1]['command']
            self.assertEqual(generate[generate.index('--pugan_h5') + 1],
                             str(args.output_root / 'PU-GAN/train/pugan_x20.h5'))
            self.assertFalse(args.output_root.exists())

    def test_pugan_dataset_dir_is_staged_because_upstream_ignores_save_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.settings(Path(directory), ('pugan',))
            self.meshes(args)
            result = plan(args, check_inputs=True)
            command = result['jobs'][0]['command']
            self.assertEqual(command[command.index('--dataset_dir') + 1],
                             str(args.output_root / 'PU-GAN'))
            self.assertNotEqual(command[command.index('--dataset_dir') + 1], result['pugan_mesh_root'])
            self.assertEqual(len(result['jobs']), 2)

    def test_train_only_mesh_layout_is_rejected_instead_of_silently_regrouped(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.settings(Path(directory), ('pugan',))
            self.meshes(args)
            (args.data_root / 'PUGAN/PU-GAN/simple').rename(args.data_root / 'PUGAN/PU-GAN/train')
            with self.assertRaisesRegex(ValueError, 'upstream directory layout'):
                plan(args, check_inputs=True)

    def test_duplicate_stems_would_overwrite_xyz_and_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.settings(Path(directory), ('pugan',))
            self.meshes(args)
            folder = args.data_root / 'PUGAN/PU-GAN'
            (folder / 'medium').mkdir()
            (folder / 'simple/119.off').rename(folder / 'medium/0.off')
            with self.assertRaisesRegex(ValueError, 'unique filenames'):
                plan(args, check_inputs=True)

    def test_output_cannot_be_nested_inside_mesh_source(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.settings(Path(directory), ('pugan',))
            self.meshes(args)
            args.output_root = args.data_root / 'PUGAN/PU-GAN/new'
            with self.assertRaisesRegex(ValueError, 'separate'):
                plan(args, check_inputs=True)

    def test_existing_output_is_preserved_before_any_cuda_setup(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.settings(Path(directory), ('pugan',))
            self.meshes(args)
            args.output_root.mkdir()
            sentinel = args.output_root / 'existing-result.txt'
            sentinel.write_text('keep', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                run(args)
            self.assertEqual(sentinel.read_text(encoding='utf-8'), 'keep')
            self.assertEqual(list(args.output_root.iterdir()), [sentinel])

    def test_resume_skips_completed_official_jobs_and_rejects_changed_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.settings(Path(directory), ('pugan',))
            self.meshes(args)
            calls = []
            def generate(command, **kwargs):
                calls.append(command)
                (args.output_root / (str(len(calls)) + '.generated')).write_text('official output fixture')
            def outputs(job, mesh_paths):
                path = args.output_root / (str(len(calls)) + '.generated')
                return {str(path): sha256(path)}
            fake_lock = SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *args: None)
            with patch.dict(sys.modules, {'fcntl': fake_lock}), \
                 patch('prepare_pugaussian_official_data.ROOT', Path(directory)), \
                 patch('prepare_pugaussian_official_data.Path.symlink_to'), \
                 patch('run_retraining.environment', return_value={}), \
                 patch('prepare_pugaussian_official_data.subprocess.run', side_effect=generate), \
                 patch('prepare_pugaussian_official_data.verify_outputs', side_effect=outputs), \
                 patch.object(sys, 'path', sys.path.copy()):
                run(args)
                self.assertEqual(len(calls), 2)
                self.assertEqual(read_json(args.output_root / 'official_data_manifest.json')['status'], 'completed')
                args.resume = True
                run(args)
                self.assertEqual(len(calls), 2)
                (args.output_root / '1.generated').write_text('corrupt')
                with self.assertRaisesRegex(ValueError, 'output changed'):
                    run(args)
                self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
