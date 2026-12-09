"""CPU-only orchestration checks; no model construction, training or CUDA."""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'our/PUCRN-Fluid'),str(ROOT/'compare/phys_liquid')]
from fluid_test_common import sha
from run_unified import extra_record,parse_extra
import run_unified
import train_and_test


class PipelineTests(unittest.TestCase):
    def test_preflight_includes_custom_method_as_ninth_case_without_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            data=root/'data';data.mkdir()
            with (data/'sample_manifest.csv').open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=['sequence_id','split','status'])
                writer.writeheader()
                writer.writerows(dict(sequence_id=str(i%10),split='test',status='success') for i in range(732))
            folder=root/'PUCRN-Fluid';folder.mkdir()
            checkpoint=root/'best.pth';checkpoint.write_bytes(b'best')
            status=dict(state='completed',completed=732,expected=732,diagnostic=False,
                checkpoint_selection='best.pth',frozen_state_unchanged=True,checkpoint_unchanged=True)
            provenance=dict(model='PUCRN-Fluid',checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                epoch=95,training_config={'variant':'consensus'},manifest_sha256=sha(data/'sample_manifest.csv'),
                selection='minimum_validation_patch_CD')
            (folder/'status.json').write_text(json.dumps(status),encoding='utf-8')
            (folder/'provenance.json').write_text(json.dumps(provenance),encoding='utf-8')
            arguments=['run_unified.py','--data',str(data),'--output',str(root/'out'),
                       '--extra-prediction',f'PUCRN-Fluid={folder}','--preflight-only','--no-reuse']
            output=io.StringIO()
            with patch.object(sys,'argv',arguments),patch.object(run_unified,'checkpoint_plan',side_effect=lambda name:dict(model=name,config={})),contextlib.redirect_stdout(output):
                run_unified.main()
            plan=json.loads(output.getvalue())
            self.assertEqual(len(plan['models']),9)
            self.assertEqual(plan['models'][-1],'PUCRN-Fluid')
            self.assertEqual(Path(plan['prediction_sources']['PUCRN-Fluid']),folder.resolve())
            self.assertNotIn('PUCRN-Fluid',plan['needs_inference'])
            self.assertFalse((root/'out').exists())

    def test_finished_training_skips_training_without_rewriting_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            patches,training=root/'patches',root/'training'
            patches.mkdir();training.mkdir()
            (patches/'manifest.json').write_text('{}',encoding='utf-8')
            args=SimpleNamespace(variant='consensus',epochs=2,batch_size=64,seed=42,val_every=5,backend='reference',
                patches=patches,training_output=training,test_output=root/'test',name=None,merge='fps',
                data=root/'test_data',workers=4,baseline_run=root/'baseline')
            config=dict(variant='consensus',epochs=2,batch_size=64,seed=42,validation_interval=5,smoke=False,
                device='cuda',pointnet_backend='reference',patch_manifest_sha256=sha(patches/'manifest.json'),sources={})
            (training/'config.json').write_text(json.dumps(config),encoding='utf-8')
            (training/'best.pth').write_bytes(b'best-not-to-be-rewritten')
            (training/'last.pth').write_bytes(b'last')
            with (training/'epochs.csv').open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=['epoch'])
                writer.writeheader();writer.writerows([{'epoch':1},{'epoch':2}])
            before=sha(training/'best.pth')
            self.assertTrue(train_and_test.completed_training(training,args))
            _,_,name,steps=train_and_test.commands(args)
            self.assertEqual(name,'PUCRN-Fluid')
            self.assertEqual([label for label,_ in steps],['inference-smoke','inference','unified-test'])
            self.assertIn('--extra-prediction',steps[-1][1])
            self.assertEqual(before,sha(training/'best.pth'))
            args.batch_size=32
            with self.assertRaisesRegex(ValueError,'batch_size'):
                train_and_test.completed_training(training,args)

    def test_extra_prediction_requires_complete_frozen_current_best(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            checkpoint=root/'best.pth'
            checkpoint.write_bytes(b'frozen-best')
            folder=root/'PUCRN-Fluid';folder.mkdir()
            status=dict(state='completed',completed=732,expected=732,diagnostic=False,
                checkpoint_selection='best.pth',frozen_state_unchanged=True,checkpoint_unchanged=True)
            provenance=dict(model='PUCRN-Fluid',checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                epoch=95,training_config={'variant':'consensus'},manifest_sha256='data',selection='minimum_validation_patch_CD')
            (folder/'status.json').write_text(json.dumps(status),encoding='utf-8')
            (folder/'provenance.json').write_text(json.dumps(provenance),encoding='utf-8')
            record=extra_record('PUCRN-Fluid',folder,'data',732,False)
            self.assertEqual(record['best_epoch'],95)
            checkpoint.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                extra_record('PUCRN-Fluid',folder,'data',732,False)
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_extra('PU-CRN=/a/folder')
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_extra('../bad=/a/folder')


if __name__=='__main__':
    unittest.main()
