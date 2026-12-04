"""Check resume, split isolation, native augmentation and queue failure behavior."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'compare/phys_liquid'),str(ROOT/'compare')]
import train_added as queue
from added_models import AddedAdapter, AddedDataset


def load_file(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_dataset_class(model,name,utils):
    """Execute the original class without unrelated CUDA/torchvision imports."""
    path = ROOT/'n_compare'/f'{model}-main'/('common/data_loader.py' if model=='PU-DT' else 'data/data_loader.py')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name)
    scope = dict(np=np,data=torch.utils.data,utils=utils)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    return scope[name]


class TrainingTests(unittest.TestCase):
    def test_native_gat_augmentation_and_gt_normalization(self):
        utils = load_file('gat_augmentation_test',ROOT/'n_compare/PU-GAT-main/upsampling/utils/data_util.py')
        cls = native_dataset_class('PU-GAT','PUNAN_Dataset',utils)
        native = cls.__new__(cls)
        vars(native).update(isTrain=True,use_norm=True)
        adapter = AddedAdapter.__new__(AddedAdapter)
        adapter.kind,adapter.native_dataset = 'PU-GAT',native
        rng = np.random.default_rng(41)
        gt = (rng.random((1024,3))*4-2).astype('f4')
        points = gt[:256].copy()
        np.random.seed(72)
        actual = adapter.train_item(points,gt)
        # Match the publisher constructor's exact normalization, then __getitem__.
        reference = cls.__new__(cls)
        center = np.mean(gt[None],axis=1,keepdims=True)
        radius = np.amax(np.sqrt(np.sum((gt[None]-center)**2,axis=-1)),axis=1,keepdims=True)
        vars(reference).update(isTrain=True,use_norm=True,input=(points[None]-center)/radius[...,None],
            gt=(gt[None]-center)/radius[...,None],radius=np.ones(1))
        np.random.seed(72)
        x,y,r = reference[0]
        torch.testing.assert_close(actual['input'],torch.tensor(x,dtype=torch.float32),rtol=0,atol=0)
        torch.testing.assert_close(actual['gt'],torch.tensor(y,dtype=torch.float32),rtol=0,atol=0)
        self.assertAlmostEqual(float(actual['radius']),float(r[0]),places=6)

    def test_native_dt_sampling_and_augmentation(self):
        # data_util only needs these args for unused jitter/loader functions.
        fake_configs = SimpleNamespace(args=SimpleNamespace(seed=2021))
        with patch.dict(sys.modules,{'common.configs':fake_configs,'knn_cuda':SimpleNamespace(KNN=object)}):
            utils = load_file('dt_augmentation_test',ROOT/'n_compare/PU-DT-main/utils/data_util.py')
        cls = native_dataset_class('PU-DT','PUGAN_Dataset',utils)
        adapter = AddedAdapter.__new__(AddedAdapter)
        adapter.kind = 'PU-DT'
        native = adapter.native_dataset = cls.__new__(cls)
        vars(native).update(data_npoint=1024,npoint=256,augment=True,jitter_sigma=.01,jitter_max=.03)
        gt = np.random.default_rng(17).normal(size=(1024,3)).astype('f4')
        np.random.seed(62)
        actual = adapter.train_item(gt[:256],gt)
        normalized = gt[None]-gt[None].mean(axis=1,keepdims=True)
        normalized /= np.amax(np.sqrt(np.sum(normalized**2,axis=-1,keepdims=True)),axis=1,keepdims=True)
        reference = cls.__new__(cls)
        vars(reference).update(vars(native),input=normalized.copy(),gt=normalized.copy(),radius=np.ones(1))
        np.random.seed(62)
        x,y,r = reference[0]
        torch.testing.assert_close(actual['input'],torch.tensor(x,dtype=torch.float32).reshape(-1,3),rtol=0,atol=0)
        torch.testing.assert_close(actual['gt'],torch.tensor(y,dtype=torch.float32).reshape(-1,3),rtol=0,atol=0)
        self.assertEqual(actual['input'].shape,(256,3))

    def test_pscu_warmup_and_after_scheduler_resume(self):
        native = load_file('pscu_native_scheduler_test',ROOT/'n_compare/PSCU-main/utils/schedular.py')
        def make():
            adapter = AddedAdapter.__new__(AddedAdapter)
            adapter.net = torch.nn.Linear(1,1,bias=False)
            adapter.net.weight.data.fill_(.2)
            adapter.optimizer = torch.optim.Adam(adapter.net.parameters(),lr=.001)
            after = torch.optim.lr_scheduler.StepLR(adapter.optimizer,50,gamma=.5)
            adapter.scheduler = native.GradualWarmupScheduler(adapter.optimizer,1,200,after)
            adapter.schedulers = [adapter.scheduler]
            adapter.warmup_steps = 0
            adapter.discriminator = adapter.optimizer_d = None
            adapter.kind = 'PSCU'
            return adapter
        def epochs(adapter,count):
            rates = []
            for _ in range(count):
                for _ in range(10):
                    adapter.optimizer.zero_grad()
                    adapter.net.weight.square().sum().backward()
                    rates.append(adapter.optimizer.param_groups[0]['lr'])
                    adapter.optimizer.step()
                    if adapter.warmup_steps<=200:
                        adapter.scheduler.step()
                        adapter.warmup_steps += 1
                adapter.epoch_end()
            return rates
        first = make()
        rates = epochs(first,22)
        self.assertEqual(rates[0],0)
        self.assertEqual(rates[1],.001/200)
        state = copy.deepcopy(dict(model=first.net.state_dict(),optimizer=first.optimizer.state_dict(),extra=first.extra_state()))
        self.assertNotIn('after_scheduler',state['extra']['schedulers'][0]['state'])
        rest = epochs(first,60)
        resumed = make()
        resumed.net.load_state_dict(state['model'])
        resumed.optimizer.load_state_dict(state['optimizer'])
        resumed.load_extra_state(state['extra'])
        self.assertEqual(epochs(resumed,60),rest)
        torch.testing.assert_close(first.net.weight,resumed.net.weight,rtol=0,atol=0)

    def test_validation_restores_training_flags_buffers_and_rng(self):
        from retrain_worker import rng_state,seed_all
        seed_all(76)
        net = torch.nn.Sequential(torch.nn.Linear(3,3),torch.nn.Dropout(.5))
        net.train()
        net[1].eval()
        adapter = SimpleNamespace(net=net,predict=lambda x:net(x))
        def distances(x,y):
            values = torch.cdist(x,y).square()
            return values.min(2).values,values.min(1).values,None,None
        adapter.distances = distances
        batches = [dict(input=torch.rand(1,8,3),gt=torch.rand(1,8,3),frame_index=torch.tensor([i])) for i in range(2)]
        dataset = SimpleNamespace(info=dict(frames=[dict(sequence_id='a'),dict(sequence_id='b')]))
        class Dataset:
            info = dataset.info
            def __len__(self):return 2
        before = rng_state()
        with patch.object(torch.Tensor,'cuda',lambda self,*a,**kw:self):
            cd = queue.validate(adapter,Dataset(),batches,5)
        self.assertTrue(np.isfinite(cd))
        self.assertTrue(net.training)
        self.assertFalse(net[1].training)
        torch.testing.assert_close(torch.get_rng_state(),before['torch'],rtol=0,atol=0)

    def test_diagnostic_data_is_rejected_for_formal_training(self):
        base = ROOT/'tmp/fluid_training_check_20261202'
        if not base.exists():self.skipTest('Local diagnostic data not present')
        with self.assertRaisesRegex(ValueError,'Diagnostic sampling'):
            queue.frame_rows(base,'train',False)
        _,rows = queue.frame_rows(base,'train',True)
        self.assertEqual(len(rows),2)

    def test_frame_hash_change_is_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'frame.npz').write_bytes(b'original')
            data = {s:dict(root=str(root),frames=[dict(bundle_path='frame.npz',sha256='changed')],metadata={}) for s in ('train','val')}
            with self.assertRaisesRegex(ValueError,'Frame bundle changed'):
                queue.verify_data(dict(model='PSCU',data=data))

    def test_equal_sequence_average(self):
        self.assertEqual(queue.aggregate_validation({0:[1],1:[3],2:[10]},
            dict(frames=[dict(sequence_id='a'),dict(sequence_id='a'),dict(sequence_id='b')])),6.)

    def exercise_queue(self, fail_model=None, fail_phase='smoke', smoke_only=False):
        import run_native_training
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache = root/'cache'
            cache.mkdir()
            (cache/'manifest.json').write_text('{}')
            for split in ('train','val'):
                (cache/f'{split}.h5').write_bytes(b'test queue fixture; no worker reads it')
            manifest = {s:dict(frames=[dict(sequence_id='a')],patch_count=4,patches_per_frame=4,
                sha256=queue.sha256(cache/f'{s}.h5')) for s in ('train','val')}
            calls = []
            def invoke(command,env,log):
                config = queue.read_json(Path(command[command.index('--worker')+1]))
                calls.append((config['model'],config['smoke']))
                if config['model']==fail_model and config['smoke']==(fail_phase=='smoke'):
                    raise subprocess.CalledProcessError(1,command)
                queue.write_json(Path(config['output'])/'status.json',dict(status='completed'))
            argv = ['train_added.py','--data-root',str(root/'data'),'--patch-root',str(cache),
                    '--run-dir',str(root/'run'),'--batch-size','2']
            if smoke_only:
                argv.append('--smoke-only')
            exit_code = 0
            with patch.object(sys,'argv',argv), patch.object(queue,'full_frames',return_value={}), \
                 patch.object(queue,'prepare',return_value=manifest),patch.object(run_native_training,'invoke',side_effect=invoke):
                try:
                    queue.main()
                except SystemExit as failure:
                    exit_code = failure.code
            return dict(calls=calls,exit_code=exit_code,
                completed=(root/'run/completed.json').exists(),
                summary=queue.read_json(root/'run/queue_status.json'),
                gate=queue.read_json(root/'run/smoke_gate.json'),
                formal_dirs=[name for name in queue.MODELS if (root/'run'/name).exists()])

    def test_one_failed_smoke_blocks_all_formal_models(self):
        result = self.exercise_queue(fail_model='PU-DT')
        self.assertEqual(result['exit_code'],1)
        self.assertEqual(result['calls'],[('PSCU',True),('PU-DT',True),('PU-GAT',True)])
        self.assertFalse(result['completed'])
        self.assertEqual(result['formal_dirs'],[])
        self.assertEqual(result['summary']['status'],'blocked')
        self.assertFalse(result['summary']['formal_training_started'])
        self.assertFalse(result['gate']['formal_training_allowed'])

    def test_last_failed_smoke_also_blocks_previously_ready_models(self):
        result = self.exercise_queue(fail_model='PU-GAT')
        self.assertEqual(result['calls'],[('PSCU',True),('PU-DT',True),('PU-GAT',True)])
        self.assertEqual(result['formal_dirs'],[])
        self.assertEqual(result['gate']['passed_models'],['PSCU','PU-DT'])
        self.assertFalse(result['gate']['formal_training_allowed'])

    def test_all_smokes_pass_before_serial_formal_training(self):
        result = self.exercise_queue()
        self.assertEqual(result['exit_code'],0)
        self.assertEqual(result['calls'],[(name,True) for name in queue.MODELS]
                         +[(name,False) for name in queue.MODELS])
        self.assertTrue(result['completed'])
        self.assertEqual(result['summary']['status'],'completed')
        self.assertTrue(result['gate']['formal_training_allowed'])

    def test_smoke_only_never_starts_formal_training(self):
        result = self.exercise_queue(smoke_only=True)
        self.assertEqual(result['calls'],[(name,True) for name in queue.MODELS])
        self.assertEqual(result['formal_dirs'],[])
        self.assertTrue(result['summary']['smoke_only'])

    def test_formal_failure_after_gate_is_recorded_and_next_model_runs(self):
        result = self.exercise_queue(fail_model='PU-DT',fail_phase='training')
        self.assertTrue(result['gate']['formal_training_allowed'])
        self.assertEqual(result['calls'][-3:],[(name,False) for name in queue.MODELS])
        self.assertEqual(result['summary']['status'],'partial')
        self.assertFalse(result['completed'])


if __name__=='__main__':
    unittest.main()
