"""Storage parity, corruption detection and restricted I/O-only continuation."""
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native_io_cache as io
import upgrade_native_io as upgrade
from native_training_adapter import PublisherDataset
from retrain_common import read_json, sha256, write_json


def compressed_h5(path, gaussian=False):
    rng = np.random.default_rng(4)
    with h5py.File(path, 'w') as file:
        for size in ((256, 1024, 1536, 5120) if gaussian else (256, 1024)):
            file.create_dataset(f'poisson_{size}', data=rng.normal(size=(9, size, 3)).astype('f4'),
                chunks=(3, min(32, size), 1), compression='gzip')
    return path


def test_cache_values_rng_and_source_are_unchanged_and_cache_is_readonly(tmp_path):
    source = compressed_h5(tmp_path/'source.h5')
    source_hash = sha256(source)
    before = np.random.get_state()
    reader = io.PublisherReader(source, tmp_path/'cache', expected_sha256=source_hash)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    with h5py.File(source, 'r') as original:
        for key in reader.report['files']:
            for index in (8, 0, 4, 1):
                actual = reader.read(key, index)
                assert actual.tobytes() == original[key][index:index+1].tobytes()
                actual.fill(0)
                assert reader.read(key, index).tobytes() == original[key][index:index+1].tobytes()
    assert all(not value.flags.writeable for value in reader.arrays.values())
    reader.close()
    assert sha256(source) == source_hash
    report = io.ensure_cache(source, tmp_path/'cache')
    cached = Path(report['root'])/'poisson_1024.npy'
    with cached.open('r+b') as file:
        file.seek(-1, 2); value=file.read(1); file.seek(-1, 2); file.write(bytes([value[0]^1]))
    with pytest.raises(ValueError, match='integrity'):
        io.PublisherReader(source, tmp_path/'cache')


def test_contiguous_h5_is_not_duplicated_and_wrong_source_digest_is_rejected(tmp_path):
    path = tmp_path/'contiguous.h5'
    with h5py.File(path, 'w') as file:
        file.create_dataset('poisson_1024', data=np.ones((2, 1024, 3), dtype='f4'))
    reader = io.PublisherReader(path, tmp_path/'cache')
    assert reader.report == dict(root=None, files={})
    assert reader.read('poisson_1024', 1).shape == (1, 1024, 3)
    reader.close()
    assert not (tmp_path/'cache').exists()
    compressed = compressed_h5(tmp_path/'compressed.h5')
    with pytest.raises(ValueError, match='changed'):
        io.ensure_cache(compressed, tmp_path/'cache', expected_sha256='wrong')


@pytest.mark.parametrize('kind,random_input', [('E0', True), ('E6', True), ('Grad-PU', False),
                                             ('RepKPU', True), ('PU-Gaussian', True)])
def test_cached_dataset_matches_uncached_augmentation_for_every_method(tmp_path, kind, random_input):
    source = compressed_h5(tmp_path/'source.h5', gaussian=kind=='PU-Gaussian')
    class NativeDataset:
        def __getitem__(self, index):
            backbone = kind in ('E0', 'E6')
            points = self.input_array[0] if backbone else self.input_data[0]
            target = self.label_array['x4'][0] if backbone else self.gt_data[0]
            order = np.random.permutation(len(points))[:256]
            delta = np.random.normal(size=3)*.01
            points = torch.as_tensor((points[order]+delta).copy()).float()
            target = torch.as_tensor((target+delta).copy()).float()
            radius = torch.ones(1)
            if backbone: return points.T,target.T,radius
            if kind=='PU-Gaussian':
                return points,target,radius,torch.as_tensor(self.val[0].copy()),torch.as_tensor(self.x6[0].copy())
            return points,target,radius
    adapter = SimpleNamespace(kind=kind, dataset_class=NativeDataset, args=SimpleNamespace(
        use_random_input=random_input, jitter=False, jitter_sigma=.01, jitter_max=.03))
    old = PublisherDataset(source, adapter, 42, cache_root=False)
    new = PublisherDataset(source, adapter, 42, cache_root=tmp_path/'cache')
    try:
        for epoch in (1, 66):
            old.epoch = new.epoch = epoch
            for index in (8, 1, 4):
                a,b = old[index],new[index]
                assert a.keys()==b.keys()
                assert all(torch.equal(a[key],b[key]) for key in a)
    finally:
        old.close();new.close()


@pytest.fixture
def upgrade_sources(tmp_path, monkeypatch):
    old={'adapter.py':'old','unchanged.py':'fixed'}
    current={'adapter.py':'new','reader.py':'added','unchanged.py':'fixed'}
    rule=tmp_path/'rule.json'
    write_json(rule,dict(files={'adapter.py':dict(before=['old'],after=['new']),
                               'reader.py':dict(before=[None],after=['added'])}))
    monkeypatch.setattr(upgrade,'RULE_PATH',rule)
    return old,current


def test_source_guard_rejects_other_code_changes_and_unrecorded_bypasses(upgrade_sources):
    old,new=upgrade_sources
    assert upgrade.check_io_sources(old,new)==['adapter.py','reader.py']
    with pytest.raises(ValueError,match='unexpected'):
        upgrade.check_io_sources(old,dict(new,**{'unchanged.py':'edited-loss'}))
    with pytest.raises(ValueError,match='unapproved'):
        upgrade.check_io_sources(dict(old,**{'adapter.py':'unknown-old'}),new)
    with pytest.raises(ValueError,match='explicit'):
        upgrade.verify_resume_sources(dict(sources=old,io_resume_sources=new),new)


def test_upgrade_rejects_a_live_worker_even_if_its_queue_parent_has_exited(tmp_path):
    process=tmp_path/'proc/123';process.mkdir(parents=True)
    run=tmp_path/'run'
    args=['python','-B','native_training_worker.py','--config',str(run/'pugan/E0/config.json')]
    (process/'cmdline').write_bytes(b'\0'.join(item.encode() for item in args)+b'\0')
    with pytest.raises(RuntimeError,match='123'):
        upgrade.ensure_workers_stopped(run,tmp_path/'proc')
    upgrade.ensure_workers_stopped(tmp_path/'other-run',tmp_path/'proc')


def test_explicit_upgrade_preserves_training_state_and_original_backup(tmp_path, upgrade_sources):
    old,new=upgrade_sources
    source=tmp_path/'data.h5'
    with h5py.File(source,'w') as file:file.create_dataset('poisson_1024',data=np.ones((2,8,3),dtype='f4'))
    run=tmp_path/'run';job=run/'pugan/E0'
    config=dict(model='E0',output=str(job),data=dict(training_h5=str(source),training_h5_sha256=sha256(source)))
    write_json(run/'run.json',dict(sources=old,jobs=[config],options={'keep':'unchanged'}))
    write_json(job/'config.json',config)
    write_json(job/'status.json',dict(status='training',epoch=65))
    state=dict(sources=old,config=config,epoch=65,global_step=48750,
        model={'weight':torch.randn(3,4)},optimizer={'moment':torch.randn(3,4)},
        scheduler={'last_epoch':65},rng={'numpy':np.random.get_state(),'torch':torch.get_rng_state()},
        epoch_history=[dict(epoch=65,mean_loss=.0019)])
    torch.save(state,job/'last.pth')
    original=sha256(job/'last.pth')
    before=sha256(run/'run.json')
    assert upgrade.upgrade_run(run,new)['checkpoints'][0]['epoch']==65
    assert sha256(job/'last.pth')==original and sha256(run/'run.json')==before
    upgrade.upgrade_run(run,new,apply=True)
    saved=torch.load(job/'last.pth',weights_only=False)
    assert saved['sources']==old and saved['config']==config
    assert saved['epoch']==65 and saved['global_step']==48750
    assert torch.equal(saved['model']['weight'],state['model']['weight'])
    assert torch.equal(saved['optimizer']['moment'],state['optimizer']['moment'])
    assert torch.equal(saved['rng']['torch'],state['rng']['torch'])
    assert np.array_equal(saved['rng']['numpy'][1],state['rng']['numpy'][1])
    assert sha256(job/'io_upgrade_20261130/last.before.pth')==original
    upgrade.verify_resume_sources(saved,new)
    upgrade.verify_resume_sources(read_json(run/'run.json'),new)
    upgrade.upgrade_run(run,new,apply=True)
    assert sha256(job/'io_upgrade_20261130/last.before.pth')==original


def test_io_upgrade_resume_matches_uninterrupted_training(tmp_path, monkeypatch, upgrade_sources):
    import native_training_worker as worker
    from test_native_training import test_worker_resume_matches_uninterrupted_training_and_does_not_touch_tests
    old,new=upgrade_sources
    real_run=worker.run
    calls=[]
    def run(config,resume=False):
        calls.append(resume)
        monkeypatch.setattr(worker,'runtime_sources',lambda: new if resume or len(calls)==1 else old)
        if resume:
            write_json(tmp_path/'run.json',dict(sources=old,jobs=[config],options={}))
            monkeypatch.setattr(io,'ensure_cache',lambda *a,**k:None)
            upgrade.upgrade_run(tmp_path,new,apply=True)
        return real_run(config,resume)
    monkeypatch.setattr(worker,'run',run)
    test_worker_resume_matches_uninterrupted_training_and_does_not_touch_tests(tmp_path,monkeypatch)
    saved=torch.load(tmp_path/'resumed/last.pth',weights_only=False)
    assert saved['sources']==new
    original=torch.load(tmp_path/'resumed/io_upgrade_20261130/last.before.pth',weights_only=False)
    assert original['sources']==old and original['epoch']==1
    assert calls==[False,False,True]
    upgrade.verify_resume_sources(saved,new)
    upgrade.verify_resume_sources(read_json(tmp_path/'run.json'),new)


def test_queue_upgrade_resumes_one_job_and_skips_completed_models(tmp_path, monkeypatch, upgrade_sources):
    import run_native_training as launcher
    import run_retraining
    old,new=upgrade_sources
    source=compressed_h5(tmp_path/'data.h5')
    monkeypatch.setattr(io,'CACHE_ROOT',tmp_path/'read-cache')
    monkeypatch.setattr(run_retraining,'environment',lambda:{})
    monkeypatch.setattr(launcher,'runtime_sources',lambda:old)
    args=launcher.parser().parse_args(['--run-dir',str(tmp_path/'run'),'--cache-root',str(tmp_path/'prepared'),
        '--models','E0','E6','--datasets','pugan','--no-test'])
    calls=[]
    def invoke(command,env,log):
        if any(str(p).endswith('prepare_native_data.py') for p in command):
            write_json(args.cache_root/'manifest.json',dict(datasets={'pugan':dict(
                publisher=dict(training_h5=str(source),training_h5_sha256=sha256(source)),
                test=dict(test_root='fixed',test_shapes=1,test_sha256={}))}))
            return
        config=read_json(command[command.index('--config')+1]);calls.append(config['model'])
        folder=Path(config['output'])
        torch.save(dict(config=config,sources=launcher.runtime_sources(),epoch=2,global_step=6),folder/'last.pth')
        (folder/'final.pth').write_bytes(b'final fixture')
        write_json(folder/'health.json',dict(passed=True))
        write_json(folder/'status.json',dict(status='completed',last_sha256=sha256(folder/'last.pth'),
            final_sha256=sha256(folder/'final.pth'),metrics_dir=None))
    monkeypatch.setattr(launcher,'invoke',invoke)
    launcher.execute(args)
    assert len(calls)==4
    write_json(args.run_dir/'pugan/E0/status.json',dict(status='training',epoch=2))
    args.resume_run,args.run_dir=args.run_dir,None
    monkeypatch.setattr(launcher,'runtime_sources',lambda:new)
    with pytest.raises(ValueError,match='code/options'):
        launcher.execute(args)
    upgrade.upgrade_run(args.resume_run,new,apply=True)
    launcher.execute(args)
    assert calls==['E0','E6','E0','E6','E0']
    assert read_json(args.resume_run/'run.json')['status']=='completed'
