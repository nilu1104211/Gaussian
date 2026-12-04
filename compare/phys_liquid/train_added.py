"""Phys-Liquid PSCU / PU-DT / PU-GAT: real-data smoke, then resumable training.

PSCU uses whole 2048/8192 frames. PU-DT and PU-GAT use the frozen shared
256/1024 patch pool, with each publisher's original sampling/augmentation.
Each model has a separate worker process and separate best/last/final weights.
All selected models must pass real-data smoke before any formal worker starts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
import errno
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT / 'compare/.physliquid-runtime/added_networks'
LIBRARIES = [RUNTIME/'python', ROOT/'compare/.pugaussian-runtime/python', ROOT/'compare/.physliquid-runtime/python']
sys.path[:0] = [str(path) for path in LIBRARIES if path.is_dir()] + [str(HERE), str(ROOT/'compare')]
from retrain_common import read_json, sha256, stable_seed, write_json
from sample_train_val import require, output_lock, write_csv
from training_data import frame_rows, prepare, aggregate_validation, SPLITS

MODELS = ('PSCU', 'PU-DT', 'PU-GAT')
DEFAULTS = {'PSCU': dict(epochs=100, batch_size=16, seed=5, input_points=2048),
            'PU-DT': dict(epochs=400, batch_size=32, seed=2021, input_points=256),
            'PU-GAT': dict(epochs=100, batch_size=12, seed=2021, input_points=256)}


def sources(model):
    files = [HERE/name for name in ('train_added.py','added_models.py','training_data.py','sample_train_val.py')]
    files += [ROOT/'compare'/name for name in ('retrain_common.py','retrain_adapters.py','retrain_worker.py',
                                              'evaluate_pugaussian_protocol.py')]
    folder = ROOT/'n_compare'/f'{model}-main'
    files += [path for path in folder.rglob('*') if path.is_file()
        and path.suffix in ('.py','.cu','.cpp','.h','.hpp')
        and not set(path.relative_to(folder).parts).intersection({'build','dist','__pycache__'})]
    if model == 'PU-GAT':
        files.append(ROOT/'n_compare/PSCU-main/Chamfer3D/dist_chamfer_3D.py')
    return {path.relative_to(ROOT).as_posix():sha256(path) for path in sorted(set(files))}


def full_frames(base, diagnostic):
    result = {}
    for split in ('train','val'):
        root, rows = frame_rows(base, split, diagnostic)
        print(f'Verifying {split}: {len(rows)} whole frame bundles', flush=True)
        frames = [dict(sequence_id=row['sequence_id'], frame_id=int(row['frame_id']),
            bundle_path=row['bundle_path'], sha256=sha256(root/row['bundle_path'])) for row in rows]
        result[split] = dict(root=str(root), frames=frames,
            metadata={name:sha256(root/name) for name in ('sample_manifest.csv','sampling_config.json','generation_summary.json')})
    result['splits'] = {name:sha256(base/'splits'/SPLITS/name) for name in
        ('train_sequences.txt','val_sequences.txt','test_sequences.txt','frame_assignments.csv')}
    return result


def verify_data(config):
    data = config['data']
    if config['model'] == 'PSCU':
        for split in ('train','val'):
            entry = data[split]
            for name, expected in entry['metadata'].items():
                require(sha256(Path(entry['root'])/name) == expected, f'{split} frame metadata changed')
            for row in entry['frames']:
                require(sha256(Path(entry['root'])/row['bundle_path']) == row['sha256'], 'Frame bundle changed')
        for name, expected in data['splits'].items():
            require(sha256(Path(config['data_root'])/'splits'/SPLITS/name) == expected, 'Sequence split changed')
    else:
        require(sha256(Path(data['manifest'])) == data['manifest_sha256'], 'Patch manifest changed')
        for split in ('train','val'):
            require(sha256(Path(data[split]['path'])) == data[split]['sha256'], f'{split} patches changed')


def runtime_environment():
    env = dict(os.environ)
    paths = [str(path) for path in LIBRARIES if path.is_dir()]
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env.update(PYTHONPATH=os.pathsep.join(paths), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
    return env


def environment():
    import numpy as np
    import torch
    binaries = {name:sha256(module.__file__) for name in
        ('pointnet2_ops._ext','pointnet2._ext','chamfer_3D','knn','emd','emd_cuda')
        for module in [sys.modules.get(name)] if module is not None}
    wrappers = {str(Path(module.__file__).resolve()):sha256(module.__file__)
        for module in list(sys.modules.values()) if getattr(module,'__file__',None)
        and Path(module.__file__).suffix == '.py' and RUNTIME in Path(module.__file__).resolve().parents}
    return dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                native_binaries=binaries, runtime_wrappers=wrappers)


def validate(adapter, dataset, loader, seed):
    import torch
    from retrain_worker import isolated_rng, seed_all
    modes = [(module,module.training) for module in adapter.net.modules()]
    flags = [p.requires_grad for p in adapter.net.parameters()]
    # Check buffers as well as gradients: validation must not change BN statistics.
    before = {name:value.detach().clone() for name,value in adapter.net.state_dict().items()}
    scores = defaultdict(list)
    try:
        adapter.net.eval()
        with isolated_rng(), torch.no_grad():
            seed_all(stable_seed(seed,'fixed-validation'))
            for batch in loader:
                prediction = adapter.predict(batch['input'])
                target = batch['gt'].cuda().contiguous()
                require(prediction.shape == target.shape, 'Prediction/GT shape mismatch')
                require(torch.isfinite(prediction).all().item(), 'Nonfinite prediction')
                forward, backward, _, _ = adapter.distances(prediction, target)
                values = (forward.mean(1)+backward.mean(1)).cpu().tolist()
                for frame,value in zip(batch['frame_index'].tolist(),values):
                    require(math.isfinite(value), 'Nonfinite validation CD')
                    scores[frame].append(value)
        require(flags == [p.requires_grad for p in adapter.net.parameters()], 'Validation changed requires_grad')
        require(all(torch.equal(before[name],value) for name,value in adapter.net.state_dict().items()),
                'Validation changed model parameters/buffers')
        require(sum(map(len,scores.values())) == len(dataset), 'Incomplete validation')
        return aggregate_validation(scores, dataset.info)
    finally:
        for module,mode in modes:
            module.training = mode


def run_worker(config, resume):
    import torch
    from torch.utils.data import DataLoader
    from added_models import AddedAdapter, AddedDataset
    from retrain_worker import seed_all, rng_state, restore_rng, isolated_rng, save_torch
    from smoke_added_networks import operator_checks
    out = Path(config['output'])
    out.mkdir(parents=True, exist_ok=True)
    status_path = out/'status.json'
    train = valid = None
    try:
        require(torch.cuda.is_available(), 'Native training requires CUDA')
        torch.set_num_threads(2)
        verify_data(config)
        provenance = sources(config['model'])
        seed_all(config['model_seed'])
        # Operator tests must not alter the model initialization seed.
        with isolated_rng():
            operators = operator_checks(torch, config['model'])
        adapter = AddedAdapter(config)
        env = environment()
        limit = config['batch_size']*2 if config['smoke'] else None
        train = AddedDataset(adapter,'train',config['data']['train'],limit)
        valid = AddedDataset(adapter,'val',config['data']['val'],2 if config['smoke'] else None)
        drop_last = config['model'] in ('PSCU','PU-GAT')
        generator = torch.Generator()
        loader = DataLoader(train,batch_size=config['batch_size'],shuffle=True,num_workers=0,
                            drop_last=drop_last,generator=generator)
        valid_loader = DataLoader(valid,batch_size=config['batch_size'],shuffle=False,num_workers=0)
        require(len(loader) >= 2, 'Need at least two training batches to verify native warmup/updates; reduce batch size for a diagnostic subset')
        manifest = dict(config=config,sources=provenance,environment=env,native_arguments=adapter.native_args,
            protocol_notes=adapter.notes,operator_checks=operators,train_samples=len(train),
            validation_samples=len(valid),steps_per_epoch=len(loader),
            parameters=sum(p.numel() for p in adapter.net.parameters()),workers=0,
            validation='full frames' if config['model']=='PSCU' else 'fixed patches; frame then equal sequence mean')
        checkpoint = out/'last.pth'
        step, start, history, best = 0,1,[],float('inf')
        if (out/'manifest.json').exists():
            require(resume, 'Existing worker output; use --resume')
            require(read_json(out/'manifest.json') == json.loads(json.dumps(manifest)), 'Resume manifest changed')
        if checkpoint.exists():
            saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
            require(saved['config']==config and saved['sources']==provenance and saved['environment']==env,
                    'Resume config/code/data/environment changed')
            adapter.net.load_state_dict(saved['model'],strict=True)
            adapter.optimizer.load_state_dict(saved['optimizer'])
            adapter.load_extra_state(saved['extra'])
            adapter.health.update(saved['health'])
            step,start,history,best = saved['global_step'],saved['epoch']+1,saved['history'],saved['best']
            restore_rng(saved['rng'])
            del saved
        write_json(out/'manifest.json',manifest)
        write_json(status_path,dict(status='training',epoch=start-1,global_step=step))
        with (out/'training.jsonl').open('a',encoding='utf-8') as log:
            for epoch in range(start,config['epochs']+1):
                generator.manual_seed(stable_seed(config['model_seed'],'shuffle',epoch))
                adapter.epoch_start(epoch)
                started,total,amount,gradient_max,delta_max = time.monotonic(),0.,0,0.,0.
                for index,batch in enumerate(loader,1):
                    metrics = adapter.train_batch(batch,step,epoch)
                    require(all(math.isfinite(float(v)) for v in metrics.values()), 'Nonfinite training metric')
                    count = len(batch['input'])
                    total += metrics['total_loss']*count
                    amount += count
                    gradient_max = max(gradient_max,metrics['gradient_norm'])
                    delta_max = max(delta_max,metrics['parameter_step_max'])
                    step += 1
                    if index==1 or index%config['log_every']==0 or index==len(loader):
                        row = dict(model=config['model'],epoch=epoch,batch=index,batches=len(loader),global_step=step,**metrics)
                        log.write(json.dumps(row)+'\n')
                        log.flush()
                        print(json.dumps(row),flush=True)
                adapter.epoch_end()
                require(gradient_max>0 and delta_max>0,'No effective native model update')
                cd = validate(adapter,valid,valid_loader,config['model_seed'])
                history.append(dict(epoch=epoch,global_step=step,train_loss=total/amount,
                    validation_CD_sq=cd,seconds=time.monotonic()-started,
                    peak_cuda_memory_GB=torch.cuda.max_memory_allocated()/1024**3))
                state = dict(model=adapter.net.state_dict(),model_name=config['model'],config=config,
                             epoch=epoch,global_step=step)
                if cd < best:
                    best = cd
                    save_torch(out/'best.pth',dict(state,validation_CD_sq=cd))
                save_torch(checkpoint,dict(state,optimizer=adapter.optimizer.state_dict(),extra=adapter.extra_state(),
                    health=adapter.health,rng=rng_state(),sources=provenance,environment=env,history=history,best=best))
                write_csv(out/'epochs.csv',history)
                write_json(status_path,dict(status='training',epoch=epoch,global_step=step,validation_CD_sq=cd))
                print(json.dumps(dict(phase='epoch_complete',model=config['model'],**history[-1])),flush=True)
        saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
        save_torch(out/'final.pth',{key:saved[key] for key in ('model','model_name','config','epoch','global_step')})
        write_json(status_path,dict(status='completed',model=config['model'],smoke=config['smoke'],
            diagnostic=config['diagnostic'],epoch=config['epochs'],global_step=step,best_validation_CD_sq=best,
            selection='best.pth: minimum held-out validation CD_sq; final.pth: fixed final epoch',
            final_sha256=sha256(out/'final.pth'),best_sha256=sha256(out/'best.pth'),test_evaluated=False))
    except BaseException as exc:
        write_json(status_path,dict(status='failed',error=f'{type(exc).__name__}: {exc}'))
        raise
    finally:
        for dataset in (train,valid):
            if dataset is not None:
                dataset.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=Path('/home/zk/fluid_resampling'))
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--patch-root',type=Path)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--batch-size',type=int,help='Explicit memory override; otherwise native batch sizes 16/32/12')
    parser.add_argument('--epochs',type=int,help='Explicit epoch budget override; otherwise native 100/400/100')
    parser.add_argument('--patches-per-frame',type=int,default=12)
    parser.add_argument('--val-patches-per-frame',type=int,default=4)
    parser.add_argument('--seed',type=int,default=20261130,help='Frozen patch construction seed')
    parser.add_argument('--log-every',type=int,default=100)
    parser.add_argument('--gat-no-gan',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--diagnostic',action='store_true')
    parser.add_argument('--smoke-only',action='store_true')
    parser.add_argument('--wait-for-training',action='store_true')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run_worker(read_json(args.worker),args.resume)
        return
    require(len(set(args.models))==len(args.models), 'Duplicate models')
    require((args.batch_size is None or args.batch_size>0) and (args.epochs is None or args.epochs>0)
            and min(args.patches_per_frame,args.val_patches_per_frame,args.log_every)>0,'Invalid positive option')
    require(not args.diagnostic or args.smoke_only or args.plan,'Diagnostic subsets are smoke-only')
    base = args.data_root.resolve()
    jobs = [dict(model=model,epochs=args.epochs or DEFAULTS[model]['epochs'],
        batch_size=args.batch_size or DEFAULTS[model]['batch_size'],native=DEFAULTS[model],
        training='2048->8192 full frames' if model=='PSCU' else '256->1024 patches') for model in args.models]
    if args.plan:
        print(json.dumps(dict(jobs=jobs,frames={s:len(frame_rows(base,s,args.diagnostic)[1]) for s in ('train','val')},
            automatic_real_data_smoke=True,all_selected_models_must_pass_smoke=True,
            validation='every epoch; equal sequence mean CD_sq',
            gat_use_gan=not args.gat_no_gan,training_started=False),indent=2),flush=True)
        return
    from run_native_training import invoke
    out = (args.run_dir or ROOT/'compare/phys-liquid-training-runs'/f'fluid-added-{datetime.now():%Y%m%d-%H%M%S}').resolve()
    require(not args.resume or args.run_dir is not None,'Resume requires the original --run-dir')
    # Never write checkpoints into source datasets or frozen split directories.
    for protected in (base/'Phys-Liquid',base/'splits',base/'processed'):
        require(out!=protected and protected not in out.parents and out not in protected.parents,'Run output overlaps protected data')
    lock = ROOT/'compare/.pugaussian-runtime/training.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        waiting = False
        while True:
            try:
                stack.enter_context(output_lock(lock))
                break
            except OSError as exc:
                if not args.wait_for_training or exc.errno not in (errno.EACCES,errno.EAGAIN,errno.EDEADLK):
                    raise
                if not waiting:
                    print('Waiting for current training lock; no CUDA work started.',flush=True)
                    waiting = True
                time.sleep(15)
        out.mkdir(parents=True,exist_ok=True)
        options = {key:str(value.resolve()) if isinstance(value,Path) else value for key,value in vars(args).items()
                   if key not in ('resume','worker','plan')}
        if (out/'run.json').exists():
            require(args.resume and read_json(out/'run.json')==options,'Existing run/options differ; choose a new --run-dir')
        else:
            require(not any(out.iterdir()),'Existing unrecognized output directory')
            write_json(out/'run.json',options)
        data = {}
        if 'PSCU' in args.models:
            data['PSCU'] = full_frames(base,args.diagnostic)
        if any(model!='PSCU' for model in args.models):
            cache = (args.patch_root or base/'processed/training_patches_256_1024_v1').resolve()
            manifest = prepare(base,cache,args.patches_per_frame,args.val_patches_per_frame,args.seed,args.diagnostic)
            patch_data = dict(manifest=str(cache/'manifest.json'),manifest_sha256=sha256(cache/'manifest.json'))
            for split in ('train','val'):
                patch_data[split] = dict(manifest[split],path=str(cache/f'{split}.h5'))
            data.update({model:patch_data for model in args.models if model!='PSCU'})
        env,failed,ready = runtime_environment(),{},[]
        # Test ALL models before spending the formal training budget on any model.
        for smoke in (True,False):
            if not smoke and args.smoke_only:
                break
            for job in jobs:
                model = job['model']
                if not smoke and model not in ready:
                    continue
                dest = out/'smoke'/model if smoke else out/model
                dest.mkdir(parents=True,exist_ok=True)
                config = dict(protocol='phys_liquid_added_native_v1',model=model,output=str(dest),data_root=str(base),
                    data=data[model],epochs=1 if smoke else job['epochs'],batch_size=job['batch_size'],
                    native_defaults=job['native'],model_seed=job['native']['seed'],gat_use_gan=not args.gat_no_gan,
                    smoke=smoke,diagnostic=args.diagnostic,log_every=args.log_every,
                    selection='minimum validation CD_sq; frame then equal sequence average; test excluded')
                config_path = dest/'config.json'
                if config_path.exists():
                    require(read_json(config_path)==config,'Worker configuration changed')
                else:
                    write_json(config_path,config)
                command = [sys.executable,'-B','-u',str(Path(__file__).resolve()),'--worker',str(config_path)]
                if args.resume:
                    command.append('--resume')
                print(f"{'Real-data smoke' if smoke else 'Formal training'} {model}: batch={job['batch_size']}, output={dest}",flush=True)
                try:
                    invoke(command,env,dest/'train.log')
                    status = read_json(dest/'status.json')
                    require(status['status']=='completed','Incomplete worker')
                    if smoke:
                        ready.append(model)
                except (subprocess.CalledProcessError,RuntimeError,ValueError) as exc:
                    failed[model] = dict(phase='smoke' if smoke else 'training',error=str(exc),log=str(dest/'train.log'))
                    print(f'MODEL_FAILED {model}: {exc}; continuing other models.',flush=True)
                write_json(out/'queue_status.json',dict(ready_models=ready,failed_models=failed))
            if smoke:
                passed = not failed and set(ready)==set(args.models)
                gate = dict(status='passed' if passed else 'failed',required_models=args.models,
                    passed_models=ready,failed_models=failed,formal_training_allowed=passed,
                    policy='all selected models must pass real-data smoke before any formal training')
                write_json(out/'smoke_gate.json',gate)
                if not passed:
                    (out/'completed.json').unlink(missing_ok=True)
                    write_json(out/'queue_status.json',dict(status='blocked',reason='smoke_gate_failed',
                        smoke_only=args.smoke_only,diagnostic=args.diagnostic,
                        ready_models=ready,failed_models=failed,formal_training_started=False))
                    print('FORMAL_TRAINING_BLOCKED: all selected models must pass smoke. '
                          f'Failed models: {list(failed)}; no formal worker was started.',flush=True)
                    raise SystemExit(1)
                print('ALL_REAL_DATA_SMOKES_PASSED: '+', '.join(ready),flush=True)
        statuses = {model:read_json((out/'smoke'/model if args.smoke_only else out/model)/'status.json')
            for model in args.models if model not in failed}
        complete = not failed and len(statuses)==len(args.models)
        summary = dict(status='completed' if complete else 'partial',models=statuses,failed_models=failed,
                       smoke_only=args.smoke_only,diagnostic=args.diagnostic)
        write_json(out/'queue_status.json',summary)
        if complete:
            write_json(out/'completed.json',summary)
            print(f'Completed added-model queue: {out}',flush=True)
        else:
            (out/'completed.json').unlink(missing_ok=True)
            print(f'PARTIAL added-model queue: {out}; failed={list(failed)}',flush=True)
            raise SystemExit(1)


if __name__ == '__main__':
    main()
