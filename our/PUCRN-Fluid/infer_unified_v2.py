"""Frozen PUCRN-Fluid best-weight predictions for the shared eight-metric evaluator."""
import argparse
import csv
import hashlib
from pathlib import Path
import random
import time

import numpy as np
import torch
from project import HERE, METRICS, ROOT
from frame import patch_candidates,merge_frame
from PUCRN_v2 import CRNet
from network import point_ops
from fluid_test_common import dump,sample_seed,sha
from retrain_common import read_json
from sample_train_val import output_lock


def load_best(folder, diagnostic=False, control=None):
    config = read_json(folder/'config.json')
    architecture = config.get('architecture', 'PUCRN-Fluid-v1')
    if architecture not in ('PUCRN-Fluid-v1','PUCRN-Fluid-v2','PUCRN-Fluid6'):
        raise ValueError(f'Unknown PUCRN architecture: {architecture}')
    if (config['smoke'] or config.get('dataset_diagnostic')) and not diagnostic:
        raise ValueError('Full testing requires formal training weights')
    for relative,expected in config['sources'].items():
        content = (ROOT/relative).read_bytes()
        if expected not in (hashlib.sha256(content).hexdigest(),hashlib.sha256(content.replace(b'\r\n',b'\n')).hexdigest()):
            raise ValueError(f'Training source changed: {relative}')
    with (folder/'epochs.csv').open(encoding='utf-8-sig',newline='') as stream:
        history = list(csv.DictReader(stream))
    if len(history)!=config['epochs'] or [int(row['epoch']) for row in history]!=list(range(1,config['epochs']+1)):
        raise ValueError('Complete the planned training budget before automatic testing')
    epoch,value = min([(int(row['epoch']),float(row['val_patch_CD_sq'])) for row in history if row['val_patch_CD_sq']],key=lambda row:row[1])
    saved = torch.load(folder/'best.pth',map_location='cpu',weights_only=False)
    last = torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
    if (saved['config']!=config or last['config']!=config or saved['epoch']!=epoch
            or saved['best_cd']!=value or last['epoch']!=config['epochs']
            or last['best_epoch']!=epoch or last['best_cd']!=value):
        raise ValueError('Best/last/config/validation records disagree')
    if not all(torch.isfinite(value).all() for value in saved['model'].values() if torch.is_tensor(value)):
        raise ValueError('Nonfinite best checkpoint')
    del last
    if config['pointnet_backend']=='reference':
        point_ops._cuda_ops=None
    elif point_ops._cuda_ops is None:
        raise RuntimeError('The recorded CUDA PointNet backend is unavailable')
    if control:
        if architecture != 'PUCRN-Fluid-v1' or config['variant'] != 'consensus':
            raise ValueError('Frozen landing controls require the v1 consensus weights')
        from PUCRN_surface_refine import CRNet as SurfaceRefine, HalfNormalControl
        net = HalfNormalControl() if control == 'half_normal' else SurfaceRefine()
    elif architecture == 'PUCRN-Fluid6':
        from train_fluid6 import MODELS
        net = MODELS[config['variant']]()
    elif architecture == 'PUCRN-Fluid-v1':
        from network.PUCRN import CRNet as V1
        net = V1(config['variant'])
    else:
        net = CRNet(config['variant'])
    net = net.cuda().eval().requires_grad_(False)
    loaded = net.load_state_dict(saved['model'],strict=True)
    return net,config,epoch,value,str(loaded)


def run(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with (args.data/'sample_manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    expected = 810 if args.split == 'val' else 732
    if (len(rows)!=expected or len({row['sequence_id'] for row in rows})!=10
            or len({(r['sequence_id'],int(r['frame_id'])) for r in rows})!=expected
            or not all(row['status']=='success' and row['split']==args.split for row in rows)):
        raise ValueError(f'Expected complete {expected}-frame {args.split} split')
    if args.limit:
        rows=[rows[int(i)] for i in np.linspace(0,len(rows)-1,min(args.limit,len(rows)))]
    folder=args.run/args.name
    status_path=folder/'status.json'
    started=time.perf_counter()
    net,config,epoch,value,loaded=load_best(args.training, diagnostic=bool(args.limit), control=args.v1_control)
    checkpoint=args.training/'best.pth'
    provenance=dict(model=args.name,checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),
        epoch=epoch,selection='minimum_validation_patch_CD',selection_validation_patch_CD=value,
        checkpoint_kind='best',training_config=config,strict_load=loaded,variant=config['variant'],merge=args.merge,split=args.split,
        effective_backend=config['pointnet_backend'],manifest_sha256=sha(args.data/'sample_manifest.csv'),
        diagnostic=bool(args.limit),torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),numpy=np.__version__,inference_script_sha256=sha(__file__),
        inference_sources={str(path.relative_to(ROOT)):sha(path) for path in (HERE/'frame.py',METRICS/'fluid_test_common.py')},
        checkpoint_training_domain='PUCRN-Fluid three-stage CD, structure-only experiment',
        inference_notes=['24 overlapping 256-point patches -> native 8192-point full-frame merge.',
                         'Merge mode fixed before test; no test-based selection or additional loss.'])
    if args.v1_control:
        provenance['v1_frozen_landing_control'] = args.v1_control
        for p in (HERE/'fluid6_model.py', HERE/'PUCRN_surface_refine.py'):
            provenance['inference_sources'][str(p.relative_to(ROOT))] = sha(p)
    if (folder/'provenance.json').exists() and read_json(folder/'provenance.json')!=provenance:
        raise ValueError('Existing prediction provenance differs; use a fresh test output')
    dump(folder/'provenance.json',provenance)
    status=dict(model=args.name,state='running',completed=0,expected=len(rows),diagnostic=bool(args.limit),checkpoint_selection='best.pth')
    dump(status_path,status)
    initial={name:value.detach().clone() for name,value in net.state_dict().items()}
    try:
        for index,row in enumerate(rows,1):
            sequence,frame=row['sequence_id'],int(row['frame_id'])
            source=args.data/row['input_path']
            digest=sha(source)
            path=folder/'predictions'/sequence/f'fluid_mesh_{frame:04d}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as saved:
                    if (saved['prediction'].shape!=(8192,3) or not np.isfinite(saved['prediction']).all()
                            or str(saved['input_sha256'])!=digest or str(saved['checkpoint_sha256'])!=provenance['checkpoint_sha256']
                            or not np.array_equal(np.loadtxt(path.with_suffix('.xyz'),dtype=np.float32),saved['prediction'])):
                        raise ValueError(f'Invalid cached prediction {path}')
                status['completed']+=1
                continue
            seed=sample_seed(sequence,frame)
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            observed=np.loadtxt(source,dtype=np.float32)
            torch.cuda.synchronize();tick=time.perf_counter()
            result=merge_frame(observed,patch_candidates(net,observed),args.merge)
            torch.cuda.synchronize();elapsed=time.perf_counter()-tick
            if result.shape!=(8192,3) or not np.isfinite(result).all() or sha(source)!=digest:
                raise ValueError('Invalid prediction or mutated input')
            result=result.astype(np.float32)
            path.parent.mkdir(parents=True,exist_ok=True)
            partial=path.with_suffix('.partial.npz')
            np.savez_compressed(partial,prediction=result,seed=np.int64(seed),
                input_sha256=digest,checkpoint_sha256=provenance['checkpoint_sha256'],inference_seconds=elapsed)
            np.savetxt(path.with_suffix('.xyz'),result,fmt='%.9g')
            partial.replace(path)
            status['completed']+=1
            if index==1 or index%10==0 or index==len(rows):
                status.update(seconds=round(time.perf_counter()-started,2))
                dump(status_path,status)
                print(f'{args.name}: {index}/{len(rows)}; {elapsed:.3f}s/frame',flush=True)
        if not all(torch.equal(initial[name],value) for name,value in net.state_dict().items()):
            raise RuntimeError('Frozen model state changed')
        if sha(checkpoint)!=provenance['checkpoint_sha256']:
            raise RuntimeError('Checkpoint changed during inference')
        status.update(state='completed',frozen_state_unchanged=True,checkpoint_unchanged=True,seconds=round(time.perf_counter()-started,2))
        dump(status_path,status)
    except BaseException as exc:
        status.update(state='failed',error=repr(exc))
        dump(status_path,status)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',required=True,type=Path)
    parser.add_argument('--data',required=True,type=Path)
    parser.add_argument('--split',choices=('val','test'),default='test')
    parser.add_argument('--v1-control',choices=('half_normal','surface_residual'),
                        help='Validation-only landing ablation with the same frozen v1 checkpoint')
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--name',default='PUCRN-Fluid-v2')
    parser.add_argument('--merge',choices=('fps','anchored','supported'),default='fps')
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.v1_control and args.split != 'val':
        parser.error('--v1-control is a validation-only comparison')
    if args.limit is not None and args.limit<1:
        parser.error('--limit must be positive')
    if not args.name or args.name in ('.','..') or '/' in args.name or '\\' in args.name:
        parser.error('Use a single safe model name')
    args.training,args.data,args.run=args.training.resolve(),args.data.resolve(),args.run.resolve()
    args.run.mkdir(parents=True,exist_ok=True)
    with output_lock(args.run/(args.name+'.inference.lock')):
        run(args)
