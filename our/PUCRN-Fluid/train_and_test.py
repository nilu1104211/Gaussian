"""Server pipeline: train PUCRN-Fluid, freeze best, then run the unified nine-model test."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from project import HERE,ROOT,METRICS
from fluid_test_common import dump,sha
from retrain_common import read_json
from run_unified import GROUPS,run_logged


def completed_training(folder,args,smoke=False):
    """Do not reopen/re-save a finished training checkpoint when only evaluation resumes."""
    if not (folder/'config.json').exists():
        return False
    config=read_json(folder/'config.json')
    expected=dict(variant=args.variant,epochs=1 if smoke else args.epochs,batch_size=args.batch_size,
                  seed=args.seed,validation_interval=args.val_every,smoke=smoke,device='cuda')
    for key,value in expected.items():
        if config.get(key)!=value:
            raise ValueError(f'Existing training config differs: {folder}/{key}; use its original arguments or a fresh directory')
    if args.backend=='reference' and config['pointnet_backend']!='reference':
        raise ValueError('Existing PointNet backend differs')
    if config['patch_manifest_sha256']!=sha(args.patches/'manifest.json'):
        raise ValueError('Training patch manifest changed')
    for relative,expected_hash in config['sources'].items():
        content=(ROOT/relative).read_bytes()
        if expected_hash not in (hashlib.sha256(content).hexdigest(),hashlib.sha256(content.replace(b'\r\n',b'\n')).hexdigest()):
            raise ValueError(f'Training source changed: {relative}')
    if not all((folder/name).exists() for name in ('epochs.csv','best.pth','last.pth')):
        return False
    with (folder/'epochs.csv').open(encoding='utf-8-sig',newline='') as stream:
        history=list(csv.DictReader(stream))
    return [int(row['epoch']) for row in history]==list(range(1,expected['epochs']+1))


def commands(args):
    training=args.training_output or ROOT/'compare/phys-liquid-training-runs/pucrn-fluid-v1'/args.variant
    output=args.test_output or ROOT/'compare/phys-liquid-runs/pucrn-fluid-v1'/f'{args.variant}-{args.merge}-unified-best-v1'
    name=args.name or ('PUCRN-Fluid' if args.variant=='consensus' and args.merge=='fps' else f'PUCRN-Fluid-{args.variant}-{args.merge}')
    training,output=training.resolve(),output.resolve()
    smoke=training.parent/f'smoke-{args.variant}-bs{args.batch_size}'
    base=[sys.executable,'-u','-B',str(HERE/'train_fluid.py'),'--variant',args.variant,'--patches',str(args.patches),
          '--batch-size',str(args.batch_size),'--seed',str(args.seed),'--val-every',str(args.val_every),
          '--backend',args.backend,'--device','cuda','--resume']
    steps=[]
    if not completed_training(training,args):
        if not completed_training(smoke,args,True):
            steps.append(('training-smoke',base+['--output',str(smoke),'--smoke']))
        steps.append(('training',base+['--output',str(training),'--epochs',str(args.epochs)]))
    inference=[sys.executable,'-u','-B',str(HERE/'infer_unified.py'),'--training',str(training),'--data',str(args.data),
               '--name',name,'--merge',args.merge]
    steps += [('inference-smoke',inference+['--run',str(output/'smoke'),'--limit','1']),
              ('inference',inference+['--run',str(output)])]
    evaluation=[sys.executable,'-u','-B',str(METRICS/'run_unified.py'),'--data',str(args.data),'--output',str(output),
                '--workers',str(args.workers),'--extra-prediction',f'{name}={output/name}',
                '--reuse-run',str(args.baseline_run)]
    steps.append(('unified-test',evaluation))
    return training,output,name,steps


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant',choices=('crn','gaussian','mean','consensus'),default='consensus')
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--val-every',type=int,default=5)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--backend',choices=('reference','auto'),default='reference')
    parser.add_argument('--merge',choices=('fps','anchored','supported'),default='fps')
    parser.add_argument('--name')
    parser.add_argument('--patches',type=Path,default=ROOT.parent/'fluid_resampling/processed/training_patches_256_1024_v1')
    parser.add_argument('--data',type=Path,default=ROOT.parent/'fluid_resampling/processed/test_full_boundary_2048_8192_v1')
    parser.add_argument('--training-output',type=Path)
    parser.add_argument('--test-output',type=Path)
    parser.add_argument('--baseline-run',type=Path,default=ROOT/'compare/phys-liquid-runs/20261209_fluid_unified_best_v1')
    parser.add_argument('--print-commands',action='store_true',help='Print the pipeline without loading a network or executing training/testing')
    args=parser.parse_args()
    if min(args.epochs,args.batch_size,args.val_every,args.workers)<1:
        parser.error('epochs, batch size, validation interval and workers must be positive')
    if args.name and (args.name in ('.','..') or '/' in args.name or '\\' in args.name or args.name in GROUPS):
        parser.error('Use a single safe case name')
    training,output,name,steps=commands(args)
    print(json.dumps(dict(training=str(training),test_output=str(output),name=name,variant=args.variant,merge=args.merge,
                         steps=[dict(name=label,command=command) for label,command in steps]),ensure_ascii=False,indent=2),flush=True)
    if args.print_commands:
        return
    environment=os.environ.copy()
    libraries=[ROOT/'compare/.physliquid-runtime/added_networks/python',ROOT/'compare/.pugaussian-runtime/python',ROOT/'compare/.physliquid-runtime/python']
    environment['PYTHONPATH']=os.pathsep.join([str(path) for path in libraries]+[environment.get('PYTHONPATH','')])
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        environment[key]='1'
    for label,command in steps:
        print(f'Starting {label}',flush=True)
        dump(output/'pipeline_status.json',dict(state='running',step=label,training=str(training),model=name))
        try:
            run_logged(command,output/'logs'/f'{name}-{label}.log',environment)
        except BaseException as exc:
            dump(output/'pipeline_status.json',dict(state='failed',step=label,error=repr(exc)))
            raise
    dump(output/'pipeline_status.json',dict(state='completed',summary=str(output/'metrics_unified_v1/summary.csv')))
    print(f"Finished: {output/'metrics_unified_v1/summary.csv'}",flush=True)


if __name__=='__main__':
    main()
