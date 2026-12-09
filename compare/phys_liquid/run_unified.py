"""Prepare and run the eight frozen networks and one unified server evaluation."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from fluid_test_common import dump, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GROUPS = {'RepKPU':'fluid-three-v2','PU-CRN':'fluid-three-v2','Grad-PU':'fluid-three-v2',
          'ANCF-Net':'fluid-extra-v1','PointPAD':'fluid-extra-v1',
          'PSCU':'fluid-added-v3','PU-DT':'fluid-added-v3','PU-GAT':'fluid-added-v3'}
ADDED = ('PSCU','PU-DT','PU-GAT')
DATA = ROOT.parent/'fluid_resampling/processed/test_full_boundary_2048_8192_v1'
OUTPUT = ROOT/'compare/phys-liquid-runs/20261209_fluid_unified_best_v1'
WARNINGS = {
    'ANCF-Net':'Historical best epoch10 retained; local validation update scale is known to differ from full-frame inference.',
    'Grad-PU':'Historical best epoch1 and native step500 retained; validation scale and inference sensitivity remain documented limitations.',
    'PU-GAT':'Historical native training quirks are retained; this evaluates its existing best checkpoint.'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def checkpoint_plan(model):
    folder = ROOT/'compare/phys-liquid-training-runs'/GROUPS[model]/model
    config,status,manifest = [read(folder/name) for name in ('config.json','status.json','manifest.json')]
    if status['status']!='completed' or config['smoke'] or config['diagnostic']:
        raise ValueError(f'Expected completed formal training: {model}')
    if status['epoch']!=config['epochs']:
        raise ValueError(f'Incomplete training epoch budget: {model}')
    with (folder/'epochs.csv').open(encoding='utf-8-sig',newline='') as stream:
        history = list(csv.DictReader(stream))
    key = 'validation_CD_sq' if model in ADDED else 'val_patch_CD_sq'
    epoch,value = min([(int(row['epoch']),float(row[key])) for row in history if row[key]],key=lambda row:row[1])
    checkpoint = folder/'best.pth'
    digest = sha(checkpoint)
    if status.get('best_sha256') and status['best_sha256']!=digest:
        raise ValueError(f'Best checkpoint hash mismatch: {model}')
    for relative,expected in manifest['sources'].items():
        content = (ROOT/relative).read_bytes()
        if expected not in (hashlib.sha256(content).hexdigest(),hashlib.sha256(content.replace(b'\r\n',b'\n')).hexdigest()):
            raise ValueError(f'Training source changed: {model}/{relative}')
    return dict(model=model,training_run=str(folder.parent),checkpoint=str(checkpoint),checkpoint_sha256=digest,
                best_epoch=epoch,selection_validation_CD=value,config=config,
                qualification=WARNINGS.get(model))


def reusable(folder,record,manifest_hash,expected,diagnostic):
    if not (folder/'status.json').is_file() or not (folder/'provenance.json').is_file():
        return False
    status,saved = read(folder/'status.json'),read(folder/'provenance.json')
    return (status['state']=='completed' and status['completed']==expected and status['expected']==expected
        and status['diagnostic']==diagnostic and status.get('frozen_state_unchanged') and status.get('checkpoint_unchanged')
        and status['checkpoint_selection']=='best.pth' and saved['model']==record['model']
        and saved['manifest_sha256']==manifest_hash and saved['checkpoint_sha256']==record['checkpoint_sha256']
        and saved['epoch']==record['best_epoch'] and saved['training_config']==record['config']
        and saved['selection'].startswith('minimum_validation'))


def parse_extra(value):
    name,separator,folder = value.partition('=')
    if (not separator or not folder or not name or name in ('.','..')
            or '/' in name or '\\' in name or name in GROUPS):
        raise argparse.ArgumentTypeError('Expected UNIQUE_MODEL=/completed/inference/folder')
    return name,Path(folder).expanduser().resolve()


def extra_record(name,folder,manifest_hash,expected,diagnostic):
    saved = read(folder/'provenance.json')
    record = dict(model=name,checkpoint=saved['checkpoint'],checkpoint_sha256=saved['checkpoint_sha256'],
                  best_epoch=saved['epoch'],config=saved['training_config'],
                  qualification=saved.get('inference_notes'))
    checkpoint = Path(record['checkpoint'])
    if (not checkpoint.is_file() or sha(checkpoint)!=record['checkpoint_sha256']
            or not reusable(folder,record,manifest_hash,expected,diagnostic)):
        raise ValueError(f'Expected completed, matching best-weight extra prediction: {name}')
    return record


def worker_command(model,record,data,run,limit):
    command = [sys.executable,'-u','-B',str(HERE/('infer_added.py' if model in ADDED else 'infer_trained.py')),
               '--model',model,'--data',str(data),'--run',str(run),'--resume']
    if model not in ADDED:
        command += ['--training-run',record['training_run'],'--checkpoint','best']
    if limit:
        command += ['--limit',str(limit)]
    return command


def run_logged(command,log,environment):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8',buffering=1) as stream:
        process = subprocess.Popen(command,cwd=ROOT,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                   text=True,encoding='utf-8',errors='replace',bufsize=1)
        try:
            for line in process.stdout:
                print(line,end='',flush=True)
                stream.write(line)
            code = process.wait()
            if code:
                raise subprocess.CalledProcessError(code,command)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--models',choices=list(GROUPS),nargs='+',default=list(GROUPS))
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--reuse-run',type=Path,action='append',default=[],help='Additional inference roots to reuse after checkpoint/input checks')
    parser.add_argument('--extra-prediction',type=parse_extra,action='append',default=[],help='Include a completed custom method in the same metric cohort: MODEL=/inference/folder')
    parser.add_argument('--no-reuse',action='store_true',help='Do not search older full-test runs (current output can still resume)')
    parser.add_argument('--preflight-only',action='store_true',help='Inspect files/hashes and print the plan; never import a model or execute CUDA')
    parser.add_argument('--limit',type=int,help='Diagnostic subset; a suffix is added to the output directory')
    args = parser.parse_args()
    if len(set(args.models))!=len(args.models) or args.workers<1 or (args.limit is not None and args.limit<1):
        parser.error('Invalid models/workers/limit')
    if len({name for name,_ in args.extra_prediction})!=len(args.extra_prediction):
        parser.error('Duplicate extra model name')
    args.data,args.output = args.data.resolve(),args.output.resolve()
    if args.limit:
        args.limit = min(args.limit,732)
        args.output = args.output.with_name(args.output.name+f'_diagnostic_{args.limit}')
    with (args.data/'sample_manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows)!=732 or len({row['sequence_id'] for row in rows})!=10
            or not all(row['split']=='test' and row['status']=='success' for row in rows)):
        raise ValueError('Expected complete successful 732-frame test manifest')
    manifest_hash = sha(args.data/'sample_manifest.csv')
    records = {model:checkpoint_plan(model) for model in args.models}
    candidates = [args.output]
    if not args.no_reuse and not args.limit:
        candidates += [path.resolve() for path in args.reuse_run]
        candidates += [ROOT/'compare/phys-liquid-runs'/name for name in
            ('20261209_fluid_added_three_best','20261204_fluid_four_best')]
    sources,missing = {},[]
    for model,record in records.items():
        for root in candidates:
            if reusable(root/model,record,manifest_hash,args.limit or 732,bool(args.limit)):
                sources[model] = str(root/model)
                break
        else:
            sources[model] = str(args.output/model)
            missing.append(model)
    for name,folder in args.extra_prediction:
        records[name] = extra_record(name,folder,manifest_hash,args.limit or 732,bool(args.limit))
        sources[name] = str(folder)
    cohort = list(records)
    plan = dict(models=cohort,frames=args.limit or 732,diagnostic=bool(args.limit),
        data=str(args.data),output=str(args.output),manifest_sha256=manifest_hash,
        prediction_sources=sources,needs_inference=missing,
        weights={model:{key:value for key,value in record.items() if key!='config'} for model,record in records.items()},
        metrics='PU-Gaussian CD/HD/P2F + fluid P2M/MCFE/extent/thickness/bilateral; auxiliary diagnostics separate')
    print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)
    if args.preflight_only:
        return
    args.output.mkdir(parents=True,exist_ok=True)
    dump(args.output/'run_plan.json',plan)
    environment = os.environ.copy()
    runtime = [ROOT/'compare/.physliquid-runtime/added_networks/python',ROOT/'compare/.pugaussian-runtime/python',ROOT/'compare/.physliquid-runtime/python']
    environment['PYTHONPATH'] = os.pathsep.join([str(path) for path in runtime]+[environment.get('PYTHONPATH','')])
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        environment[key] = '1'
    try:
        # All missing native paths must pass one frame before any full inference begins.
        for model in missing:
            print(f'Checking {model} on one frame',flush=True)
            run_logged(worker_command(model,records[model],args.data,args.output/'smoke',1),args.output/'logs'/f'{model}-smoke.log',environment)
        for model in missing:
            print(f'Predicting {model}: {args.limit or 732} frames',flush=True)
            run_logged(worker_command(model,records[model],args.data,args.output,args.limit),args.output/'logs'/f'{model}-inference.log',environment)
        dump(args.output/'prediction_sources.json',sources)
        command = [sys.executable,'-u','-B',str(HERE/'unified_metrics.py'),'--data',str(args.data),
            '--sources',str(args.output/'prediction_sources.json'),'--output',str(args.output/'metrics_unified_v1'),
            '--workers',str(args.workers)]
        if args.limit:
            command += ['--limit',str(args.limit)]
        run_logged(command,args.output/'logs/metrics.log',environment)
        dump(args.output/'status.json',dict(state='completed',models=cohort,frames=args.limit or 732,diagnostic=bool(args.limit),
            summary=str(args.output/'metrics_unified_v1/summary.csv')))
        print(f"Results: {args.output/'metrics_unified_v1/summary.csv'}",flush=True)
    except BaseException as exc:
        dump(args.output/'status.json',dict(state='failed',error=repr(exc)))
        raise


if __name__=='__main__':
    main()
