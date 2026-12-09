"""CD, common-mask MCFE and mesh extent from frozen full-frame predictions.

No training, weight updates, output renormalization or physical-loss claims.
All --models share the same GT anchors and the same curvature validity mask.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
from geometry_metrics import curvature, read_obj
from fluid_test_common import dump, sample_seed, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT.parent/'fluid_resampling/processed/test_full_boundary_2048_8192_v1'
RUN = ROOT/'compare/phys-liquid-runs/20261209_fluid_added_three_best'
FIELDS = ('CD_x1000','MCFE','extent_RMSE_percent','MCFE_common_valid_fraction',
          'MCFE_3h','MCFE_5h','MCFE_8h')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sequence_configuration(data, rows):
    """Same first-frame L, origin and fixed 3h/5h/8h as the established evaluator."""
    result = {}
    for row in rows:
        sequence = row['sequence_id']
        if sequence in result:
            continue
        vertices, faces = read_obj(data/row['reference_mesh_path'])
        length = float(np.linalg.norm(vertices.max(0)-vertices.min(0)))
        area = float(np.linalg.norm(np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],
                                             vertices[faces[:,2]]-vertices[faces[:,0]]),axis=1).sum()/2)
        result[sequence] = dict(L=length,origin=vertices.mean(0).tolist(),first_frame=int(row['frame_id']),
            first_area=area,radii_over_L=(np.array([3,5,8])*np.sqrt(area/8192)/length).tolist())
    return result


def evaluate_frame(job):
    data, cases, out, row, config, protocol_hash, checkpoint_hashes = job
    sequence, frame = row['sequence_id'], int(row['frame_id'])
    source = data/row['input_path']
    input_hash = sha(source)
    bundle_hash = sha(data/row['bundle_path'])
    mesh_hash = sha(data/row['reference_mesh_path'])
    paths = {model:folder/'predictions'/sequence/f'fluid_mesh_{frame:04d}.npz' for model,folder in cases.items()}
    prediction_hashes = {model:sha(path) for model,path in paths.items()}
    path = out/'frames'/sequence/f'{frame:04d}.json'
    if path.exists():
        result = read(path)
        if (result['protocol_sha256']!=protocol_hash or result['prediction_hashes']!=prediction_hashes
                or result['input_sha256']!=input_hash or result['bundle_sha256']!=bundle_hash
                or result['mesh_sha256']!=mesh_hash):
            raise ValueError(f'Changed cached frame {sequence}/{frame}')
        if not (out/'curvature'/sequence/f'{frame:04d}.npz').exists():
            raise ValueError('Missing curvature cache; use a new output directory')
        return result
    with np.load(data/row['bundle_path'], allow_pickle=False) as bundle:
        scale, center = float(bundle['scale']), bundle['center'].copy()
        gt = bundle['gt'].astype(np.float64)*scale+center
        reference = bundle['scr_reference'].astype(np.float64)*scale+center
    length, origin = config['L'], np.array(config['origin'])
    gt, reference = (gt-origin)/length, (reference-origin)/length
    vertices, faces = read_obj(data/row['reference_mesh_path'])
    mesh_span = np.ptp((vertices[np.unique(faces)]-origin)/length,axis=0)
    indices = np.sort(np.random.default_rng(sample_seed(sequence,frame)).choice(8192,1024,replace=False))
    anchors = reference[indices]
    radii = config['radii_over_L']
    truth = np.stack([curvature(reference,anchors,r)[0] for r in radii])
    common = np.isfinite(truth).all(axis=0)
    gt_tree = cKDTree(gt)
    scores, curves = {}, {}
    for model, file in paths.items():
        with np.load(file,allow_pickle=False) as saved:
            prediction = saved['prediction'].copy()
            if (prediction.shape!=(8192,3) or prediction.dtype!=np.float32 or not np.isfinite(prediction).all()
                    or str(saved['input_sha256'])!=input_hash
                    or str(saved['checkpoint_sha256'])!=checkpoint_hashes[model]):
                raise ValueError(f'Invalid prediction {model}/{sequence}/{frame}')
        text = np.loadtxt(file.with_suffix('.xyz'),dtype=np.float32)
        if not np.array_equal(prediction,text):
            raise ValueError(f'XYZ/NPZ mismatch: {file}')
        prediction = (prediction.astype(np.float64)*scale+center-origin)/length
        tree = cKDTree(prediction)
        cd = np.mean(gt_tree.query(prediction)[0]**2)+np.mean(tree.query(gt)[0]**2)
        nearest = prediction[tree.query(anchors)[1]]
        values = np.stack([curvature(prediction,nearest,r)[0] for r in radii])
        common &= np.isfinite(values).all(axis=0)
        curves[model] = values
        scores[model] = dict(CD_x1000=float(cd*1000),
            extent_RMSE_percent=float(np.sqrt(np.mean((np.ptp(prediction,axis=0)-mesh_span)**2))*100))
    fraction = float(common.mean())
    for model, values in curves.items():
        errors = np.abs(values[:,common]-truth[:,common])
        scores[model].update(MCFE=float(errors.mean()) if fraction>=.7 else None,
                             MCFE_common_valid_fraction=fraction)
        for i, multiplier in enumerate((3,5,8)):
            scores[model][f'MCFE_{multiplier}h'] = float(errors[i].mean()) if fraction>=.7 else None
    arrays = out/'curvature'/sequence/f'{frame:04d}.npz'
    arrays.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(arrays,anchor_indices=indices,gt_curvature=truth,common=common,**curves)
    result = dict(sequence_id=sequence,frame_id=frame,protocol_sha256=protocol_hash,
        prediction_hashes=prediction_hashes,input_sha256=input_hash,bundle_sha256=bundle_hash,
        mesh_sha256=mesh_hash,scores=scores)
    dump(path,result)
    return result


def summarize(results, models, epochs, out):
    grouped = defaultdict(list)
    per_frame = []
    for frame in sorted(results,key=lambda r:(r['sequence_id'],r['frame_id'])):
        for model, score in frame['scores'].items():
            grouped[model,frame['sequence_id']].append(score)
            per_frame.append(dict(model=model,sequence_id=frame['sequence_id'],frame_id=frame['frame_id'],**score))
    per_sequence = []
    for (model,sequence), frames in sorted(grouped.items()):
        record = dict(model=model,sequence_id=sequence,n_frames=len(frames),
                      MCFE_valid_frames=sum(frame['MCFE'] is not None for frame in frames))
        for field in FIELDS:
            values = [frame[field] for frame in frames if frame[field] is not None]
            record[field] = float(np.mean(values)) if values else None
        per_sequence.append(record)
    summary = []
    for model in models:
        sequences = [record for record in per_sequence if record['model']==model]
        record = dict(model=model,checkpoint_epoch=epochs[model],n_sequences=len(sequences),
            n_frames=sum(row['n_frames'] for row in sequences),
            MCFE_valid_frames=sum(row['MCFE_valid_frames'] for row in sequences),
            MCFE_valid_sequences=sum(row['MCFE'] is not None for row in sequences))
        for field in FIELDS:
            values = [row[field] for row in sequences if row[field] is not None]
            record[field] = float(np.mean(values)) if values else None
        summary.append(record)
    for name,rows in [('per_frame',per_frame),('per_sequence',per_sequence),('summary',summary)]:
        write_csv(out/f'{name}.csv',rows)
    dump(out/'summary.json',summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--models',nargs='+',default=['PSCU','PU-DT','PU-GAT'])
    parser.add_argument('--reference-run',type=Path,help='Existing four-model inference root; include it in the common MCFE mask')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int,help='Diagnostic subset only; separate output directory required')
    args = parser.parse_args()
    if len(set(args.models))!=len(args.models) or args.workers<1 or (args.limit is not None and args.limit<1):
        raise ValueError('Invalid models/workers/limit')
    cases = {model:args.run/model for model in args.models}
    if args.reference_run:
        for model in ('RepKPU','PU-CRN','ANCF-Net','PointPAD'):
            if model in cases:
                raise ValueError('Duplicate reference model')
            cases[model] = args.reference_run/model
    models = list(cases)
    out = args.output or args.run/('metrics_main_seven' if args.reference_run else 'metrics_main_three')
    out.mkdir(parents=True,exist_ok=True)
    with (args.data/'sample_manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        all_rows = list(csv.DictReader(stream))
    if (len(all_rows)!=732 or len({row['sequence_id'] for row in all_rows})!=10
            or not all(row['split']=='test' and row['status']=='success' for row in all_rows)):
        raise ValueError('Expected successful 732-frame / 10-sequence test manifest')
    rows = all_rows if not args.limit else [all_rows[int(index)] for index in np.linspace(0,len(all_rows)-1,min(args.limit,len(all_rows)))]
    configs = sequence_configuration(args.data,all_rows)
    provenance = {}
    for model,folder in cases.items():
        status, saved = read(folder/'status.json'), read(folder/'provenance.json')
        if (status['state']!='completed' or not status.get('frozen_state_unchanged')
                or not status.get('checkpoint_unchanged') or status['checkpoint_selection']!='best.pth'
                or status['completed']!=status['expected'] or saved['model']!=model
                or saved['manifest_sha256']!=sha(args.data/'sample_manifest.csv')):
            raise ValueError(f'Expected completed frozen best-weight inference: {model}')
        if status['diagnostic']:
            if not args.limit or status['expected']!=len(rows):
                raise ValueError('Diagnostic inference cannot enter a full test')
        elif status['expected']!=732:
            raise ValueError('Incomplete inference split')
        if not saved['selection'].startswith('minimum_validation'):
            raise ValueError('Expected validation-selected weights')
        # The weight may be represented by a different mount when predictions were copied.
        checkpoint = Path(saved['checkpoint'])
        if checkpoint.is_file() and sha(checkpoint)!=saved['checkpoint_sha256']:
            raise ValueError(f'Changed checkpoint: {model}')
        provenance[model] = saved
    plan = dict(version='phys_liquid_main_metrics_v1',models=models,frames=len(rows),diagnostic=bool(args.limit),
        manifest_sha256=sha(args.data/'sample_manifest.csv'),sequence_configurations=configs,
        checkpoints={model:dict(epoch=p['epoch'],sha256=p['checkpoint_sha256'],selection=p['selection']) for model,p in provenance.items()},
        provenance_sha256={model:sha(folder/'provenance.json') for model,folder in cases.items()},
        coordinate='Invert saved Input center/scale, then subtract fixed sequence origin and divide by first-frame Mesh bbox diagonal L',
        CD_x1000='1000 * (mean(pred->GT squared) + mean(GT->pred squared))',
        extent_RMSE_percent='100 * RMS(x/y/z span differences from positive-area Mesh) / L',
        curvature=dict(anchors=1024,reference_points=8192,anchor_reference='independent area-uniform SCR reference',
            seed='SHA256(20261201|sequence|frame)',radii='3h,5h,8h; h=sqrt(first-frame mesh area/8192)',
            min_neighbors=12,max_neighbors=2048,max_design_condition=10000,
            common='GT and all listed models finite at all three scales',minimum_common_valid_fraction=.7,
            center='Nearest predicted point to each fixed GT anchor; PCA + quadratic Monge absolute mean curvature'),
        aggregation='Frame mean within sequence, then equal mean of sequence means; invalid MCFE never filled with zero',
        limitations=['MCFE coverage is explicit; a subset of valid frames/sequences is not a complete-test curvature comparison.',
                      'ANCF-Net reference, when included, retains its old epoch-10 selection. Grad-PU is not included.'],
        implementation_sha256={name:sha(HERE/name) for name in ('evaluate_main_metrics.py','geometry_metrics.py','fluid_test_common.py')})
    protocol_hash = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    if (out/'protocol.json').exists() and read(out/'protocol.json')!=plan:
        raise ValueError('Changed protocol: choose a fresh output directory')
    dump(out/'protocol.json',plan)
    started = time.perf_counter()
    results = []
    dump(out/'status.json',dict(state='running',expected=len(rows),completed=0))
    hashes = {model:p['checkpoint_sha256'] for model,p in provenance.items()}
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate_frame,(args.data,cases,out,row,configs[row['sequence_id']],protocol_hash,hashes)) for row in rows]
            for future in as_completed(futures):
                results.append(future.result())
                if len(results)==1 or len(results)%10==0 or len(results)==len(rows):
                    state = dict(state='running',expected=len(rows),completed=len(results),seconds=round(time.perf_counter()-started,2))
                    dump(out/'status.json',state)
                    print(json.dumps(state),flush=True)
        summary = summarize(results,models,{model:p['epoch'] for model,p in provenance.items()},out)
        dump(out/'status.json',dict(state='completed',expected=len(rows),completed=len(results),models=models,
            sequences=len({row['sequence_id'] for row in results}),diagnostic=bool(args.limit),
            seconds=round(time.perf_counter()-started,2),all_input_and_prediction_hashes_verified=True))
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    except BaseException as exc:
        dump(out/'status.json',dict(state='failed',expected=len(rows),completed=len(results),error=repr(exc)))
        raise


if __name__=='__main__':
    main()
