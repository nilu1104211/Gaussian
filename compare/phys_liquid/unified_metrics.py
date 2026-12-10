"""Eight-network geometry and liquid metrics; traditional scores reuse PU-Gaussian protocol."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'compare'),str(ROOT/'compare/phys_liquid_validation'),str(HERE)]
import evaluate_pugaussian_protocol as traditional
import evaluate_main_metrics as fluid
from fluid_test_common import dump, sample_seed, sha
from geometry_metrics import TriangleDistance, read_obj
from thickness_geometry import basis, measure, select_probes

GEOMETRY_FIELDS = (
    'CD_x1000','HD_x1000','P2F_x1000','P2M_x1000','P2F_P99_x1000','HD_pred_to_gt_x1000','HD_gt_to_pred_x1000',
    'MCFE','HighCurv_MCFE','MCFE_3h','MCFE_5h','MCFE_8h','MCFE_common_valid_fraction',
    'extent_RMSE_percent','extent_MAE_x_percent','extent_MAE_y_percent','extent_MAE_z_percent',
    'extent_signed_delta_x_percent','extent_signed_delta_y_percent','extent_signed_delta_z_percent',
    'extent_lower_x_percent','extent_lower_y_percent','extent_lower_z_percent',
    'extent_upper_x_percent','extent_upper_y_percent','extent_upper_z_percent',
    'CD_fixed_L_x1000','HD_fixed_L_percent','P2F_fixed_L_x1000',
    'NN_CV','duplicate_fraction','Fscore_0p005L','Fscore_0p01L','Fscore_0p02L')
THICKNESS_FIELDS = ('recovery','MAE_L','relative_MAE','common_MAE_L','common_relative_MAE')
DRE_STATUS = 'N/A: no verified per-frame container pose; no proxy substituted'
RVE_STATUS = 'N/A: no independently validated reconstruction/volume protocol for these point sets'
MAIN_FIELDS = ('CD_x1000','HD_x1000','P2F_x1000','P2M_x1000','MCFE','extent_RMSE_percent',
               'thickness_error_percent','bilateral_recovery_percent')


def average(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return float(np.mean(values,dtype=np.float64)) if values else None


def scene_in_saved_coordinates(vertices, faces, center, scale):
    """Map GT mesh to saved prediction coordinates, then use the existing Open3D readout."""
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector((vertices-center)/scale),
                                    o3d.utility.Vector3iVector(faces))
    scene = o3d.t.geometry.RaycastingScene(nthreads=1)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def shared_mesh_scores(points_L, distance):
    """Prior fluid P2M: exact float64 point-to-triangle distances in common sequence-L coordinates."""
    return dict(P2M_x1000=float(distance.query(points_L).mean()*1000))


def gt_probes(vertices, faces, length, sequence, frame, mesh_hash, folder):
    """GT-only cache; exactly the prior thickness seed, origin and probe algorithm."""
    origin = vertices.mean(axis=0)
    path = folder/sequence/f'{frame:04d}.npz'
    seed = int.from_bytes(hashlib.sha256(f'20261201|{sequence}|{frame}|thickness_GT_probes'.encode()).digest()[:4],'little') % (2**31)
    algorithm = sha(ROOT/'compare/phys_liquid_validation/thickness_geometry.py')
    if path.exists():
        with np.load(path,allow_pickle=False) as saved:
            if (str(saved['mesh_sha256'])!=mesh_hash or str(saved['algorithm_sha256'])!=algorithm
                    or int(saved['seed'])!=seed or float(saved['L'])!=length
                    or not np.array_equal(saved['origin'],origin)):
                raise ValueError(f'Changed GT thickness cache: {path}')
            mid, normal, depths = saved['mid'].copy(), saved['normal'].copy(), saved['depth_L'].copy()
            h, status = float(saved['h_L']), str(saved['mesh_status'])
        u,v = basis(normal)
        probes = [(mid[i],normal[i],u[i],v[i],depths[i]) for i in range(len(depths))]
    else:
        probes,h,status = select_probes((vertices-origin)/length,faces,np.random.default_rng(seed))
        depths = np.asarray([probe[4] for probe in probes])
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,mid=np.asarray([p[0] for p in probes]).reshape(-1,3),
            normal=np.asarray([p[1] for p in probes]).reshape(-1,3),depth_L=depths,origin=origin,L=length,
            h_L=h,mesh_status=status,mesh_sha256=mesh_hash,algorithm_sha256=algorithm,seed=seed)
    return probes,h,status,depths,origin


def thickness_records(clouds, probes, h, depths, status, sequence, frame):
    measurements = {model:measure(points,probes,h) for model,points in clouds.items()}
    common = np.logical_and.reduce([np.isfinite(values).all(axis=1) for values in measurements.values()])
    rows = []
    for region, mask in [('all',np.ones(len(depths),dtype=bool)),('thin',depths<=8*h)]:
        count = int(mask.sum())
        for model, sides in measurements.items():
            recovered = mask & np.isfinite(sides).all(axis=1)
            shared = common & recovered
            errors = np.abs(sides[:,0]-sides[:,1])
            def chosen(values, valid):
                return float(values[valid].mean()) if valid.any() else None
            rows.append(dict(model=model,sequence_id=sequence,frame_id=frame,region=region,
                mesh_status=status,eligible_probes=count,bilateral_count=int(recovered.sum()),
                common_count=int(shared.sum()),recovery=float(recovered.sum()/count) if count else None,
                MAE_L=chosen(errors,recovered),relative_MAE=chosen(errors/depths,recovered),
                common_MAE_L=chosen(errors,shared),common_relative_MAE=chosen(errors/depths,shared)))
    return rows


def evaluate_frame(job):
    data,cases,out,row,config,protocol_hash,hashes = job
    base_job = (data,cases,out/'fluid_geometry',row,config,protocol_hash,hashes)
    base = fluid.evaluate_frame(base_job)
    sequence,frame = row['sequence_id'],int(row['frame_id'])
    gt_xyz_hash = sha(data/row['gt_path'])
    cache = out/'frames'/sequence/f'{frame:04d}.json'
    if cache.exists():
        saved = fluid.read(cache)
        for key in ('protocol_sha256','prediction_hashes','input_sha256','bundle_sha256','mesh_sha256'):
            if saved[key]!=base[key]:
                raise ValueError(f'Changed unified frame cache: {cache}/{key}')
        if saved.get('gt_xyz_sha256')!=gt_xyz_hash:
            raise ValueError(f'Changed GT XYZ: {sequence}/{frame}')
        return saved
    with np.load(data/row['bundle_path'],allow_pickle=False) as bundle:
        gt_saved = bundle['gt'].astype(np.float32)
        scale,center = float(bundle['scale']),bundle['center'].copy()
    gt_text = traditional.read_points(data/row['gt_path'],8192)
    if not np.array_equal(gt_text,gt_saved):
        raise ValueError(f'GT XYZ/bundle differ: {sequence}/{frame}')
    base['gt_xyz_sha256'] = gt_xyz_hash
    length,origin = config['L'],np.array(config['origin'])
    vertices,faces = read_obj(data/row['reference_mesh_path'])
    area = np.linalg.norm(np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]]),axis=1)
    faces = faces[area>0]
    if not len(faces):
        raise ValueError('No positive-area mesh faces')
    scene = scene_in_saved_coordinates(vertices,faces,center,scale)
    mesh_distance = TriangleDistance((vertices-origin)/length,faces)
    mesh_points = vertices[np.unique(faces)]
    mesh_span = np.ptp(mesh_points,axis=0)/length
    mesh_lo, mesh_hi = (mesh_points.min(0)-origin)/length, (mesh_points.max(0)-origin)/length
    gt_L = (gt_saved.astype(np.float64)*scale+center-origin)/length
    gt_tree = cKDTree(gt_L)
    clouds = {}
    with np.load(out/'fluid_geometry/curvature'/sequence/f'{frame:04d}.npz',allow_pickle=False) as curves:
        truth,common = curves['gt_curvature'],curves['common']
        high = np.zeros(len(common),dtype=bool)
        if common.any():
            ids = np.flatnonzero(common)
            high[ids[np.argsort(truth[:,common].mean(axis=0))[-max(1,int(np.ceil(common.sum()*.2))):]]] = True
        for model,folder in cases.items():
            file = folder/'predictions'/sequence/f'fluid_mesh_{frame:04d}.npz'
            with np.load(file,allow_pickle=False) as saved:
                prediction = saved['prediction'].copy()
            xyz = (prediction.astype(np.float64)*scale+center-origin)/length
            clouds[model] = xyz
            tree = cKDTree(xyz)
            forward, backward = gt_tree.query(xyz)[0],tree.query(gt_L)[0]
            nn = tree.query(xyz,k=2)[0][:,1]
            span_error = np.ptp(xyz,axis=0)-mesh_span
            lower_error, upper_error = xyz.min(0)-mesh_lo, xyz.max(0)-mesh_hi
            old = base['scores'][model]
            score = {key:value for key,value in old.items() if key!='CD_x1000'}
            # These primary fields call the established implementation without changing its formulas.
            score.update({key+'_x1000':value*1000 for key,value in traditional.point_scores(prediction,gt_text).items()})
            p2f = traditional.p2f_scores(prediction,scene)
            score.update({key+'_x1000':value*1000 for key,value in p2f.items()})
            score.update(shared_mesh_scores(xyz,mesh_distance))
            score.update(CD_fixed_L_x1000=old['CD_x1000'],HD_fixed_L_percent=float(max(forward.max(),backward.max())*100),
                P2F_fixed_L_x1000=float(p2f['P2F']*scale/length*1000),
                NN_CV=float(nn.std()/max(nn.mean(),1e-15)),
                duplicate_fraction=float(1-len(np.unique(prediction,axis=0))/len(prediction)),
                HighCurv_MCFE=float(np.abs(curves[model][:,high]-truth[:,high]).mean()) if common.mean()>=.7 else None)
            for i,axis in enumerate('xyz'):
                score[f'extent_MAE_{axis}_percent'] = float(abs(span_error[i])*100)
                score[f'extent_signed_delta_{axis}_percent'] = float(span_error[i]*100)
                score[f'extent_lower_{axis}_percent'] = float(lower_error[i]*100)
                score[f'extent_upper_{axis}_percent'] = float(upper_error[i]*100)
            for threshold in (.005,.01,.02):
                precision,recall = np.mean(forward<threshold),np.mean(backward<threshold)
                score[f'Fscore_{str(threshold).replace(".","p")}L'] = float(2*precision*recall/(precision+recall)) if precision+recall else 0.
            base['scores'][model] = score
    probes,h,status,depths,probe_origin = gt_probes(vertices,faces,length,sequence,frame,base['mesh_sha256'],out/'gt_probes')
    shift = (origin-probe_origin)/length
    base['thickness'] = thickness_records({model:points+shift for model,points in clouds.items()},probes,h,depths,status,sequence,frame)
    dump(cache,base)
    return base


def summarize_thickness(rows):
    sequences,summary = [],[]
    for region in ('all','thin'):
        for model in sorted({row['model'] for row in rows}):
            subset = [row for row in rows if row['region']==region and row['model']==model]
            by_sequence = []
            for sequence in sorted({row['sequence_id'] for row in subset}):
                cases = [row for row in subset if row['sequence_id']==sequence]
                valid = [row for row in cases if row['eligible_probes']>=8]
                by_sequence.append(dict(model=model,region=region,sequence_id=sequence,frames=len(cases),
                    eligible_frames=len(valid),own_frames=sum(row['MAE_L'] is not None for row in valid),
                    common_frames=sum(row['common_MAE_L'] is not None for row in valid),
                    probes=sum(row['eligible_probes'] for row in valid),bilateral=sum(row['bilateral_count'] for row in valid),
                    common=sum(row['common_count'] for row in valid),**{key:average(valid,key) for key in THICKNESS_FIELDS}))
            sequences.extend(by_sequence)
            summary.append(dict(model=model,region=region,
                eligible_sequences=sum(row['eligible_frames']>0 for row in by_sequence),
                common_sequences=sum(row['common_frames']>0 for row in by_sequence),
                **{key:sum(row[key] for row in by_sequence) for key in ('frames','eligible_frames','own_frames','common_frames','probes','bilateral','common')},
                **{key:average(by_sequence,key) for key in THICKNESS_FIELDS}))
    return sequences,summary


def summarize(results,models,epochs,out):
    grouped = defaultdict(list)
    per_frame = []
    for frame in sorted(results,key=lambda r:(r['sequence_id'],r['frame_id'])):
        for model,score in frame['scores'].items():
            grouped[model,frame['sequence_id']].append(score)
            per_frame.append(dict(model=model,sequence_id=frame['sequence_id'],frame_id=frame['frame_id'],**score))
    per_sequence = []
    for (model,sequence),frames in sorted(grouped.items()):
        per_sequence.append(dict(model=model,sequence_id=sequence,n_frames=len(frames),
            MCFE_valid_frames=sum(row['MCFE'] is not None for row in frames),
            **{key:average(frames,key) for key in GEOMETRY_FIELDS}))
    thickness = [row for frame in results for row in frame['thickness']]
    thick_sequence,thick_summary = summarize_thickness(thickness)
    thick = {(row['model'],row['region']):row for row in thick_summary}
    summary = []
    def percent(value):
        return value*100 if value is not None else None
    for model in models:
        sequences = [row for row in per_sequence if row['model']==model]
        record = dict(model=model,checkpoint_epoch=epochs[model],n_sequences=len(sequences),n_frames=sum(row['n_frames'] for row in sequences),
            **{key:average(sequences,key) for key in GEOMETRY_FIELDS},
            MCFE_valid_frames=sum(row['MCFE_valid_frames'] for row in sequences),
            MCFE_valid_sequences=sum(row['MCFE'] is not None for row in sequences))
        for region,prefix in [('all','thickness'),('thin','thin')]:
            row = thick[model,region]
            record.update({prefix+'_common_relative_MAE_percent':percent(row['common_relative_MAE']),
                prefix+'_own_relative_MAE_percent':percent(row['relative_MAE']),
                prefix+'_common_MAE_L':row['common_MAE_L'],prefix+'_own_MAE_L':row['MAE_L'],
                prefix+'_bilateral_recovery_percent':percent(row['recovery']),
                **{prefix+'_'+key:row[key] for key in ('eligible_frames','own_frames','common_frames','probes','bilateral','common','eligible_sequences','common_sequences')}})
        record.update(DRE=None,DRE_status=DRE_STATUS,RVE_percent=None,RVE_status=RVE_STATUS)
        record['thickness_error_percent'] = record['thickness_common_relative_MAE_percent']
        record['bilateral_recovery_percent'] = record['thickness_bilateral_recovery_percent']
        summary.append(record)
    compact = [{key:row[key] for key in ('model','checkpoint_epoch','n_sequences','n_frames',*MAIN_FIELDS)} for row in summary]
    for file,rows in [('per_frame',per_frame),('per_sequence',per_sequence),('summary',compact),('diagnostics',summary),
                      ('thickness/per_frame',thickness),('thickness/per_sequence',thick_sequence),('thickness/summary',thick_summary)]:
        fluid.write_csv(out/f'{file}.csv',rows)
    dump(out/'summary.json',compact)
    dump(out/'diagnostics.json',summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--split',choices=('val','test'),default='test')
    parser.add_argument('--sources',type=Path,required=True,help='Mapping MODEL -> inference folder')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--limit',type=int)
    args = parser.parse_args()
    if args.workers<1 or (args.limit is not None and args.limit<1):
        parser.error('workers and limit must be positive')
    cases = {model:Path(folder) for model,folder in fluid.read(args.sources).items()}
    if not cases:
        raise ValueError('No models supplied')
    with (args.data/'sample_manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        all_rows = list(csv.DictReader(stream))
    expected = 810 if args.split == 'val' else 732
    if (len(all_rows)!=expected or len({row['sequence_id'] for row in all_rows})!=10
            or len({(r['sequence_id'],int(r['frame_id'])) for r in all_rows})!=expected
            or not all(row['status']=='success' and row['split']==args.split for row in all_rows)):
        raise ValueError(f'Expected successful {expected}-frame {args.split} manifest')
    rows = all_rows if not args.limit else [all_rows[int(i)] for i in np.linspace(0,len(all_rows)-1,min(args.limit,len(all_rows)))]
    manifest_hash = sha(args.data/'sample_manifest.csv')
    provenance = {}
    for model,folder in cases.items():
        status,saved = fluid.read(folder/'status.json'),fluid.read(folder/'provenance.json')
        if (saved['model']!=model or saved.get('split','test')!=args.split or saved['manifest_sha256']!=manifest_hash or status['state']!='completed'
                or not status.get('checkpoint_unchanged') or not status.get('frozen_state_unchanged')
                or status['checkpoint_selection']!='best.pth' or not saved['selection'].startswith('minimum_validation')
                or status['completed']!=status['expected']):
            raise ValueError(f'Incomplete or incompatible inference: {model}')
        if status['diagnostic'] and (not args.limit or status['expected']!=len(rows)):
            raise ValueError('Diagnostic predictions cannot enter a full evaluation')
        if not status['diagnostic'] and status['expected']!=expected:
            raise ValueError(f'Incomplete {args.split} manifest')
        checkpoint = Path(saved['checkpoint'])
        if checkpoint.exists() and sha(checkpoint)!=saved['checkpoint_sha256']:
            raise ValueError(f'Changed weight: {model}')
        provenance[model] = saved
    configs = fluid.sequence_configuration(args.data,all_rows)
    plan = dict(version='phys_liquid_unified_pugaussian_v1',split=args.split,models=list(cases),frames=len(rows),diagnostic=bool(args.limit),
        main_columns=list(MAIN_FIELDS),directions={key:('higher' if key=='bilateral_recovery_percent' else 'lower') for key in MAIN_FIELDS},
        manifest_sha256=manifest_hash,sequence_configurations=configs,
        checkpoints={model:dict(epoch=p['epoch'],sha256=p['checkpoint_sha256'],selection=p['selection']) for model,p in provenance.items()},
        inference_provenance_sha256={model:sha(folder/'provenance.json') for model,folder in cases.items()},
        traditional=dict(implementation='compare/evaluate_pugaussian_protocol.py',
            CD='independent centroid/max-radius float32 normalization; bidirectional squared NN mean SUM; x1000',
            HD=traditional.HD_DEFINITION,HD_convention=traditional.HD_CONVENTION,HD_scale=1000,
            P2F='existing p2f_scores: unsigned Euclidean point-to-triangle mean in saved prediction coordinates; x1000',
            mesh_transform='(OBJ vertices - recorded Input center) / recorded Input scale; no model-dependent mesh transform'),
        fluid=dict(coordinates='restore saved Input transform; use common first-frame Mesh diagonal L per sequence',
            P2M='exact float64 unsigned Euclidean point-to-triangle mean in sequence-L coordinates; x1000',
            curvature='1024 anchors from 8192 independent SCR reference points; fixed 3h/5h/8h; PCA + quadratic fit; common mask >=70%',
            high_curvature='highest 20% of GT three-scale mean absolute curvature within the common mask',
            extent='RMS x/y/z span differences from positive-area Mesh, divided by L, x100',
            thickness='unchanged GT-only thickness_geometry.select_probes/measure; >=8 eligible probes per frame; thin depth <=8h',
            primary_columns='P2M_x1000, MCFE, extent_RMSE_percent, thickness_error_percent, bilateral_recovery_percent',
            thickness_error_percent='100 * common-probe mean absolute thickness error divided by GT chord; common to all listed models',
            bilateral_recovery_percent='100 * recovered-both-sides / all GT-eligible probes; frame then sequence equal mean',
            thickness_common_mask=list(cases),aggregation='frame mean within sequence, then equal mean of valid sequence means',
            missing='never replace missing / invalid geometry with zero',DRE=DRE_STATUS,RVE=RVE_STATUS),
        qualifications=['Actual inference settings and checkpoint selection are recorded in each prediction folder.',
                        'Traditional independent-normalization CD differs from the earlier shared-L fluid CD; both are labeled separately.'],
        implementation_sha256={str(path.relative_to(ROOT)):sha(path) for path in
            (Path(__file__),HERE/'evaluate_main_metrics.py',HERE/'geometry_metrics.py',HERE/'fluid_test_common.py',
             ROOT/'compare/evaluate_pugaussian_protocol.py',ROOT/'compare/phys_liquid_validation/thickness_geometry.py')})
    protocol_hash = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists() and fluid.read(out/'protocol.json')!=plan:
        raise ValueError('Protocol changed; use a fresh output directory')
    dump(out/'protocol.json',plan)
    started = time.perf_counter()
    results = []
    dump(out/'status.json',dict(state='running',completed=0,expected=len(rows)))
    hashes = {model:p['checkpoint_sha256'] for model,p in provenance.items()}
    try:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate_frame,(args.data,cases,out,row,configs[row['sequence_id']],protocol_hash,hashes)) for row in rows]
            for future in as_completed(futures):
                results.append(future.result())
                if len(results)==1 or len(results)%10==0 or len(results)==len(rows):
                    state = dict(state='running',completed=len(results),expected=len(rows),seconds=round(time.perf_counter()-started,2))
                    dump(out/'status.json',state)
                    print(json.dumps(state),flush=True)
        summary = summarize(results,list(cases),{model:p['epoch'] for model,p in provenance.items()},out)
        dump(out/'status.json',dict(state='completed',completed=len(results),expected=len(rows),models=list(cases),
            diagnostic=bool(args.limit),seconds=round(time.perf_counter()-started,2),all_prediction_and_input_hashes_verified=True,
            traditional_protocol='PU-Gaussian public-code-based unified protocol',
            uncomputable_metrics=dict(DRE=DRE_STATUS,RVE=RVE_STATUS)))
        print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    except BaseException as exc:
        dump(out/'status.json',dict(state='failed',completed=len(results),expected=len(rows),error=repr(exc)))
        raise


if __name__=='__main__':
    main()
