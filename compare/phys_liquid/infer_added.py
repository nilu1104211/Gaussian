"""Frozen PSCU/PU-DT/PU-GAT best checkpoints on the shared full test split."""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT/'compare/.physliquid-runtime'
LIBRARIES = ([RUNTIME/'added_inference_windows', RUNTIME/'python'] if sys.platform == 'win32' else
             [RUNTIME/'added_networks/python', ROOT/'compare/.pugaussian-runtime/python', RUNTIME/'python'])
sys.path[:0] = [str(path) for path in LIBRARIES if path.is_dir()] + [str(HERE)]
from fluid_test_common import dump, sample_seed, sha

MODELS = ('PSCU', 'PU-DT', 'PU-GAT')
TRAIN = ROOT/'compare/phys-liquid-training-runs/fluid-added-v3'
RUN = ROOT/'compare/phys-liquid-runs/20261209_fluid_added_three_best'
DATA = ROOT.parent/'fluid_resampling/processed/test_full_boundary_2048_8192_v1'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify_knn():
    from knn_cuda import KNN
    checks = []
    with torch.no_grad():
        generator = torch.Generator(device='cuda').manual_seed(917)
        for features in (3, 16):
            ref = torch.randn(2, 67, features, device='cuda', generator=generator)
            query = torch.randn(2, 19, features, device='cuda', generator=generator)
            expected, indices = torch.cdist(query, ref, compute_mode='donot_use_mm_for_euclid_dist').topk(7, largest=False)
            for transposed in (True, False):
                actual, ids = KNN(7, transpose_mode=transposed)(
                    ref if transposed else ref.transpose(1,2).contiguous(),
                    query if transposed else query.transpose(1,2).contiguous())
                if not transposed:
                    actual, ids = actual.transpose(1,2), ids.transpose(1,2)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
                torch.testing.assert_close(ids, indices)
                checks.append(dict(features=features, transpose_mode=transposed, passed=True))
    return checks


def load_model(kind):
    folder = TRAIN/kind
    config, status, manifest = [read(folder/name) for name in ('config.json','status.json','manifest.json')]
    if status['status'] != 'completed' or config['smoke'] or config['diagnostic']:
        raise ValueError('Expected completed formal weights')
    checkpoint = folder/'best.pth'
    if sha(checkpoint) != status['best_sha256']:
        raise ValueError('Best weight hash mismatch')
    for relative, expected in manifest['sources'].items():
        content = (ROOT/relative).read_bytes()
        if expected not in (hashlib.sha256(content).hexdigest(),hashlib.sha256(content.replace(b'\r\n',b'\n')).hexdigest()):
            raise ValueError(f'Training source changed: {relative}')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    with (folder/'epochs.csv').open(encoding='utf-8-sig',newline='') as stream:
        valid = [(int(row['epoch']),float(row['validation_CD_sq'])) for row in csv.DictReader(stream) if row['validation_CD_sq']]
    epoch, value = min(valid,key=lambda pair:pair[1])
    if (saved['config'] != config or saved['model_name'] != kind or saved['epoch'] != epoch
            or saved['validation_CD_sq'] != value):
        raise ValueError('Best checkpoint/config/validation mismatch')
    project = ROOT/'n_compare'/f'{kind}-main'
    sys.path.insert(0,str(project))
    notes, operators = [], {}
    if kind == 'PSCU':
        from models.model import Upsample_Net
        net = Upsample_Net(dim_feat=512).cuda()
        def predict(points):
            return net(torch.from_numpy(points).cuda()[None])[2][0].cpu().numpy()
        notes.append('Native whole-frame forward; val ScalePoints=1 and test ToTensor only; no output renormalization.')
    elif kind == 'PU-GAT':
        from upsampling.networks import Generator
        net = Generator(manifest['native_arguments']).cuda()
        def predict(points):
            return net(torch.from_numpy(points).cuda().T.contiguous()[None])[0].T.contiguous().cpu().numpy()
        notes.append('Native test/test.py: direct 2048-point forward -> 8192; no patch replacement or output normalization.')
    else:
        operators['knn'] = verify_knn()
        from network.model import Model
        from utils import pc_util
        from pointnet2_ops import pointnet2_utils as ops
        args = SimpleNamespace(**manifest['native_arguments'])
        net = Model(args).cuda()
        def predict(points):
            normalized, center, scale = pc_util.normalize_point_cloud(points)
            tensor = torch.from_numpy(normalized).cuda()[None]
            seeds = ops.furthest_point_sample(tensor,int(len(points)*args.patch_num_ratio/args.num_point))
            seed_points = tensor[0,seeds[0].long()].cpu().numpy()
            order = np.argsort(np.sum((seed_points[None]-seed_points[:,None])**2,axis=-1))
            patches = pc_util.extract_knn_patch(seed_points,normalized,args.num_point)
            pairs = []
            for index in range(len(seed_points)):
                neighbor = index if args.use_big_patch else pc_util.find_best_neighbor(patches,order[index,1:4],index)
                pairs.append(np.stack([patches[index],patches[neighbor]]))
            inputs, centers, scales = pc_util.normalize_inputs(np.vstack(pairs))
            # Native normalize_inputs returns one transform per pair; expand to its two members.
            centers = centers.repeat_interleave(2,dim=0).cuda()
            scales = scales.repeat_interleave(2,dim=0).cuda()
            predictions = []
            for index in range(len(inputs)):
                block = inputs[index:index+1].transpose(1,2).contiguous().float().cuda()
                with redirect_stdout(io.StringIO()):
                    prediction = net(block)[1].transpose(1,2).contiguous()
                predictions.append(prediction*scales[index:index+1]+centers[index:index+1])
            candidates = torch.cat(predictions).reshape(1,-1,3)
            candidates = candidates*torch.from_numpy(scale).cuda()+torch.from_numpy(center).cuda()
            indices = ops.furthest_point_sample(candidates.contiguous(),8192)
            return candidates[0,indices[0].long()].cpu().numpy()
        notes += ['Native 24 seed patches and paired neighbors, shared pair normalization, refined output, final FPS to 8192.',
                  'Native test has 48 predictions but 24 pair transforms; repeat each pair transform for its two predictions before inversion.',
                  'Native KNN distances and indices checked against direct Euclidean distances.']
    loaded = net.load_state_dict(saved['model'],strict=True)
    net.eval().requires_grad_(False)
    initial = {name:value.detach().clone() for name,value in net.state_dict().items()}
    def unchanged():
        return all(torch.equal(initial[name],value) for name,value in net.state_dict().items())
    metadata = dict(model=kind, checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),epoch=epoch,
        selection='minimum_validation_CD',selection_validation_CD=value,checkpoint_kind='best',strict_load=str(loaded),
        training_config=config, training_manifest_sha256=sha(folder/'manifest.json'),
        training_sources_sha256=manifest['sources'],native_arguments=manifest['native_arguments'],
        inference_notes=notes,operator_checks=operators,
        checkpoint_training_domain='Phys-Liquid added native training v3')
    if kind == 'PU-DT' and sys.platform == 'win32':
        metadata['knn_build'] = read(RUNTIME/'added_inference_windows/build.json')
    return predict, metadata, unchanged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=MODELS,required=True)
    parser.add_argument('--data',type=Path,default=DATA)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with (args.data/'sample_manifest.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows)==732 and len({row['sequence_id'] for row in rows})==10
    assert all(row['split']=='test' and row['status']=='success' for row in rows)
    if args.limit:
        rows = [rows[int(index)] for index in np.linspace(0,len(rows)-1,args.limit)]
    folder=args.run/args.model
    status_path=folder/'status.json'
    if status_path.exists() and not args.resume:
        raise FileExistsError('Use --resume or a new run')
    started=time.perf_counter()
    status=dict(model=args.model,state='loading',expected=len(rows),completed=0,diagnostic=bool(args.limit),checkpoint_selection='best.pth')
    dump(status_path,status)
    try:
        torch.manual_seed(20261201)
        predict,provenance,unchanged=load_model(args.model)
        provenance.update(executable=sys.executable,torch=str(torch.__version__),cuda=torch.version.cuda,
            numpy=np.__version__,gpu=torch.cuda.get_device_name(0),inference_script_sha256=sha(__file__),
            common_helper_sha256=sha(HERE/'fluid_test_common.py'),
            manifest_sha256=sha(args.data/'sample_manifest.csv'),diagnostic=bool(args.limit),
            coordinate_system='Saved dataset-normalized input; invert native patch transforms; metrics invert saved Input transform and divide by fixed sequence L')
        if args.resume and (folder/'provenance.json').exists() and read(folder/'provenance.json')!=provenance:
            raise ValueError('Resume provenance changed')
        dump(folder/'provenance.json',provenance)
        status['state']='running'
        with torch.no_grad():
            for index,row in enumerate(rows,1):
                seq,frame=row['sequence_id'],int(row['frame_id'])
                destination=folder/'predictions'/seq/f'fluid_mesh_{frame:04d}.npz'
                source=args.data/row['input_path']
                digest=sha(source)
                if args.resume and destination.exists():
                    with np.load(destination) as z:
                        assert z['prediction'].shape==(8192,3) and np.isfinite(z['prediction']).all()
                        assert str(z['input_sha256'])==digest and str(z['checkpoint_sha256'])==provenance['checkpoint_sha256']
                    status['completed']+=1
                    continue
                seed=sample_seed(seq,frame)
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
                points=np.loadtxt(source,dtype=np.float32)
                assert points.shape==(2048,3) and np.isfinite(points).all()
                torch.cuda.synchronize(); tick=time.perf_counter()
                result=predict(points)
                torch.cuda.synchronize(); elapsed=time.perf_counter()-tick
                assert result.shape==(8192,3) and np.isfinite(result).all() and sha(source)==digest
                destination.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(destination,prediction=result.astype(np.float32),seed=np.int64(seed),
                    input_sha256=digest,checkpoint_sha256=provenance['checkpoint_sha256'],inference_seconds=elapsed)
                np.savetxt(destination.with_suffix('.xyz'),result,fmt='%.9g')
                status['completed']+=1
                if index%10==0 or index==1 or index==len(rows):
                    status.update(seconds=round(time.perf_counter()-started,3),last_sample=f'{seq}/{frame:04d}',
                                  max_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
                    dump(status_path,status)
                    print(f'{args.model}: {index}/{len(rows)}; {elapsed:.3f}s/frame',flush=True)
        assert unchanged() and sha(provenance['checkpoint'])==provenance['checkpoint_sha256']
        status.update(state='completed',seconds=round(time.perf_counter()-started,3),
                      frozen_state_unchanged=True,checkpoint_unchanged=True)
        dump(status_path,status)
    except BaseException as exc:
        status.update(state='failed',error=repr(exc),seconds=round(time.perf_counter()-started,3))
        dump(status_path,status)
        raise


if __name__=='__main__':
    main()
