"""Native CUDA/reference checks and synthetic model/loss smoke; never formal training."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNTIME = ROOT/'compare/.physliquid-runtime/added_networks'

def interpolation_checks(torch, ops):
    """Check gather/scatter adjoints with unequal sizes and repeated indices."""
    for source_count, target_count in ((64,17), (17,64), (17,17)):
        print(f'Checking three_interpolate forward/backward: {source_count} -> {target_count}', flush=True)
        features = torch.rand(2, 4, source_count, device='cuda', requires_grad=True)
        first = torch.arange(target_count, device='cuda') % source_count
        # Repeated indices must accumulate; include the last source index to
        # expose wrong strides when the source and target sizes differ.
        indices = torch.stack((first, first, torch.full_like(first, source_count-1)), -1)
        indices = indices.to(torch.int32)[None].repeat(2,1,1).contiguous()
        weights = torch.rand(2, target_count, 3, device='cuda')
        weights = (weights/weights.sum(-1, keepdim=True)).contiguous()
        actual = ops.three_interpolate(features, indices, weights)
        torch.cuda.synchronize()  # Attribute asynchronous faults to this operator.
        reference = torch.gather(features[:, :, None].expand(-1,-1,target_count,-1), 3,
            indices.long()[:,None].expand(-1,4,-1,-1))
        reference = (reference*weights[:,None]).sum(-1)
        torch.testing.assert_close(actual, reference)
        upstream = torch.randn_like(actual)
        gradient, = torch.autograd.grad((actual*upstream).sum(), features)
        torch.cuda.synchronize()
        expected, = torch.autograd.grad((reference*upstream).sum(), features)
        torch.testing.assert_close(gradient, expected)
    return True

def operator_checks(torch, model=None):
    torch.manual_seed(123)
    if model != 'PSCU':
        from knn_cuda import KNN
        for dimension in (3, 16):
            ref = torch.rand(2, 64, dimension, device='cuda', requires_grad=True)
            query = torch.rand(2, 17, dimension, device='cuda', requires_grad=True)
            actual, indices = KNN(k=4, transpose_mode=True)(ref, query)
            expected, ids = torch.cdist(query, ref, compute_mode='donot_use_mm_for_euclid_dist').topk(4, largest=False)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            torch.testing.assert_close(indices.long(), ids)
            assert not actual.requires_grad, 'Native KNN distances must keep their original no_grad behavior'
    names = (['pointnet2_ops.pointnet2_utils'] if model in ('PSCU', 'PU-DT') else
             ['pointnet2.pointnet2_utils'] if model == 'PU-GAT' else
             ['pointnet2_ops.pointnet2_utils', 'pointnet2.pointnet2_utils'])
    for name in names:
        ops = importlib.import_module(name)
        xyz = torch.rand(2, 64, 3, device='cuda').contiguous()
        features = torch.rand(2, 8, 64, device='cuda', requires_grad=True)
        idx = ops.furthest_point_sample(xyz, 16)
        expected = []
        for cloud in xyz:
            distances = torch.full((64,), 1e10, device='cuda')
            selected, chosen = [], 0
            for _ in range(16):
                selected.append(chosen)
                distances = torch.minimum(distances, (cloud-cloud[chosen]).square().sum(-1))
                chosen = int(distances.argmax())
            expected.append(selected)
        torch.testing.assert_close(idx.long(), torch.tensor(expected, device='cuda'))
        gathered = ops.gather_operation(features, idx)
        torch.testing.assert_close(gathered, torch.gather(features, 2, idx.long()[:, None].expand(-1, 8, -1)))
        gathered.sum().backward()
        assert features.grad is not None and torch.isfinite(features.grad).all()
        neighbors = torch.arange(24, device='cuda', dtype=torch.int32).reshape(1, 6, 4).repeat(2, 1, 1)
        grouped_features = features.detach().clone().requires_grad_(True)
        grouped = ops.grouping_operation(grouped_features, neighbors)
        reference = torch.gather(grouped_features[:, :, None].expand(-1, -1, 6, -1), 3,
                                 neighbors.long()[:, None].expand(-1, 8, -1, -1))
        torch.testing.assert_close(grouped, reference)
        a, = torch.autograd.grad(grouped.square().sum(), grouped_features, retain_graph=True)
        b, = torch.autograd.grad(reference.square().sum(), grouped_features)
        torch.testing.assert_close(a, b)
        query = torch.rand(2, 17, 3, device='cuda').contiguous()
        distances, nearest = ops.three_nn(query, xyz)
        expected, ids = torch.cdist(query, xyz, compute_mode='donot_use_mm_for_euclid_dist').topk(3, largest=False)
        torch.testing.assert_close(distances, expected, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(nearest.long(), ids)
        interpolation_checks(torch, ops)
        centers = xyz[:, :10].contiguous()
        ball = ops.ball_query(.5, 8, xyz, centers)
        assert ball.shape == (2, 10, 8)
        selected = torch.gather(xyz[:, None].expand(-1, 10, -1, -1), 2,
                                ball.long()[..., None].expand(-1, -1, -1, 3))
        assert ((selected-centers[:, :, None]).square().sum(-1) <= .25+1e-6).all()
    return dict(knn_distances_indices_and_no_grad=model != 'PSCU',
        pointnet2_fps_gather_group_interpolate_ballquery_and_gradients=True)

def model_smoke(torch, model):
    project = ROOT/'n_compare'/f'{model}-main'
    sys.path.insert(0, str(project))
    sys.argv = [sys.argv[0]]
    torch.manual_seed(21)
    configuration_notes = []
    if model == 'PSCU':
        from models.model import Upsample_Net
        from utils.loss_utils import get_loss
        net = Upsample_Net(dim_feat=512).cuda().train()
        # Native feature extraction requests 512 points; do not force this model
        # into the 256-point training setting used by the previous baselines.
        points = torch.rand(2, 512, 3, device='cuda')
        target = torch.rand(2, 2048, 3, device='cuda')
        output = net(points)
        loss = get_loss(output, points, target, sqrt=False)[0]
        shapes = [list(value.shape) for value in output]
    elif model == 'PU-DT':
        from common.configs import args
        from network.model import Model
        from common.loss import Loss
        # Supplied configs.py omits extraction and defaults to "shuffle", but
        # the supplied Model implements only dual extraction plus ps expansion.
        # This is an explicit synthetic-test preset, not a silent training edit.
        args.extraction = 'dual'
        args.up_module = 'ps'
        configuration_notes.append('Synthetic preset: extraction=dual, up_module=ps; supplied CLI defaults do not instantiate the supplied Model.')
        net = Model(args).cuda().train()
        points = torch.rand(2, 3, 256, device='cuda')
        target = torch.rand(2, 1024, 3, device='cuda')
        output = net(points)
        # Native Model returns coarse and refined predictions; both use the
        # original auction-based EMD objective when use_emd=True (the default).
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            raise RuntimeError(f'Unexpected PU-DT output structure: {type(output)}')
        predictions = [value.transpose(1, 2).contiguous() if value.shape[1] == 3 else value.contiguous() for value in output]
        criterion = Loss()
        loss = sum(args.fidelity_w*criterion.get_emd_loss(value, target) for value in predictions)
        if args.use_l2:
            loss = loss+criterion.get_l2_regular_loss(net, args.regular_w)
        shapes = [list(value.shape) for value in predictions]
    else:
        from upsampling.networks import Generator, Discriminator
        from upsampling.loss.loss import Loss
        # This native Python source must also survive the Git upload. Import it
        # during setup, before the real-data training queue starts.
        from data.data_loader import PUNAN_Dataset
        configuration_notes.append('Native PUNAN_Dataset module import verified.')
        net = Generator().cuda().train()
        discriminator = Discriminator({}, in_channels=3).cuda().train()
        points = torch.rand(2, 3, 256, device='cuda')
        target = torch.rand(2, 1024, 3, device='cuda')
        output = net(points)
        predicted = output.transpose(1, 2).contiguous()
        criterion = Loss()
        loss = (100*criterion.get_emd_loss(predicted, target)
                +10*criterion.get_repulsion_loss(predicted)
                +10*criterion.get_uniform_loss(predicted)
                +.5*criterion.get_generator_loss(discriminator(output)))
        shapes = [list(output.shape)]
    assert torch.isfinite(loss), 'Nonfinite native loss'
    optimizer = torch.optim.Adam(net.parameters(), lr=.001)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradients = [parameter for parameter in net.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(parameter.grad).all() for parameter in gradients)
    parameter = max(gradients, key=lambda value:float(value.grad.norm()))
    before = parameter.detach().clone()
    optimizer.step()
    delta = float((parameter.detach()-before).abs().max())
    assert delta > 0, 'No effective parameter update'
    return dict(loss=float(loss.detach()), output_shapes=shapes, gradient_tensors=len(gradients),
                parameter_step_max=delta, input_points=int(points.shape[1] if model == 'PSCU' else points.shape[2]),
                configuration_notes=configuration_notes, native_training_protocol_validated=False,
                loss_scope='Native loss components on random synthetic data; no formal epoch/LR/GAN schedule',
                synthetic_only=True, formal_training=False)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['operators', 'PSCU', 'PU-DT', 'PU-GAT'], required=True)
    parser.add_argument('--for-model', choices=['PSCU', 'PU-DT', 'PU-GAT'])
    args = parser.parse_args()
    for path in reversed([RUNTIME/'python', ROOT/'compare/.pugaussian-runtime/python', ROOT/'compare/.physliquid-runtime/python']):
        if path.is_dir():
            sys.path.insert(0, str(path))
    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    result = operator_checks(torch, args.for_model) if args.model == 'operators' else model_smoke(torch, args.model)
    torch.cuda.synchronize()
    result.update(model=args.model, passed=True, torch=str(torch.__version__), cuda=torch.version.cuda)
    native = ['pointnet2_ops._ext', 'pointnet2._ext', 'knn', 'emd', 'emd_cuda', 'chamfer_3D']
    result['native_binary_sha256'] = {name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
        for name in native if name in sys.modules}
    project = ROOT/'n_compare'/f'{args.model}-main'
    source_files = {Path(__file__).resolve()}
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if name:
            path = Path(name).resolve()
            if (project in path.parents or RUNTIME in path.parents) and path.suffix == '.py':
                source_files.add(path)
    result['source_sha256'] = {path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in sorted(source_files)}
    RUNTIME.mkdir(parents=True, exist_ok=True)
    name = f'operators-{args.for_model}' if args.model == 'operators' and args.for_model else args.model
    (RUNTIME/f'smoke-{name}.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)

if __name__ == '__main__':
    main()
