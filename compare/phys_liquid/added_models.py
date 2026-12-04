"""Native PSCU / PU-DT / PU-GAT adapters; one model per worker process.

Only dataset locations, explicit resource/budget overrides, and checkpointing
are adapted. Model/loss implementations are imported from the supplied trees.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'compare'), str(HERE)]
from retrain_adapters import NativeAdapter
from sample_train_val import require

def xavier_init(module):
    # Same initializer as PU-DT/main.py and PU-GAT/upsampling/train.py.
    name = module.__class__.__name__
    if 'Conv' in name or 'Linear' in name:
        torch.nn.init.xavier_normal_(module.weight)
    elif 'BatchNorm' in name:
        torch.nn.init.constant_(module.weight, 1)
        torch.nn.init.constant_(module.bias, 0)


class AddedAdapter(NativeAdapter):
    def __init__(self, config):
        self.config, self.kind = config, config['model']
        self.project = ROOT / 'n_compare' / f'{self.kind}-main'
        sys.path.insert(0, str(self.project))
        if self.kind == 'PU-GAT':
            sys.path.insert(1, str(self.project / 'upsampling'))
            # Reuse an existing squared Chamfer wrapper for validation only.
            sys.path.append(str(ROOT / 'n_compare/PSCU-main'))
        sys.argv = [sys.argv[0]]  # PU-DT parses CLI during import.
        self.warmup_steps = 0
        self.notes = []
        self.discriminator = self.optimizer_d = None
        self.schedulers = []
        if self.kind == 'PSCU':
            from config import cfg
            from models.model import Upsample_Net
            from utils.loss_utils import get_loss, chamfer_dist
            from utils.schedular import GradualWarmupScheduler
            from utils.data_loaders import Pu1kDataLoader, DatasetSubset
            self.native_args = dict(lr=cfg.TRAIN.LEARNING_RATE, betas=list(cfg.TRAIN.BETAS),
                weight_decay=cfg.TRAIN.WEIGHT_DECAY, warmup_steps=cfg.TRAIN.WARMUP_STEPS,
                lr_decay_step=cfg.TRAIN.LR_DECAY_STEP, gamma=cfg.TRAIN.GAMMA,
                native_batch_size=cfg.TRAIN.BATCH_SIZE, pretrained_loaded=False)
            self.net = Upsample_Net(dim_feat=512).cuda()
            self.loss_fn, self.distances = get_loss, chamfer_dist
            self.optimizer = torch.optim.Adam(filter(lambda p:p.requires_grad, self.net.parameters()),
                lr=cfg.TRAIN.LEARNING_RATE, betas=cfg.TRAIN.BETAS, weight_decay=cfg.TRAIN.WEIGHT_DECAY)
            after = torch.optim.lr_scheduler.StepLR(self.optimizer, cfg.TRAIN.LR_DECAY_STEP, gamma=cfg.TRAIN.GAMMA)
            self.scheduler = GradualWarmupScheduler(self.optimizer, multiplier=1,
                total_epoch=cfg.TRAIN.WARMUP_STEPS, after_scheduler=after)
            self.schedulers = [self.scheduler]
            loader = Pu1kDataLoader(cfg)
            self.train_transform = loader._get_transforms(cfg, DatasetSubset.TRAIN)
            self.val_transform = loader._get_transforms(cfg, DatasetSubset.VAL)
            self.notes += ['Native warmup: first optimizer step uses lr=0; batch steps <=200 and each epoch end advance scheduler.',
                           'Original cfg.CONST.WEIGHTS is an inference path; fluid training starts from scratch.']
        elif self.kind == 'PU-DT':
            from common.configs import args
            from network.model import Model
            from common.loss import Loss
            from common.helper import adjust_gamma, adjust_learning_rate
            from common.data_loader import PUGAN_Dataset
            args.extraction, args.up_module = 'dual', 'ps'
            args.batch_size = config['batch_size']
            self.native_args = vars(args).copy()
            self.net = Model(args).cuda()
            self.optimizer = torch.optim.Adam(filter(lambda p:p.requires_grad, self.net.parameters()),
                lr=args.base_lr, betas=(args.beta1, args.beta2))
            self.net.apply(xavier_init)
            self.args, self.loss_fn = args, Loss()
            self.distances = self.loss_fn.chamLoss
            self.adjust_gamma, self.adjust_lr = adjust_gamma, adjust_learning_rate
            self.native_dataset = PUGAN_Dataset.__new__(PUGAN_Dataset)
            vars(self.native_dataset).update(data_npoint=1024, npoint=256, augment=args.augment,
                jitter_sigma=args.jitter_sigma, jitter_max=args.jitter_max)
            self.notes += ['Supplied CLI omits extraction and defaults to unsupported shuffle; explicit dual/ps selects the supplied implemented network.',
                           'Native PUGAN_Dataset resamples 256 nonuniform input points from each normalized 1024-point GT patch.']
        else:
            from upsampling.networks import Generator, Discriminator
            from upsampling.loss.loss import Loss
            from upsampling.option.train_option import get_train_options
            from data.data_loader import PUNAN_Dataset
            params = get_train_options()
            params.update(use_gan=config['gat_use_gan'], batch_size=config['batch_size'])
            self.native_args = params
            self.net = Generator(params).cuda()
            self.net.apply(xavier_init)
            self.discriminator = Discriminator(params, in_channels=3).cuda()
            self.discriminator.apply(xavier_init)
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=params['lr_G'], betas=(.9,.999))
            self.optimizer_d = torch.optim.Adam(self.discriminator.parameters(), lr=params['lr_D'], betas=(.9,.999))
            # Preserve the supplied script: BOTH schedulers target D; G stays at lr_G.
            self.schedulers = [torch.optim.lr_scheduler.MultiStepLR(self.optimizer_d, [50,80], gamma=.2)
                               for _ in range(2)]
            self.loss_fn = Loss()
            # Common validation uses the same squared Chamfer operator as other models.
            from Chamfer3D.dist_chamfer_3D import chamfer_3DDist
            self.distances = chamfer_3DDist()
            self.native_dataset = PUNAN_Dataset.__new__(PUNAN_Dataset)
            vars(self.native_dataset).update(isTrain=True, use_norm=True)
            self.notes += ['GAN enabled follows the supplied README command; --gat-no-gan selects the script default.',
                           'Preserved native quirks: both schedulers target D at epoch start; real D step accumulates fake gradients; KNN regularizers retain native no_grad behavior.',
                           'Native uniform-loss code passes transposed XYZ to FPS; retained for source parity, not claimed to be a corrected implementation.']
        self.net.train()
        self.health = dict(updates=0, zero_gradient_streak=0)
        self.optimizer.register_step_pre_hook(self._before_step)
        self.optimizer.register_step_post_hook(self._after_step)

    def train_item(self, points, gt):
        if self.kind == 'PSCU':
            data = self.train_transform(dict(partial_cloud=points.copy(), gtcloud=gt.copy()))
            return dict(input=data['partial_cloud'], gt=data['gtcloud'], radius=torch.tensor(1.))
        # Reuse __getitem__ directly, with one lazily read patch instead of a full H5 in RAM.
        center = gt.mean(axis=0, keepdims=True)
        radius = np.linalg.norm(gt-center, axis=1).max()
        require(np.isfinite(radius) and radius > 0, 'Degenerate GT patch')
        target = ((gt-center)/radius).copy()
        sparse = target.copy() if self.kind == 'PU-DT' else ((points-center)/radius).copy()
        native = self.native_dataset
        native.input, native.gt, native.radius = sparse[None], target[None], np.ones(1)
        x, y, r = native[0]
        return dict(input=torch.as_tensor(x, dtype=torch.float32).reshape(-1,3),
                    gt=torch.as_tensor(y, dtype=torch.float32).reshape(-1,3),
                    radius=torch.as_tensor(r, dtype=torch.float32).reshape(()))

    def epoch_start(self, epoch):
        if self.kind == 'PU-DT':
            self.adjust_lr(self.args, epoch-1, self.optimizer)
        elif self.kind == 'PU-GAT':
            for scheduler in self.schedulers:
                scheduler.step()

    def train_batch(self, batch, step, epoch):
        self.net.train()
        points, gt = batch['input'].cuda().contiguous(), batch['gt'].cuda().contiguous()
        self.optimizer.zero_grad(set_to_none=True)
        used_lr = self.optimizer.param_groups[0]['lr']
        if self.kind == 'PSCU':
            output = self.net(points)
            loss, parts, _ = self.loss_fn(output, points, gt, sqrt=False)
            metrics = {name:float(value.detach()) for name,value in zip(('cd_coarse','cd1','cd2','latent'),parts)}
        elif self.kind == 'PU-DT':
            coarse, refined = self.net(points.transpose(1,2).contiguous())
            coarse, refined = coarse.transpose(1,2).contiguous(), refined.transpose(1,2).contiguous()
            radius = batch['radius'].cuda()
            fidelity = self.loss_fn.get_emd_loss if self.args.use_emd else self.loss_fn.get_cd_loss
            sparse_loss = self.args.fidelity_w*fidelity(coarse, gt, radius)
            refine_loss = self.args.fidelity_w*fidelity(refined, gt, radius)
            gamma = self.adjust_gamma(self.args.fidelity_feq, epoch-1)
            l2 = self.loss_fn.get_l2_regular_loss(self.net, self.args.regular_w) if self.args.use_l2 else 0
            loss = sparse_loss + gamma*refine_loss + l2
            # Default native flags are false; reject unsupported overrides rather than drop losses.
            require(not (self.args.use_hd or self.args.use_repulse or self.args.use_uniform), 'Unexpected native loss flags')
            metrics = dict(gamma=gamma, sparse_loss=float(sparse_loss.detach()), refine_loss=float(refine_loss.detach()))
        else:
            p = self.native_args
            self.discriminator.train()
            self.optimizer_d.zero_grad(set_to_none=True)
            output = self.net(points.transpose(1,2).contiguous())
            predicted = output.transpose(1,2).contiguous()
            repulsion = self.loss_fn.get_repulsion_loss(predicted)
            uniform = self.loss_fn.get_uniform_loss(predicted)
            emd = self.loss_fn.get_emd_loss(predicted, gt)
            loss = p['emd_w']*emd + p['repulsion_w']*repulsion
            metrics = dict(emd=float(emd.detach()), repulsion=float(repulsion.detach()), uniform=float(uniform.detach()))
            if p['use_gan']:
                fake = self.loss_fn.get_discriminator_loss_single(self.discriminator(output.detach()), label=False)
                require(torch.isfinite(fake).item(), 'Nonfinite fake D loss')
                fake.backward()
                self.optimizer_d.step()
                real = self.loss_fn.get_discriminator_loss_single(self.discriminator(gt.transpose(1,2).contiguous()), label=True)
                require(torch.isfinite(real).item(), 'Nonfinite real D loss')
                real.backward()
                self.optimizer_d.step()
                gan = self.loss_fn.get_generator_loss(self.discriminator(output))
                loss = loss + p['uniform_w']*uniform + p['gan_w']*gan
                metrics.update(d_loss=float((fake+real).detach()), gan_loss=float(gan.detach()))
        require(torch.isfinite(loss).item(), 'Nonfinite native training loss')
        loss.backward()
        self.optimizer.step()
        if self.kind == 'PSCU' and self.warmup_steps <= self.native_args['warmup_steps']:
            self.scheduler.step()
            self.warmup_steps += 1
        metrics.update(total_loss=float(loss.detach()), lr=used_lr, **self.health)
        return metrics

    def epoch_end(self):
        if self.kind == 'PSCU':
            self.scheduler.step()

    def predict(self, points):
        points = points.cuda().contiguous()
        output = self.net(points if self.kind == 'PSCU' else points.transpose(1,2).contiguous())
        return output[2] if self.kind == 'PSCU' else (output[1] if self.kind == 'PU-DT' else output).transpose(1,2).contiguous()

    def extra_state(self):
        schedulers = []
        for scheduler in self.schedulers:
            state = scheduler.state_dict().copy()
            after = state.pop('after_scheduler', None)
            schedulers.append(dict(state=state, after=after.state_dict() if after is not None else None))
        return dict(schedulers=schedulers, warmup_steps=self.warmup_steps,
            discriminator=self.discriminator.state_dict() if self.discriminator is not None else None,
            optimizer_d=self.optimizer_d.state_dict() if self.optimizer_d is not None else None)

    def load_extra_state(self, saved):
        require(len(saved['schedulers']) == len(self.schedulers), 'Scheduler count changed')
        for scheduler, data in zip(self.schedulers, saved['schedulers']):
            scheduler.load_state_dict(data['state'])
            if data['after'] is not None:
                scheduler.after_scheduler.load_state_dict(data['after'])
        self.warmup_steps = saved['warmup_steps']
        if self.discriminator is not None:
            self.discriminator.load_state_dict(saved['discriminator'], strict=True)
            self.optimizer_d.load_state_dict(saved['optimizer_d'])


class AddedDataset:
    def __init__(self, adapter, split, data, limit=None):
        self.adapter, self.split, self.data, self.file = adapter, split, data, None
        self.rows = data['frames'][:limit] if adapter.kind == 'PSCU' and limit else data['frames']
        self.count = min(limit, len(self.rows)) if adapter.kind == 'PSCU' and limit else len(self.rows)
        if adapter.kind != 'PSCU':
            self.count = min(limit, data['patch_count']) if limit else data['patch_count']
        self.info = dict(frames=self.rows)

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        if self.adapter.kind == 'PSCU':
            row = self.rows[index]
            with np.load(Path(self.data['root'])/row['bundle_path'], allow_pickle=False) as bundle:
                points, gt = bundle['input'], bundle['gt']
                require(points.shape == (2048,3) and gt.shape == (8192,3)
                    and np.array_equal(points, gt[bundle['input_indices']]), 'Invalid frame Input/GT')
            frame = index
        else:
            import h5py
            if self.file is None:
                self.file = h5py.File(self.data['path'], 'r')
            points, gt = self.file['poisson_256'][index], self.file['poisson_1024'][index]
            frame = index//self.data['patches_per_frame']
        require(np.isfinite(points).all() and np.isfinite(gt).all(), 'Nonfinite input/GT')
        if self.split == 'train':
            result = self.adapter.train_item(points, gt)
        else:
            # Fixed validation data; normalize by Input, matching earlier baselines.
            if self.adapter.kind == 'PSCU':
                transformed = self.adapter.val_transform(dict(partial_cloud=points, gtcloud=gt))
                points, gt = transformed['partial_cloud'], transformed['gtcloud']
            else:
                center = points.mean(0, keepdims=True)
                radius = np.linalg.norm(points-center, axis=1).max()
                require(np.isfinite(radius) and radius > 0, 'Degenerate validation Input')
                points, gt = (points-center)/radius, (gt-center)/radius
            result = dict(input=torch.as_tensor(points,dtype=torch.float32), gt=torch.as_tensor(gt,dtype=torch.float32))
        result['frame_index'] = frame
        return result

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None
