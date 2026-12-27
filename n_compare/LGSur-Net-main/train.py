import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
import torch.nn.functional as F
from dataset.datasets import *
from tqdm import tqdm, trange
import model.PU
import util.lr_sch
import util.loss as loss

def log_string(out_str):
    global LOG_FOUT
    LOG_FOUT.write(out_str)
    LOG_FOUT.flush()


if __name__ == '__main__':

    sparse_num = 64
    dense_num = 1024

    max_epoch = 400
    batch_size = 256

    save_dir = '' # save model path

    global LOG_FOUT
    LOG_FOUT = open(os.path.join(save_dir, 'log.txt'), 'w')

    pu = model.PU.PURBF_normal_10(base_num=4, grid_scale_ratio=0.05)
    pu = pu.cuda()

    data_path_pc = '' # your data path

    dataset = ShapeNetPUNormalDataset(data_path_pc, sparse_num, dense_num, mode='train')
    dataset_test = ShapeNetPUNormalDataset(data_path_pc, sparse_num, dense_num, mode='test')

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4)
    global_step = 0
    learnable_params = filter(lambda p: p.requires_grad, pu.parameters())

    lr = 1e-4
    min_lr = 1e-5
    loss_sum_cd_test_best = 1e10

    optimizer = torch.optim.Adam(learnable_params, lr=lr)
    # scheduler = CosineAnnealingLR(optimizer, max_epoch, eta_min=min_lr)
    pu.train()
    # torch.set_num_threads(10)
    for epoch in range(max_epoch):
        loss_sum_all = []
        loss_sum_dense_cd = []
        loss_sum_dense_normal = []
        loss_sum_sparse_normal = []
        # scheduler.step()
        epoch_step = 0
        pu.train()
        if epoch % 20 == 0:
            torch.save(pu.state_dict(), os.path.join(save_dir, 'pu_%d.t7' % epoch))
        for data in tqdm(dataloader, desc='epoch %d train' % epoch):
            global_step += 1
            epoch_step += 1
            util.lr_sch.adjust_learning_rate(optimizer, (epoch + (1.0 * epoch_step) / (1.0 * len(dataloader))),
                                             30, lr, min_lr, max_epoch)

            optimizer.zero_grad()
            pu.train()

            input_sparse_xyz = data['sparse_pc']
            gt_dense_xyz = data['dense_pc']
            gt_dense_normal = data['dense_n']
            # input_sparse_normal = data['sparse_n']

            input_sparse_xyz = input_sparse_xyz.cuda()
            gt_dense_xyz = gt_dense_xyz.cuda()
            gt_dense_normal = gt_dense_normal.cuda()
            # input_sparse_normal = input_sparse_normal.cuda()
            input_r = 1.0

            out = pu(input_sparse_xyz)
            gen_dense_xyz = out['dense_pc']
            gen_dense_normal = out['dense_n']
            # gen_sparse_normal = out['sparse_n']

            loss_dense_cd, cd_idx1, cd_idx2 = loss.cd_loss(gen_dense_xyz, gt_dense_xyz, input_r)
            loss_dense_normal = loss.abs_dense_normal_loss(gen_dense_normal, gt_dense_normal, cd_idx1, cd_idx2, input_r)
            # loss_sparse_normal = loss.abs_sparse_normal_loss(gen_sparse_normal, input_sparse_normal, input_r)

            loss_all = 100 * loss_dense_cd + loss_dense_normal # + loss_sparse_normal

            loss_all.backward()
            optimizer.step()

            loss_sum_all.append(loss_all.detach().cpu().numpy())
            loss_sum_dense_cd.append(loss_dense_cd.detach().cpu().numpy())
            loss_sum_dense_normal.append(loss_dense_normal.detach().cpu().numpy())
            # loss_sum_sparse_normal.append(loss_sparse_normal.detach().cpu().numpy())

        loss_sum_all = np.asarray(loss_sum_all)
        loss_sum_dense_cd = np.asarray(loss_sum_dense_cd)
        loss_sum_dense_normal = np.asarray(loss_sum_dense_normal)
        # loss_sum_sparse_normal = np.asarray(loss_sum_sparse_normal)
        log_string('epoch: %d total loss: %f, cd: %f, dense normal: %f\n' % (
            epoch, round(loss_sum_all.mean(), 7), round(loss_sum_dense_cd.mean(), 7),
            round(loss_sum_dense_normal.mean(), 7)))

    torch.save(pu.state_dict(), os.path.join(save_dir, 'pu_last.t7'))


    # torch.save(pu.state_dict(), 'result/pu2_test_2024_2_15.pth')