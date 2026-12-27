import os
import sys
import numpy as np
import pymeshlab
import point_cloud_utils as pcu
from multiprocessing import Pool

num_sample_list = [64, 448]  # 512 - 64

base_path = '' # your scaled data path
save_path = '' # your data path


cat_list = os.listdir(base_path)  # ['03001627']

path_list = []
save_path_list = []

for cat in cat_list[:13]:
    mesh_list = os.listdir(os.path.join(base_path, cat))
    for mesh_name in mesh_list:
        path_list.append(os.path.join(base_path, cat, mesh_name))
        save_path_list.append(os.path.join(save_path, cat, mesh_name))


class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout


idx_list = list(range(len(path_list)))


def multiprocess(func):
    p = Pool(12)
    p.map(func, idx_list)
    p.close()
    p.join()


def pds(idx):
    if 1:

        ms_set = pymeshlab.MeshSet()
        ms_set.load_new_mesh(os.path.join(os.path.join(path_list[idx], 'scaled_model.off')))

        ii = 0
        ms_set.generate_sampling_poisson_disk(samplenum=int(num_sample_list[ii] / (1 - 0.006)), exactnumflag=True)
        pc = np.array(ms_set.current_mesh().vertex_matrix())
        # _, n = pcu.estimate_point_cloud_normals_knn(pc, 20)

        if pc.shape[0] < num_sample_list[ii]:
            add_num = num_sample_list[ii] - pc.shape[0]
            add_index = np.random.permutation(pc.shape[0])[:add_num]
            add_points = pc[add_index, :]
            # add_normals = n[add_index, :]
            pc = np.concatenate((pc, add_points), axis=0)
            # n = np.concatenate((n, add_normals), axis=0)
        if pc.shape[0] > num_sample_list[ii]:
            index = np.random.permutation(pc.shape[0])[:num_sample_list[ii]]
            pc = pc[index, :]
            # n = n[index, :]

        ii = 1
        d_ms_set = pymeshlab.MeshSet()
        d_ms_set.load_new_mesh(os.path.join(os.path.join(path_list[idx], 'scaled_model.off')))
        d_ms_set.generate_sampling_poisson_disk(samplenum=int(num_sample_list[ii] / (1 - 0.006)), exactnumflag=True)
        d_pc = np.array(d_ms_set.current_mesh().vertex_matrix())
        # _, d_n = pcu.estimate_point_cloud_normals_knn(pc, 20)

        if d_pc.shape[0] < num_sample_list[ii]:
            d_add_num = num_sample_list[ii] - d_pc.shape[0]
            d_add_index = np.random.permutation(d_pc.shape[0])[:d_add_num]
            d_add_points = d_pc[d_add_index, :]
            # d_add_normals = d_n[d_add_index, :]
            d_pc = np.concatenate((d_pc, d_add_points), axis=0)
            # d_n = np.concatenate((d_n, d_add_normals), axis=0)
        if d_pc.shape[0] > num_sample_list[ii]:
            d_index = np.random.permutation(d_pc.shape[0])[:num_sample_list[ii]]
            d_pc = d_pc[d_index, :]
            # d_n = d_n[d_index, :]

        total_pc = np.append(pc, d_pc, axis=0)
        _, total_n = pcu.estimate_point_cloud_normals_knn(total_pc, 20)

        if not os.path.exists(save_path_list[idx]):
            os.makedirs(save_path_list[idx])
        if not os.path.exists(save_path_list[idx]):
            os.makedirs(os.path.join(save_path_list[idx]))
        np.savez(os.path.join(save_path_list[idx], 'sample_pu_normal.npz'),
                 sparse_points=pc.astype(np.float32),
                 sparse_normals=total_n[:num_sample_list[0], :].astype(np.float32),
                 dense_points=total_pc.astype(np.float32),
                 dense_normals=total_n.astype(np.float32))
        del pc, ms_set, total_pc, d_pc, d_ms_set, total_n  # ,index


if __name__ == '__main__':
    multiprocess(pds)
