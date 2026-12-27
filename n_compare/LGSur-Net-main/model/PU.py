from functools import wraps
import numpy as np
import torch
from torch import nn, einsum
import torch.nn.functional as F
import pointnet2_ops.pointnet2_utils as utils
from einops import rearrange, repeat
from timm.models.layers import DropPath


def exists(val):
    return val is not None


def default(val, d):
    return val if exists(val) else d


def cache_fn(f):
    cache = None

    @wraps(f)
    def cached_fn(*args, _cache=True, **kwargs):
        if not _cache:
            return f(*args, **kwargs)
        nonlocal cache
        if cache is not None:
            return cache
        cache = f(*args, **kwargs)
        return cache

    return cached_fn


class PreNorm(nn.Module):
    def __init__(self, dim, fn, context_dim=None):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if exists(context_dim) else None

    def forward(self, x, **kwargs):
        x = self.norm(x)

        if exists(self.norm_context):
            context = kwargs['context']
            normed_context = self.norm_context(context)
            kwargs.update(context=normed_context)

        return self.fn(x, **kwargs)


class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, drop_path_rate=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),
            nn.Linear(dim * mult, dim)
        )

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x):
        return self.drop_path(self.net(x))


class PointEmbed_3x(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
        super().__init__()

        assert hidden_dim % 6 == 0

        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6), e,
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6), e]),
        ])
        self.register_buffer('basis', e)  # 3 x 16

        self.mlp = nn.Linear(self.embedding_dim + 3, dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        return embeddings

    def forward(self, input):
        # input: B x N x 3
        embed = self.mlp(torch.cat([self.embed(input, self.basis), input], dim=2))  # B x N x C
        return embed


class PointEmbed_6x(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
        super().__init__()

        assert hidden_dim % 6 == 0

        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 6)).float() * np.pi
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6), e,
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6), e,
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6), e,
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6), e,
                       torch.zeros(self.embedding_dim // 6)]),
            torch.cat([torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6),
                       torch.zeros(self.embedding_dim // 6), e]),
        ])
        self.register_buffer('basis', e)  # 6 x 48

        self.mlp = nn.Linear(96 + 6, dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        return embeddings

    def forward(self, input):
        # input: B x N x 6
        embed = self.mlp(torch.cat([self.embed(input, self.basis), input], dim=2))  # B x N x C
        return embed



class Attention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, drop_path_rate=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)
        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim)

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x, context=None, mask=None):
        h = self.heads

        q = self.to_q(x)
        context = default(context, x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))

        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        if exists(mask):
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h=h)
            sim.masked_fill_(~mask, max_neg_value)

        # attention, what we cannot get enough of
        attn = sim.softmax(dim=-1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h=h)
        return self.drop_path(self.to_out(out))



def knn(x, k):
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)

    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # (batch_size, num_points, k)
    return idx


def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)  # (batch_size, num_points, k)
    device = x.device

    idx_base = torch.arange(
        0, batch_size, device=device).view(-1, 1, 1) * num_points

    idx = idx + idx_base

    idx = idx.view(-1)

    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()
    # (batch_size, num_points, num_dims)  -> (batch_size*num_points, num_dims)
    # batch_size * num_points * k + range(0, batch_size*num_points)
    feature = x.view(batch_size * num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims)
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)

    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()  # (B, C, N, K)

    return feature


def supp_phi(u0, v0, uu, vv, radial=0.2):
    r = (((uu - u0) ** 2 + (vv - v0) ** 2) ** 0.5) / radial
    r = torch.where(r < 1, r, torch.ones_like(r))
    ans = (1 - r) ** 4 * (4 * r + 1)
    return ans


def nabla_phi_du(u0, v0, uu, vv, u, radial=0.2):
    r = (((uu - u0) ** 2 + (vv - v0) ** 2) ** 0.5) / radial
    r = torch.where(r < 1, r, torch.ones_like(r))
    ans = 20. * ((r - 1) ** 3) * (u - u0) / (radial ** 2)
    # ans = torch.where(torch.isnan(ans), torch.zeros_like(ans), ans)
    # φ' * (u-u0) / ((u-u0)^2+(v-v0)^2) / 0.2
    # = 20r(r-1)^3 * (u-u0) / (0.2r) / 0.2
    # 20(r-1)^3 / 0.2^2
    return ans

def gauss_phi(u0, v0, u, v, Sigma):
    # Sigma  (B, N, U, 2, 2)
    # u, v  (B, N, U, 1)
    uv_vec = torch.cat((u - u0, v - v0), dim=-1)  # (B, N, U, 2)
    uv_vec = uv_vec.unsqueeze(dim=-1)  # (B, N, U, 2, 1)
    ans = torch.einsum('bnuij,bnujk->bnuik', Sigma, uv_vec)
    ans = torch.einsum('bnuij,bnujk->bnuik', uv_vec.transpose(-1, -2), ans)
    ans = -0.5 * ans.squeeze(dim=-1)
    return ans.exp() - 1  # (B, N, U, basis, 1)
'''
G(x) = ωi * e^(-0.5 * u' Σ^-1 u) = ωi * e^(-0.5 * Σ(u, v))
Σ^-1 = 
[a1, a2]   [cosa, -sina] [1/σ1,  0  ] [ cosa, sina]
[a3, a4] = [sina,  cosa] [ 0,   1/σ2] [-sina, cosa]
           [   m   , √1-m^2] [1/σ1,  0  ] [-√1-m^2,   m   ]
         = [-√1-m^2,   m   ] [ 0,   1/σ2] [   m   , √1-m^2], m ∈ [0, 1]
         
learning: a, 1/σ1, 1/σ2 as a, sg1, sg2

                  [a1, a2] [u,]  
Σ(u, v) =  [u, v] [a3, a4] [v ] 
                  [sg1 cos^2a + sg2 sin^2a,    (sg1-sg2) cosa sina  ] [u,]
        =  [u, v] [  (sg1-sg2) cosa sina  ,  sg2 cos^2a + sg1 sin^2a] [v ]

dΣ(u, v)/du = a1 * u + (a2 + a3) * v



'''
def nabla_sigma_du(u0, v0, u, v, a, b):
    # in -0.5 * d Σ(u, v)/du, a = a1, b = (a2 + a3)
    # i.e. -0.5 * (2 * a1 * u + (a2 + a3) * v)
    # in -0.5 * d Σ(u, v)/dv, a = a4, b = (a2 + a3)
    # i.e. -0.5 * ((a2 + a3) * u + 2 * a4 * v)
    return - a * (u - u0) - 0.5 * b * (v - v0)


class PURBF_normal_10(nn.Module):
    def __init__(self, knn=10, fd=128, grid_scale_ratio=0.1,
                 train_up_ratio=16, base_num=6):
        super(PURBF_normal_10, self).__init__()
        self.knn = knn
        self.base_num = base_num
        self.up_ratio = train_up_ratio
        self.dgcnn_conv1 = nn.Sequential(nn.Conv2d(6, fd, kernel_size=1),
                                         nn.BatchNorm2d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))
        self.dgcnn_conv2 = nn.Sequential(nn.Conv2d(fd, fd, kernel_size=1),
                                         nn.BatchNorm2d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))
        self.dgcnn_conv3 = nn.Sequential(nn.Conv1d(fd + fd, fd, kernel_size=1),
                                         nn.BatchNorm1d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))
        self.dgcnn_conv4 = nn.Sequential(nn.Conv2d(fd + fd, fd, kernel_size=1),
                                         nn.BatchNorm2d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))
        self.dgcnn_conv5 = nn.Sequential(nn.Conv1d(fd + fd, fd, kernel_size=1),
                                         nn.BatchNorm1d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))
        self.dgcnn_conv6 = nn.Sequential(nn.Conv2d(fd + fd, fd, kernel_size=1),
                                         nn.BatchNorm2d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))
        self.dgcnn_conv7 = nn.Sequential(nn.Conv1d(fd + fd, fd, kernel_size=1),
                                         nn.BatchNorm1d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))

        self.uv_2order_coefficient_conv = nn.Sequential(
            nn.Conv1d(fd * 9, 256, kernel_size=1), nn.BatchNorm1d(256), nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(256, 128, kernel_size=1), nn.BatchNorm1d(128), nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(128, 64, kernel_size=1), nn.BatchNorm1d(64), nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, (base_num * base_num + 2) * 3, kernel_size=1))

        for m in self.uv_2order_coefficient_conv.modules():
            if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear)):
                # torch.nn.init.xavier_uniform_(m.weight)
                m.weight.data = m.weight.data * 1e-5
                # print(m.weight.data)

        self.w_dgcnn_conv2 = nn.Sequential(nn.Conv2d(fd + fd, fd, kernel_size=1),
                                         nn.BatchNorm2d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))
        self.w_dgcnn_conv3 = nn.Sequential(nn.Conv1d(fd + fd, fd, kernel_size=1),
                                         nn.BatchNorm1d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))
        self.w_dgcnn_conv4 = nn.Sequential(nn.Conv2d(fd + fd, fd, kernel_size=1),
                                         nn.BatchNorm2d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))
        self.w_dgcnn_conv5 = nn.Sequential(nn.Conv1d(fd + fd, fd, kernel_size=1),
                                         nn.BatchNorm1d(fd),
                                         nn.LeakyReLU(negative_slope=0.2))

        self.uv_radial_coefficient_conv = nn.Sequential(
            nn.Conv1d(fd * 9, 256, kernel_size=1), nn.BatchNorm1d(256), nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(256, 128, kernel_size=1), nn.BatchNorm1d(128), nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(128, 64, kernel_size=1), nn.BatchNorm1d(64), nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(64, base_num * base_num * 3, kernel_size=1))

        for m in self.uv_radial_coefficient_conv.modules():
            if isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Linear)):
                # torch.nn.init.xavier_uniform_(m.weight)
                m.weight.data = m.weight.data * 1e-5
                # print(m.weight.data)

        grid_size = train_up_ratio

        u = torch.from_numpy(np.arange(0, grid_size, dtype=float).reshape(grid_size, 1, 1)).repeat(1, grid_size, 1) / (
                grid_size - 1)
        v = torch.from_numpy(np.arange(0, grid_size, dtype=float).reshape(1, grid_size, 1)).repeat(grid_size, 1, 1) / (
                grid_size - 1)
        uv = torch.cat((u, v, torch.zeros_like(u)), dim=2).reshape(-1, 3)  # (grid_size*grid_size,3)

        uv = uv.unsqueeze(0).repeat(grid_size * grid_size, 1,
                                    1)  # (grid_size*grid_size,grid_size*grid_size,3)  ,  regard as (B,N,3)

        first_p_index = torch.arange(0, uv.size(1)).unsqueeze(-1).unsqueeze(-1).repeat(1, 1, 3)

        first_uv = torch.gather(uv, dim=1, index=first_p_index)

        grid = torch.cat((first_uv, uv), dim=1).cuda().float()  # (B,N+1,3)

        index = utils.furthest_point_sample(grid.contiguous(), train_up_ratio)
        uv = utils.gather_operation(grid.transpose(1, 2).contiguous(), index).transpose(1, 2)[:, :, 0:2]
        # (grid_size*grid_size,up_ratio,2)

        self.uv_set = (grid_scale_ratio * (uv * 2 - 1))

        self.base_cen_u, self.base_cen_v = torch.meshgrid(torch.linspace(-grid_scale_ratio, grid_scale_ratio, self.base_num),
                                                torch.linspace(-grid_scale_ratio, grid_scale_ratio, self.base_num), indexing='ij')


    def forward(self, x, up_ratio=16, poisson=True):
        # x:(B, 3, N)

        B = x.size(0)
        N = x.size(2)

        edge_feature = get_graph_feature(x, k=self.knn)  # (B,6,N,20)
        out_1 = self.dgcnn_conv1(edge_feature)  # (B,128,N,20)
        out_2 = self.dgcnn_conv2(out_1)  # (B,128,N,20)
        net_max_1 = out_2.max(dim=-1, keepdim=False)[0]  # (B,128,N)
        net_mean_1 = out_2.mean(dim=-1, keepdim=False)  # (B,128,N)

        out_3 = self.dgcnn_conv3(torch.cat((net_max_1, net_mean_1), 1))  # (B,128,N)

        # ------------------------------------------- wight regression ------------------------------------------- #

        edge_feature = get_graph_feature(out_3, k=self.knn)  # (B,256,N,20)
        out_4 = self.dgcnn_conv4(edge_feature)  # (B,128,N,20)

        net_max_2 = out_4.max(dim=-1, keepdim=False)[0]  # (B,128,N)
        net_mean_2 = out_4.mean(dim=-1, keepdim=False)  # (B,128,N)

        out_5 = self.dgcnn_conv5(torch.cat((net_max_2, net_mean_2), 1))  # (B,128,N)

        edge_feature = get_graph_feature(out_5, k=self.knn)  # (B,256,N,20)
        out_6 = self.dgcnn_conv6(edge_feature)  # (B,128,N,20)

        net_max_3 = out_6.max(dim=-1, keepdim=False)[0]  # (B,128,N)
        net_mean_3 = out_6.mean(dim=-1, keepdim=False)  # (B,128,N)

        out_7 = self.dgcnn_conv7(torch.cat((net_max_3, net_mean_3), dim=1))

        concat = torch.cat((net_max_1,  # 128
                            net_mean_1,  # 128
                            out_3,  # 128
                            net_max_2,  # 128
                            net_mean_2,  # 128
                            out_5,  # 128
                            net_max_3,  # 128
                            net_mean_3,  # 128
                            out_7,  # 128
                            ), dim=1)  # (B,C,N)

        coefficient = self.uv_2order_coefficient_conv(concat).transpose(2, 1).reshape(B, N,
                                                                                      self.base_num * self.base_num + 2,
                                                                                      3)
        # (B,base_num**2 * 3,N)->(B,N, base_num**2 * 3)->(B,N,base_num**2,3)

        # ------------------------------------------- wight regression ------------------------------------------- #
        edge_feature = get_graph_feature(out_3, k=self.knn)  #(B, 2 * fd, N, k)
        w_out_2 = self.w_dgcnn_conv2(edge_feature)  # (B, fd, N, k)
        w_net_max_1 = w_out_2.max(dim=-1, keepdim=False)[0]  # (B, fd, N)
        w_net_mean_1 = w_out_2.mean(dim=-1, keepdim=False)  # (B, fd, N)
        w_out_3 = self.w_dgcnn_conv3(torch.cat((w_net_max_1, w_net_mean_1), 1))  # (B, fd, N)

        edge_feature = get_graph_feature(w_out_3, k=self.knn)  # (B, 2 * fd, N, 20)
        w_out_4 = self.w_dgcnn_conv4(edge_feature)  # (B, fd, N, 20)

        w_net_max_2 = w_out_4.max(dim=-1, keepdim=False)[0]  # (B, fd, N)
        w_net_mean_2 = w_out_4.mean(dim=-1, keepdim=False)  # (B, fd, N)

        w_out_5 = self.w_dgcnn_conv5(torch.cat((w_net_max_2, w_net_mean_2), 1))  # (B, fd, N)


        w_concat = torch.cat((net_max_1,  # 128
                            net_mean_1,  # 128
                            out_3,
                            w_net_max_1,  # fd
                            w_net_mean_1,  # fd
                            w_out_3,  # fd
                            w_net_max_2,  # fd
                            w_net_mean_2,  # fd
                            w_out_5  # fd
                            ), dim=1)  # (B, C, N)

        rc = self.uv_radial_coefficient_conv(w_concat).transpose(2, 1).reshape(B, N, self.base_num * self.base_num, 3).cuda()
        rc = rc.transpose(3, 2)  # (B, N, 3, basis)
        a = rc[:, :, 0:1, :]  # (B, N, 1, basis)
        sg1 = rc[:, :, 1:2, :]  # (B, N, 1, basis)
        sg2 = rc[:, :, 2:3, :]  # (B, N, 1, basis)
        a = a.repeat((1, 1, up_ratio, 1))  # (B, N, U, basis)
        sg1 = sg1.repeat((1, 1, up_ratio, 1))  # (B, N, U, basis)
        sg2 = sg2.repeat((1, 1, up_ratio, 1))  # (B, N, U, basis)
        # rc = rc.repeat((1, 1, up_ratio, 1))  # (B, N, U, basis)
        # rc = torch.where(rc < 1e-5, 1e-5 * torch.ones_like(rc), rc)

        sin_a = a.sin().unsqueeze(dim=-1).unsqueeze(dim=-1)  # (B, N, U, basis, 1, 1)
        cos_a = a.cos().unsqueeze(dim=-1).unsqueeze(dim=-1)  # (B, N, U, basis, 1, 1)
        sin_a2 = -sin_a  # (B, N, U, basis, 1, 1)
        raw_1 = torch.cat((cos_a, sin_a2), dim=-1)  # (B, N, U, basis, 1, 2)
        raw_2 = torch.cat((sin_a, cos_a), dim=-1)  # (B, N, U, basis, 1, 2)
        R = torch.cat((raw_1, raw_2), dim=-2)  # (B, N, U, basis, 2, 2)
        sg1 = sg1.unsqueeze(dim=-1).unsqueeze(dim=-1)  # (B, N, U, basis, 1, 1)
        sg2 = sg2.unsqueeze(dim=-1).unsqueeze(dim=-1)  # (B, N, U, basis, 1, 1)
        sig_raw_1 = torch.cat((sg1, torch.zeros_like(sg1)), dim=-1)  # (B, N, U, basis, 1, 2)
        sig_raw_2 = torch.cat((torch.zeros_like(sg2), sg2), dim=-1)  # (B, N, U, basis, 1, 2)
        Sigma = torch.cat((sig_raw_1, sig_raw_2), dim=-2)  # (B, N, U, basis, 2, 2)
        Sigma = torch.einsum('bnusij,bnusjk->bnusik', Sigma, R.transpose(-1, -2))
        Sigma = torch.einsum('bnusij,bnusjk->bnusik', R, Sigma)  # (B, N, U, basis, 2, 2)

        a1 = Sigma[:, :, :, :, 0:1, 0:1].squeeze(dim=-1)  # (B, N, U, basis, 1)
        a2 = Sigma[:, :, :, :, 0:1, 1:2].squeeze(dim=-1)  # (B, N, U, basis, 1)
        a3 = Sigma[:, :, :, :, 1:2, 0:1].squeeze(dim=-1)  # (B, N, U, basis, 1)
        a4 = Sigma[:, :, :, :, 1:2, 1:2].squeeze(dim=-1)  # (B, N, U, basis, 1)
        # (B, N, U, 1)

        # ------------------------------------------- set uv ------------------------------------------- #

        sel_uv_index = torch.randint(0, int(up_ratio * up_ratio),
                                     size=(int(B * N), 1, 1)).repeat(1, self.uv_set.size(1), 2).cuda()

        uv = torch.gather(self.uv_set, dim=0, index=sel_uv_index.type(torch.int64)).reshape(B, N, -1, 2)

        u = uv[:, :, :, 0:1]
        v = uv[:, :, :, 1:]  # (B, N, U, 1)

        kk = 0
        supp_phi_list = [u, v]
        for ii in range(self.base_num):
            for jj in range(self.base_num):
                supp_phi_list.append(gauss_phi(self.base_cen_u[ii, jj], self.base_cen_v[ii, jj], u, v, Sigma[:, :, :, kk, :, :]))
                kk += 1

        self.uv_vector = torch.concat(supp_phi_list, dim=-1).cuda()

        kk = 0
        nabla_phi_du_list = [torch.ones_like(u), torch.zeros_like(v)]
        nabla_phi_dv_list = [torch.zeros_like(u), torch.ones_like(v)]
        for ii in range(self.base_num):
            for jj in range(self.base_num):
                nabla_phi_du_list.append(
                    supp_phi_list[kk + 2] * nabla_sigma_du(self.base_cen_u[ii, jj], self.base_cen_v[ii, jj], u, v,
                                                           a1[:, :, :, kk, :],
                                                           (a2[:, :, :, kk, :] + a3[:, :, :, kk, :])))
                nabla_phi_dv_list.append(
                    supp_phi_list[kk + 2] * nabla_sigma_du(self.base_cen_v[ii, jj], self.base_cen_u[ii, jj], v, u,
                                                           a4[:, :, :, kk, :],
                                                           (a2[:, :, :, kk, :] + a3[:, :, :, kk, :])))
                kk += 1

        self.grad_u_vector = torch.concat(nabla_phi_du_list, dim=-1).cuda()
        self.grad_v_vector = torch.concat(nabla_phi_dv_list, dim=-1).cuda()



        xyz_offset = torch.matmul(self.uv_vector, coefficient)  # (B,N,U,6)@(B,N,6,3) -> (B,N,U,3)

        xyz = x.transpose(2, 1).unsqueeze(2) + xyz_offset  # (B,N,U,3)

        du = torch.matmul(self.grad_u_vector, coefficient)
        dv = torch.matmul(self.grad_v_vector, coefficient)

        normal = torch.cross(du, dv)
        normal = F.normalize(normal, dim=-1)  # (B,N,U,3)


        return {'dense_pc': xyz.reshape(B, -1, 3).transpose(2, 1),  # (B,N,U,3)
                'dense_n': normal.reshape(B, -1, 3).transpose(2, 1), #(B,N,U,3)
                # 'sparse_n': cen_normal.reshape(B, -1, 3).transpose(2, 1)
                }

