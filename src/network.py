
from copy import deepcopy
from pathlib import Path
import torch
from torch import nn


def MLP(channels: list, do_bn=True):
    """ Multi-layer perceptron """
    n = len(channels)
    layers = []
    for i in range(1, n):
        layers.append(
            nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
        if i < (n-1):
            if do_bn:
                # layers.append(nn.BatchNorm1d(channels[i]))
                layers.append(nn.InstanceNorm1d(channels[i]))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def normalize_keypoints(kpts, image_shape):
    """ Normalize keypoints locations based on image image_shape"""
    _, _, height, width = image_shape
    one = kpts.new_tensor(1)
    size = torch.stack([one*width, one*height])[None]
    center = size / 2
    scaling = size.max(1, keepdim=True).values * 0.7
    return (kpts - center[:, None, :]) / scaling[:, None, :]


class KeypointEncoder(nn.Module):
    """ Joint encoding of visual appearance and location using MLPs"""
    def __init__(self, feature_dim, layers):
        super().__init__()
        self.encoder = MLP([2] + layers + [feature_dim])
        nn.init.constant_(self.encoder[-1].bias, 0.0)

    def forward(self, kpts):
        inputs = kpts.transpose(1, 2)
        # return self.encoder(torch.cat(inputs, dim=1))
        return self.encoder(inputs)


def attention(query, key, value):
    dim = query.shape[1]
    scores = torch.einsum('bdhn,bdhm->bhnm', query, key) / dim**.5
    prob = torch.nn.functional.softmax(scores, dim=-1)
    return torch.einsum('bhnm,bdhm->bdhn', prob, value), prob


class MultiHeadedAttention(nn.Module):
    """ Multi-head attention to increase model expressivitiy """
    def __init__(self, num_heads: int, d_model: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.dim = d_model // num_heads
        self.num_heads = num_heads
        self.merge = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.proj = nn.ModuleList([deepcopy(self.merge) for _ in range(3)])

    def forward(self, query, key, value):
        batch_dim = query.size(0)

        x, prob = attention(query, key, value)
        self.prob.append(prob)
        return self.merge(x.contiguous().view(batch_dim, self.dim*self.num_heads, -1))


class AttentionalPropagation(nn.Module):
    def __init__(self, feature_dim: int, num_heads: int):
        super().__init__()
        self.attn = MultiHeadedAttention(num_heads, feature_dim)
        self.mlp = MLP([feature_dim*2, feature_dim*2, feature_dim])
        nn.init.constant_(self.mlp[-1].bias, 0.0)

    def forward(self, x, source):
        message = self.attn(x, source, source)
        return self.mlp(torch.cat([x, message], dim=1))


class AttentionalGNN(nn.Module):
    def __init__(self, feature_dim: int, layer_names: list):
        super().__init__()
        self.layers = nn.ModuleList([
            AttentionalPropagation(feature_dim, 4)
            for _ in range(len(layer_names))])
        self.names = layer_names

    def forward(self, desc0, desc1):
        for layer, name in zip(self.layers, self.names):
            layer.attn.prob = []
            if name == 'cross':
                src0, src1 = desc1, desc0
            else:  # if name == 'self':
                src0, src1 = desc0, desc1
            delta0, delta1 = layer(desc0, src0), layer(desc1, src1)
            desc0, desc1 = (desc0 + delta0), (desc1 + delta1)
        return desc0, desc1


def log_sinkhorn_iterations(Z, log_mu, log_nu, iters: int):
    """ Perform Sinkhorn Normalization in Log-space for stability"""
    u, v = torch.zeros_like(log_mu), torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(Z + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)
    return Z + u.unsqueeze(2) + v.unsqueeze(1)


def log_optimal_transport(scores, alpha, iters: int):
    """ Perform Differentiable Optimal Transport in Log-space for stability"""
    b, m, n = scores.shape
    one = scores.new_tensor(1)
    ms, ns = (m*one).to(scores), (n*one).to(scores)

    bins0 = alpha.expand(b, m, 1)
    bins1 = alpha.expand(b, 1, n)
    alpha = alpha.expand(b, 1, 1)

    couplings = torch.cat([torch.cat([scores, bins0], -1),
                           torch.cat([bins1, alpha], -1)], 1)

    norm = - (ms + ns).log()
    log_mu = torch.cat([norm.expand(m), ns.log()[None] + norm])
    log_nu = torch.cat([norm.expand(n), ms.log()[None] + norm])
    log_mu, log_nu = log_mu[None].expand(b, -1), log_nu[None].expand(b, -1)

    Z = log_sinkhorn_iterations(couplings, log_mu, log_nu, iters)
    Z = Z - norm  # multiply probabilities by M+N
    return Z


def arange_like(x, dim: int):
    return x.new_ones(x.shape[dim]).cumsum(0) - 1  # traceable in 1.1


class Network(nn.Module):

    default_config = {
        'descriptor_dim': 4, #NOTEsp 一句实际需求修改
        'weights': 'indoor',
        'keypoint_encoder': [32, 64, 128],
        'GNN_layers': ['self', 'cross'] * 9,
        'sinkhorn_iterations': 100,
        'match_threshold': 0.5,
    }

    def __init__(self, config):
        super().__init__()
        self.config = {**self.default_config, **config}

        self.         kenc = KeypointEncoder(
            self.config['descriptor_dim'], self.config['keypoint_encoder'])

        self.gnn = AttentionalGNN(
            self.config['descriptor_dim'], self.config['GNN_layers'])

        self.final_proj = nn.Conv1d(
            self.config['descriptor_dim'], self.config['descriptor_dim'],
            kernel_size=1, bias=True)

        bin_score = torch.nn.Parameter(torch.tensor(1.))
        self.register_parameter('bin_score', bin_score)



    def forward(self, data):

        # desc0, desc1 = data['descriptors0'].double(), data['descriptors1'].double()
        # kpts0, kpts1 = data['keypoints0'].double(), data['keypoints1'].double()

        desc01, desc11 = data['descriptors0'], data['descriptors1']
        kpts01, kpts11 = data['keypoints0'], data['keypoints1']

        # NOTEsp 删除部分点时要用
        n0, n1 = data['rdm0'][:, 0], data['rdm1'][:, 0]

        unique_vec0, _ = torch.unique(n0, sorted=True, return_inverse=True)
        unique_vec1, _ = torch.unique(n1, sorted=True, return_inverse=True)
        # Notesp alt 是否随机遮盖部分点,从这选择
        # desc0, kpts0, desc1, kpts1 = desc01[:, unique_vec0], kpts01[:, unique_vec0], desc11[:, unique_vec1], kpts11[:, unique_vec1]
        desc0, kpts0, desc1, kpts1 = desc01, kpts01, desc11, kpts11

        desc0 = desc0.transpose(1,2)
        desc1 = desc1.transpose(1,2)
        # kpts0 = torch.reshape(kpts0, (1, -1, 2))
        # kpts1 = torch.reshape(kpts1, (1, -1, 2))
    
        if kpts0.shape[1] == 0 or kpts1.shape[1] == 0:  # no keypoints
            shape0, shape1 = kpts0.shape[:-1], kpts1.shape[:-1]
            return {
                'matches0': kpts0.new_full(shape0, -1, dtype=torch.int)[0],
                'matches1': kpts1.new_full(shape1, -1, dtype=torch.int)[0],
                # 'matching_scores0': kpts0.new_zeros(shape0)[0],
                # 'matching_scores1': kpts1.new_zeros(shape1)[0],
                'skip_train': True
            }

        # file_name = data['file_name']
        # all_matches = data['all_matches'].permute(1,2,0) # shape=torch.Size([1, 87, 2])
        all_match = data['all_matches']
        # Notesp alt 是否随机遮盖部分点,从这选择
        # all_matches = all_match[:, unique_vec0][:, :, unique_vec1]
        all_matches = all_match


        match1, match2 = 1-torch.sum(all_matches, dim=2), 1-torch.sum(all_matches, dim=1)

        zeros_b = torch.zeros(all_match.shape[0], 1, 1).cuda()

        all_matches = torch.cat([torch.cat([all_matches, match1.unsqueeze(2)],-1),torch.cat([match2.unsqueeze(1),zeros_b],-1)], 1)

        desc0 = desc0 + self.kenc(kpts0)
        desc1 = desc1 + self.kenc(kpts1)

        # Multi-layer Transformer network.
        desc0, desc1 = self.gnn(desc0, desc1)

        # Final MLP projection.
        mdesc0, mdesc1 = self.final_proj(desc0), self.final_proj(desc1)

        # Compute matching descriptor distance.
        scores = torch.einsum('bdn,bdm->bnm', mdesc0, mdesc1)
        scores = scores / self.config['descriptor_dim']**.5

        # Run the optimal transport.
        scores = log_optimal_transport(
            scores, self.bin_score,
            iters=self.config['sinkhorn_iterations'])

        # Get the matches with score above "match_threshold".
        max0, max1 = scores[:, :-1, :-1].max(2), scores[:, :-1, :-1].max(1)
        indices0, indices1 = max0.indices, max1.indices
        mutual0 = arange_like(indices0, 1)[None] == indices1.gather(1, indices0)
        mutual1 = arange_like(indices1, 1)[None] == indices0.gather(1, indices1)
        zero = scores.new_tensor(0)
        mscores0 = torch.where(mutual0, max0.values.exp(), zero)
        mscores1 = torch.where(mutual1, max1.values.exp(), zero)
        # mscores1 = torch.where(mutual1, mscores0.gather(1, indices1), zero)
        valid0 = mutual0 & (mscores0 > self.config['match_threshold'])
        valid1 = mutual1 & (mscores1 > self.config['match_threshold'])
        # valid0 = mutual0
        # valid1 = mutual1 & valid0.gather(1, indices1)
        indices0 = torch.where(valid0, indices0, indices0.new_tensor(-1))
        indices1 = torch.where(valid1, indices1, indices0.new_tensor(-1))

#met     # 计算预测的匹配矩阵
        batch_size = indices0.size(0)
        n = indices0.size(1)
        m = indices1.size(1)
        # m = all_matches.size(2) - 1
        # 初始化预测矩阵为全False
        pred_matrix = torch.zeros((batch_size, n, m), dtype=torch.bool, device=indices0.device)

        valid = (indices0 != -1) & (indices0 < m)
        batch_indices, row_indices = torch.where(valid)
        col_indices = indices0[valid]

        # 填充预测矩阵中有效的匹配对
        pred_matrix[batch_indices, row_indices, col_indices] = True
        # 获取真实匹配矩阵（排除虚拟节点）
        true_matrix = all_matches[:, :-1, :-1].bool()
        TP = (pred_matrix & true_matrix).sum().item()
        FP = (pred_matrix & ~true_matrix).sum().item()
        FN = (~pred_matrix & true_matrix).sum().item()
        TN = (~pred_matrix & ~true_matrix).sum().item()




        num_yes = torch.sum(all_matches[:, :-1, :-1].max(2).indices == indices0)+torch.sum(all_matches[:, :-1, :-1].max(1).indices == indices1)
        num_none = torch.sum(-1 == indices0)+torch.sum(-1 == indices1)
        num_no = (all_matches.shape[1]-1+all_matches.shape[2]-1)*all_matches.shape[0]-num_yes-num_none
        num_sum = torch.sum(all_matches[:, :-1, :-1])*2 # 应该有的正确匹配的数量,a->b,b->a,所以乘以2

        # check if indexed correctly
        loss = []

        # rdm0, rdm1 = data['rdm0'], data['rdm1']

        log_p = torch.log(abs(scores.exp()) + 1e-9)
        indices_p = torch.where(all_matches == 1)

        loss_mean = -log_p[indices_p].mean()
        '''
        for cur_log_p in log_p:
            # cur_log_p = log_p[i]
            # loss = -torch.diag(cur_log_p)[:-1].mean()
            loss.append(-torch.diag(cur_log_p)[:-1].mean())
            # loss.append(-torch.log(scores[0][i][i].exp()))

        # for i in range(len(all_matches[0])):
        #     x = all_matches[0][i][0]
        #     y = all_matches[0][i][1]
        #     loss.append(-torch.log(scores[0][x][y].exp() )) # check batch size == 1 ?


        # for p0 in unmatched0:
        #     loss += -torch.log(scores[0][p0][-1])
        # for p1 in unmatched1:
        #     loss += -torch.log(scores[0][-1][p1])
        loss_mean = torch.mean(torch.stack(loss))
        '''
        # loss_mean = torch.reshape(loss_mean, (1, -1))
        return {
            'TP': TP,
            'FP': FP,
            'FN': FN,
            'TN': TN,
            'num_yes': num_yes, # use -1 for invalid match
            'num_none': num_sum, # use -1 for invalid match TODO
            'num_no': num_no,
            'indices0': indices0,
            'trueorfalse': all_matches[:, :-1, :-1].max(2).indices == indices0,
            'mscores0': mscores0,
            # 'matching_scores1': mscores1[0],
            'loss': loss_mean,
            'skip_train': False
        }


