import torch
import torch.nn.functional as F
import numpy as np
import torch.nn as nn
from torch_scatter import scatter_sum, scatter_mean


class TimeEmbedder(nn.Module):
    def __init__(self, dim, total_time):
        super().__init__()
        # 时间嵌入向量的维度
        self.dim = dim
        # 总时间步数
        self.total_time = total_time

    def forward(self, x):
        # 获取输入张量 x 所在的设备
        device = x.device
        # 计算时间嵌入向量的维度的一半, 前一部分给 sin, 后一部分给 cos
        half_dim = self.dim // 2
        # 把时间步 x 归一化到 [0, 1] 附近
        rel_t = x / (self.total_time - 1)
        """
        torch.linspace(0, 1, half_dim+1, device=device)
            在 [0, 1] 上均匀生成 half_dim+1 个点
        [:-1] 去掉最后一个元素
        sin( (rel_t + bias) · 2π )
        这一行会生成一个列表 emb_sin, 里面有 half_dim 个张量，每个张量对应一个不同偏移下的 sin 值
        """
        emb_sin  = [torch.sin((rel_t + bias) * 0.5 * np.pi) for bias in torch.linspace(0, 1, half_dim+1, device=device)[:-1]]
        # cos( (rel_t + bias) · 2π ), 如果 dim 是偶数，和 half_dim 一样大；如果是奇数，余弦部分会多 1 维
        emb_cos = [torch.cos((rel_t + bias) * 0.5 * np.pi) for bias in torch.linspace(0, 1, self.dim - half_dim+1, device=device)[:-1]]
        # 把这些一维特征沿最后一个维度堆叠起来，形成最终的时间嵌入矩阵 [B, dim]
        emb = torch.stack(emb_sin + emb_cos, dim=-1)
        return emb

class SineTimeEmbedder(nn.Module):
    def __init__(self, dim, num_steps, rescale_steps=5000):
        super().__init__()
        # 时间嵌入向量的维度
        self.dim = dim
        # 总时间步数
        self.num_steps = float(num_steps)
        # 把时间步重新缩放到一个统一范围，默认 5000
        self.rescale_steps = float(rescale_steps)

    def forward(self, x):
        # 把原始时间步按比例映射到新的范围, 不同模型可能训练时使用的扩散步数不同，这里统一缩放到一个较稳定的数值区间，方便时间嵌入学习
        x = x / self.num_steps * self.rescale_steps
        # 获取输入张量 x 所在的设备
        device = x.device
        # 计算时间嵌入向量的维度的一半, 前一部分给 sin, 后一部分给 cos
        half_dim = self.dim // 2
        # 计算频率衰减系数
        emb = np.log(10000) / (half_dim - 1)
        # 构造频率向量 [1,e^−step,e^−2step,...,e^−(half_dim−1)step]
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        # 每个样本的时间步，都乘上所有频率，得到一组不同尺度下的时间特征
        emb = x[:, None] * emb[None, :]
        # 把 sin 和 cos 拼接起来，形成最终的时间嵌入矩阵 [B, dim]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        # 返回最终的时间嵌入向量 [B, dim]
        return emb

## --- torch utils ---
# 把一个 NumPy 数组转成 PyTorch 中不可训练的常量参数
def to_torch_const(x):
    # 把 NumPy 数组 x 转成 PyTorch 张量，并转成 float32 类型
    x = torch.from_numpy(x).float()
    # 把这个张量包装成 nn.Parameter, 但设置 requires_grad=False, 意思是: 它会被模型当成一个“参数”保存, 但不会参与梯度更新, 优点是它可以跟着模型一起 .to(device)、.cuda()、.cpu()、保存和加载
    x = nn.Parameter(x, requires_grad=False)
    return x

# 计算 log(1 - e^a + 1e-40), 防止数值溢出或出现 log(0)
def log_1_min_a(a):
    return np.log(1 - np.exp(a) + 1e-40)

## --- probabily ---

# categorical diffusion related
# 把类别索引 x 转成 log one-hot 表示
def index_to_log_onehot(x, num_classes):
    assert x.max().item() < num_classes, f'Error: {x.max().item()} >= {num_classes}'
    """
    把类别索引转成 one-hot 编码
    x = tensor([2, 0, 1])
    num_classes = 4
    x_onehot = tensor([
        [0, 0, 1, 0],
        [1, 0, 0, 0],
        [0, 1, 0, 0]
    ])
    """
    x_onehot = F.one_hot(x, num_classes)
    # print(x_onehot.sum(dim=0))
    # 把 one-hot 变成 log one-hot: 把最小值截断到 1e-30，避免后面 log(0), 最终效果是: 正确类别位置是 0, 其他类别位置是一个很大的负数
    log_x = torch.log(x_onehot.float().clamp(min=1e-30))
    return log_x

"""
从“按时间步存储的系数表”中，给每个样本取出对应时间步的系数
    coef: 一个按时间步存储的数组/张量
    t: 时间步索引
    batch: 样本所属 batch 的索引
    ndim: 希望输出成几维
"""
def extract(coef, t, batch, ndim=2):
    # 先按时间索引取出对应的系数, 再根据 batch 取出每个节点/边/样本对应的那一份值
    out = coef[t][batch]
    if ndim == 1:
        # 如果要求输出 1 维，就直接返回
        return out
    elif ndim == 2:
        # 如果要求输出 2 维，就在最后加一个维度
        return out.unsqueeze(-1)
    elif ndim == 3:
        # 如果要求输出 3 维，就在最后加两个维度
        return out.unsqueeze(-1).unsqueeze(-1)
    else:
        raise NotImplementedError('ndim > 3')

# 计算 log(e^a + e^b)
def log_add_exp(a, b):
    # 先取 a 和 b 中较大的那个, 这是数值稳定技巧
    maximum = torch.max(a, b)
    # log(e^a + e^b) = m + log(e^a−m + e^b−m), 其中 m = max(a,b)
    return maximum + torch.log(torch.exp(a - maximum) + torch.exp(b - maximum))

# 从类别分布中采样: 输入是 logits，输出是采样得到的类别索引
def log_sample_categorical(logits):
    # 生成和 logits 同形状的均匀随机数，范围在 (0,1)
    uniform = torch.rand_like(logits)
    # 把均匀分布随机数变成 Gumbel 噪声: -log(-log(u))
    gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
    # 把 Gumbel 噪声加到 logits 上，再取最大值对应的索引，采样结果就服从类别分布 p
    sample_index = (gumbel_noise + logits).argmax(dim=-1)
    # 返回采样得到的类别编号
    return sample_index

# 定义两个分类分布之间的 KL 散度: log_prob1 = log p, log_prob2 = log q, 输出是 KL(p||q)
def categorical_kl(log_prob1, log_prob2):
    # KL(p||q) = (i ∑) ​pi​·log(pi/qi)​​
    kl = (log_prob1.exp() * (log_prob1 - log_prob2)).sum(dim=-1)
    return kl

# 计算某个 one-hot 分布在给定 log 概率下的对数概率
def log_categorical(log_x_start, log_prob):
    # (i ∑) xi​·logpi
    return (log_x_start.exp() * log_prob).sum(dim=-1)

# ----- beta  schedule -----
# 根据余弦函数生成一组 beta 值
def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    # 构造从 0 到  T 一共 T+1 个点
    steps = timesteps + 1
    # 生成从 0 到 steps 的等间隔数组，共 steps 个点
    x = np.linspace(0, steps, steps)
    """
    ᾱ_t = [cos((s+x/steps)/(1+s) · π/2)]^2
        把 x 归一化到大致 [0,1] 区间
        加一个小偏移 s, 避免最开始的曲线过于陡峭
        重新归一化，让整体区间仍然合理
        把归一化后的值映射到 [0, π/2] 这个余弦区间附近
        取余弦再平方
    整个 alphas_cumprod 会从接近 1 平滑下降到接近 0
    """
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    # 把整个 alphas_cumprod 序列除以第一个值，做归一化, 使得 ᾱ_0 ​= 1
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    # βt​ = 1 − α_t​ = 1 - ᾱ_t / ᾱ_t-1
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    # 把 betas 限制在 [0, 0.999] 区间: beta=1 意味着这一步完全抹掉原信号，容易导致数值不稳定
    return np.clip(betas, 0, 0.999)

"""
一个自定义平滑 schedule, 用 sigmoid 曲线控制 alphas_cumprod 的变化形状
timesteps: 扩散步数
scale_start: 起始的 alphas_cumprod 值
scale_end: 结束的 alphas_cumprod 值
width: 控制 sigmoid 曲线陡峭程度
return_alphas_bar=False: 是否同时返回累计乘积 alphas_cumprod
"""
def advance_schedule(timesteps, scale_start, scale_end, width, return_alphas_bar=False):
    # 控制 sigmoid 的陡峭程度
    k = width
    A0 = scale_end
    A1 = scale_start

    """
    解一个线性变换系数 a 和 平移系数 b, 目的是让后面的 sigmoid 曲线恰好经过指定起点和终点
        y(x) = a·sigmoid(-kx) + b
        希望在 x=-1 和 x=1 时: 
            一个点取到 scale_start
            一个点取到 scale_end
    """
    a = (A0-A1)/(sigmoid(-k) - sigmoid(k))
    b = 0.5 * (A0 + A1 - a)
    # 生成从 -1 到 1 的 timesteps 个点
    x = np.linspace(-1, 1, timesteps)
    # 根据前面求出的参数，生成一条 sigmoid 形状曲线
    y = a * sigmoid(- k * x) + b
    # 累计信号保留率
    alphas_cumprod = y 
    # 创建一个和 alphas_cumprod 同形状的全 0 数组，用来存每一步的 α_t
    alphas = np.zeros_like(alphas_cumprod)
    # 第 0 步的 α 就是 ᾱ 的第 0 步
    alphas[0] = alphas_cumprod[0]
    # 第 1 步及以后的 α = ᾱ_t / ᾱ_t-1
    alphas[1:] = alphas_cumprod[1:] / alphas_cumprod[:-1]
    # βt​ = 1 − α_t​ = 1 - ᾱ_t / ᾱ_t-1
    betas = 1 - alphas
    # 把 betas 限制在 [0, 1] 区间
    betas = np.clip(betas, 0, 1)
    # 如果不需要返回累计乘积 alphas_cumprod，直接返回 betas
    if not return_alphas_bar:
        return betas
    else:
        return betas, alphas_cumprod

# 一个分段式 schedule, 用不同的斜率控制不同时间段的 alpha 变化
def segment_schedule(timesteps, time_segment, segment_diff):
    # 确保分段时间步数总和等于总步数
    assert np.sum(time_segment) == timesteps
    # 创建一个空列表，用来存每一步的累计信号保留率 alphas_cumprod
    alphas_cumprod = []
    # 遍历每个分段
    for i in range(len(time_segment)):
        # 当前分段的时间步数
        time_this = time_segment[i] + 1
        # 取出当前这一段对应的参数配置
        params = segment_diff[i]
        # 调用 advance_schedule 为这一段生成 schedule
        _, alphas_this = advance_schedule(time_this, **params, return_alphas_bar=True)
        # 把当前段的 alphas_cumprod 加入总列表，但去掉第一个点
        alphas_cumprod.extend(alphas_this[1:])
        # if i == 0:
        #     alphas_cumprod.extend(alphas_this)
        # else:
        #     alphas_cumprod.extend(alphas_this[1:])
    # 把最终拼好的列表转成 NumPy 数组
    alphas_cumprod = np.array(alphas_cumprod)
    # 创建一个和 alphas_cumprod 同形状的全 0 数组，用来存每一步的 α_t
    alphas = np.zeros_like(alphas_cumprod)
    # 第 0 步的 α 就是 ᾱ 的第 0 步
    alphas[0] = alphas_cumprod[0]
    # 第 1 步及以后的 α = ᾱ_t / ᾱ_t-1
    alphas[1:] = alphas_cumprod[1:] / alphas_cumprod[:-1]
    # βt​ = 1 − α_t​ = 1 - ᾱ_t / ᾱ_t-1
    betas = 1 - alphas
    # 把 betas 限制在 [0, 1] 区间
    betas = np.clip(betas, 0, 1)
    # 返回 betas
    return betas

# σ(x) = 1 / 1+e^−x​
def sigmoid(x):
    return 1 / (np.exp(-x) + 1)

# 根据字符串指定的 schedule 类型，生成长度为 num_timesteps 的 betas 序列
def get_beta_schedule(beta_schedule, num_timesteps, **kwargs):
    if beta_schedule == "quad":
        # 使用二次形式的 beta 变化
        betas = (
                np.linspace(
                    kwargs['beta_start'] ** 0.5,
                    kwargs['beta_end'] ** 0.5,
                    num_timesteps,
                    dtype=np.float64,
                )
                ** 2
        )
    elif beta_schedule == "linear":
        # 线性 schedule
        betas = np.linspace(
            kwargs['beta_start'], kwargs['beta_end'], num_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        # 常数 schedule
        betas = kwargs['beta_end'] * np.ones(num_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  
        # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_timesteps, 1, num_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        # beta 按 sigmoid 曲线变化
        s = dict.get(kwargs, 's', 6)
        # 生成从 -s 到 s 的 num_timesteps 个点
        betas = np.linspace(-s, s, num_timesteps)
        # 把 sigmoid 输出映射到 [beta_start, beta_end] 区间
        betas = sigmoid(betas) * (kwargs['beta_end'] - kwargs['beta_start']) + kwargs['beta_start']
    elif beta_schedule == "cosine":
        # 余弦 schedule
        s = dict.get(kwargs, 's', 0.008)
        betas = cosine_beta_schedule(num_timesteps, s=s)
    elif beta_schedule == "advance":
        # 自定义平滑 schedule
        scale_start = dict.get(kwargs, 'scale_start', 0.999)
        scale_end = dict.get(kwargs, 'scale_end', 0.001)
        width = dict.get(kwargs, 'width', 2)
        betas = advance_schedule(num_timesteps, scale_start, scale_end, width)
    elif beta_schedule == "segment":
        # 分段式 schedule
        betas = segment_schedule(num_timesteps, kwargs['time_segment'], kwargs['segment_diff'])
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_timesteps,)
    return betas

# 把 ligand 和 protein 的节点特征、坐标、batch 信息合并成一个统一图表示，并生成一个 mask 标记哪些节点属于 ligand
def compose(protein_h, protein_pos, protein_batch, ligand_h, ligand_pos, ligand_batch):
    # 把 ligand 和 protein 的 batch 索引拼接起来
    all_batch = torch.cat([ligand_batch, protein_batch], dim=0)
    # 对 all_batch 排序，并取稳定升序排序后的索引
    sort_idx = torch.sort(all_batch, stable=True).indices
    # 按照排序后的索引重新排列 all_batch
    all_batch = all_batch[sort_idx]

    """
    生成一个 ligand 的 mask, 标记哪些节点属于 ligand
        生成一个长度等于 ligand 节点数的全 1 张量，再转成布尔值
        生成一个长度等于 protein 节点数的全 0 张量，再转成布尔值
        把这两个张量拼接起来，再按照排序后的索引重新排列
    """
    ligand_mask = torch.cat([
        torch.ones(ligand_batch.size(0), device=ligand_batch.device).bool(),
        torch.zeros(protein_batch.size(0), device=protein_batch.device).bool()
    ], dim=0)[sort_idx]
    # 把 ligand 和 protein 的节点特征拼接起来，再按照排序后的索引重新排列
    all_h = torch.cat([ligand_h, protein_h], dim=0)[sort_idx]
    # 把 ligand 和 protein 的坐标拼接起来，再按照排序后的索引重新排列
    all_pos = torch.cat([ligand_pos, protein_pos], dim=0)[sort_idx]
    # 返回拼接后的节点特征、坐标、batch 信息和 ligand 的 mask
    return all_h, all_pos, all_batch, ligand_mask

"""
ligand_edge_h: ligand 边特征
ligand_edge_index: ligand 边连接关系
ligand_edge_batch: ligand 每条边属于哪个样本
sub_edge_h: sub 边特征
sub_edge_index: sub 边连接关系
sub_edge_batch: sub 每条边属于哪个样本
"""
def edge_compose(sub_edge_h, sub_edge_index, sub_edge_batch, ligand_edge_h, ligand_edge_index, ligand_edge_batch):
    # 把 ligand 边和 sub 边的 batch 标号拼接起来, [E_ligand + E_sub]
    all_batch = torch.cat([ligand_edge_batch, sub_edge_batch], dim=0)
    """
    生成一个 ligand 的边 mask, 标记哪些边属于 ligand
        生成一个长度等于 ligand 边数的全 1 张量，再转成布尔值
        生成一个长度等于 sub 边数的全 0 张量，再转成布尔值
        把这两个张量拼接起来, [E_ligand + E_sub]
    """
    ligand_edge_mask = torch.cat([
        torch.ones(ligand_edge_batch.size(0), device=ligand_edge_batch.device).bool(),
        torch.zeros(sub_edge_batch.size(0), device=sub_edge_batch.device).bool()
    ], dim=0)
    # 把 ligand 边和 sub 边的特征拼接起来, [E_ligand + E_sub, F_edge]
    all_edge_h = torch.cat([ligand_edge_h, sub_edge_h], dim=0)
    # 把 ligand 边和 sub 边的连接关系拼接起来, [2, E_ligand + E_sub]
    all_edge_index = torch.cat([ligand_edge_index, sub_edge_index], dim=1)
    # 返回拼接后的边特征、边连接关系、batch 信息和 ligand 的边 mask
    return all_edge_h, all_edge_index, all_batch, ligand_edge_mask

# 把 fragment 和 ligand 的节点特征、坐标、batch 信息合并成一个统一图表示，并生成一个 mask 标记哪些节点属于 ligand
def frag_ligand_compose(frag_h, frag_pos, frag_batch, ligand_h, ligand_pos, ligand_batch):
    # 把 ligand 和 fragment 的 batch 标号拼接起来, [N_l + N_f]
    all_batch = torch.cat([ligand_batch, frag_batch], dim=0)
    """
    生成一个 ligand 的 mask, 标记哪些节点属于 ligand
        生成一个长度等于 ligand 节点数的全 1 张量，再转成布尔值
        生成一个长度等于 fragment 节点数的全 0 张量，再转成布尔值
        把这两个张量拼接起来
    """
    ligand_mask = torch.cat([
        torch.ones(ligand_batch.size(0), device=ligand_batch.device).bool(),
        torch.zeros(frag_batch.size(0), device=frag_batch.device).bool()
    ], dim=0)
    # 合并节点特征
    all_h = torch.cat([ligand_h, frag_h], dim=0)
    # 合并节点坐标
    all_pos = torch.cat([ligand_pos, frag_pos], dim=0)
    return all_h, all_pos, all_batch, ligand_mask

# 把每个样本的 protein 中心移到原点，同时让 ligand 跟着做同样平移
def center_pos(protein_pos, ligand_pos, protein_batch, ligand_batch, mode="protein"):
    # 如果 mode 为 none，则不进行偏移
    if mode == "none":
        offset = 0.
        pass
    elif mode == "protein":
        # 计算 protein 的中心点
        offset = scatter_mean(protein_pos, protein_batch, dim=0)
        protein_pos = protein_pos - offset[protein_batch]
        ligand_pos = ligand_pos - offset[ligand_batch]
    else:
        raise NotImplementedError
    # 平移后的 protein_pos + 平移后的 ligand_pos + 使用的偏移量 offset
    return protein_pos, ligand_pos, offset

# 输出一个 frag_mask, 长度和 ligand 节点数一致，用来标记哪些 ligand 位置对应 fragment
def get_fragment_mask(ligand_batch, frag_batch):
    # 找到 ligand_batch 中所有不同的分子编号
    unique_molecule_indices = torch.unique(ligand_batch)
    # 创建空列表，用来收集每个分子自己的 fragment mask
    fragment_masks = []
    # 遍历每个分子编号
    for molecule_index in unique_molecule_indices:
        # 取出当前样本里 fragment 的所有节点索引
        fragment_indices = torch.where(frag_batch == molecule_index)[0]
        # 取出当前样本里 ligand 的所有节点索引
        ligand_indices = torch.where(ligand_batch == molecule_index)[0]
        # 生成一个布尔张量，长度等于当前样本 ligand 节点数，初始全是 False
        fragment_mask = torch.zeros_like(ligand_batch[ligand_indices], dtype=torch.bool)
        # 把前 len(fragment_indices) 个位置设成 True
        fragment_mask[:len(fragment_indices)] = True
        # 把当前分子的 fragment mask 加入总列表
        fragment_masks.append(fragment_mask)
    # 把所有分子的局部 mask 按顺序拼接起来，得到完整 batch 的 mask
    frag_mask = torch.cat(fragment_masks)
    return frag_mask
"""
ligand_batch = tensor([0,0,0,0, 1,1,1,1,1])
frag_batch = tensor([0,0, 1,1,1])
unique_molecule_indices = tensor([0, 1])

处理分子 0
    fragment_indices = tensor([0,1])
    ligand_indices = tensor([0,1,2,3])
    fragment_mask = tensor([False, False, False, False])
    fragment_mask = tensor([True, True, False, False])
处理分子 1
    fragment_indices = tensor([2,3,4])
    ligand_indices = tensor([5,6,7,8,9])
    fragment_mask = tensor([False, False, False, False, False])
    fragment_mask = tensor([True, True, True, False, False])
frag_mask = [True, True, False, False, True, True, True, False, False]
分子 0 的 4 个 ligand 原子里，前 2 个是 fragment
分子 1 的 5 个 ligand 原子里，前 3 个是 fragment
前提: 
    对每个分子, ligand 内部原子的排列顺序必须是：
    [fragment原子..., 非fragment原子...]
"""