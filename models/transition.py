import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from models.diffusion import categorical_kl, extract, index_to_log_onehot, log_1_min_a, log_add_exp, log_categorical, log_sample_categorical, to_torch_const

"""
这个 ContigousTransition 类实现的是连续变量上的扩散前向/反向过程工具
它主要负责三件事: 
    根据 beta 序列，预先算好扩散过程中要用到的各种系数
    在前向扩散里，给原始数据 x 加噪声，得到 x_t
    在反向采样里，根据模型重建的 x_0 和当前 x_t, 采样出上一步 x_t-1
它既可以处理连续变量，比如坐标、实值特征, 也可以处理离散类别变量先转 one-hot 再加连续噪声的情况

betas
    扩散过程每一步的噪声强度序列，通常是长度为 T 的数组
    比如第 t 步加多少噪声，就是由 beta_t 控制
num_classes=None
    默认是 None, 表示处理的是连续变量
    如果不是 None, 比如 num_classes=10, 表示输入是离散类别变量, 会先转成 one-hot, 再按连续向量加噪
scaling=1.
    对输入 x 进行缩放用的系数
    实际加噪前会执行 x = x / scaling
"""
class ContigousTransition(nn.Module):
    def __init__(self, betas, num_classes=None, scaling=1.):
        super().__init__()
        self.num_classes = num_classes
        self.scaling = scaling
        # α_t
        alphas  = 1. - betas
        # ᾱ_t
        alphas_bar = np.cumprod(alphas, axis=0)
        # ᾱ_t-1, 最前面补一个 1, 后面接上 alphas_bar 去掉最后一个元素
        alphas_bar_prev = np.concatenate([[1.], alphas_bar[:-1]])
        # 把 numpy 数组转换成 PyTorch 常量张量
        self.betas = to_torch_const(betas)
        self.alphas = to_torch_const(alphas)
        self.alphas_bar = to_torch_const(alphas_bar)
        self.alphas_bar_prev = to_torch_const(alphas_bar_prev)
        # √(1 / ᾱ_t), 用于从 x_t 和噪声预测结果还原 x_0
        self.sqrt_recip_alphas_bar = to_torch_const(np.sqrt(1.0 / alphas_bar))
        # √(1 / ᾱ_t - 1), 用于从 x_t 和噪声预测结果还原 x_0
        self.sqrt_recipm1_alphas_bar = to_torch_const(np.sqrt(1.0 / alphas_bar - 1))

        """
        q(xt-1|xt,x0) = N(μq,Σq)
            其中 μq 和 Σq 分别是后验均值和后验方差, 二者可近似表达为
                μq = μt(xt,x0) = √ᾱ_t-1 · βt / (1 - ᾱ_t) · x0 + √αt · (1- ᾱ_t-1) / (1 - ᾱ_t) · xt
                Σq = β̄_t = βt · (1- ᾱ_t-1) / (1 - ᾱ_t) 
            在采样时，我们就要用模型预测的 x0 来估计这个分布的均值，再从中采样得到 xt-1
        coef_x0
            后验均值里乘在 x_0 前面的系数
        coef_xt
            后验均值里乘在 x_t 前面的系数
        std
            后验分布的标准差
        """
        self.coef_x0 = to_torch_const(np.sqrt(alphas_bar_prev) * betas / (1 - alphas_bar))
        self.coef_xt = to_torch_const(np.sqrt(alphas) * (1 - alphas_bar_prev) / (1 - alphas_bar))
        self.std = to_torch_const(np.sqrt((1 - alphas_bar_prev) * betas / (1 - alphas_bar)))

    # 给输入 x 按照指定时间步 t 加噪，得到 x_t
    def add_noise(self, x, time_step, batch):
        # 离散变量先嵌入成 one-hot 向量，再在这个连续空间里加高斯噪声
        if self.num_classes is not None:  # categorical values using continuous noise
            x = F.one_hot(x, self.num_classes).float()
        # 对输入做缩放: 如果原始数据数值范围较大，直接加噪可能不稳定，所以先除以 scaling
        x = x / self.scaling
        # 提取时间步对应的 ᾱ_t, 得到每个图对应的累计保留比例
        a_bar = self.alphas_bar.index_select(0, time_step)
        # 把每个图的时间步扩展到每个节点
        a_bar = a_bar.index_select(0, batch).unsqueeze(-1)
        # 创建一个和 x 形状相同的全零张量，并放到和 x 相同的设备、类型上
        noise = torch.zeros_like(x).to(x)
        # 把刚才这个全零张量原地改成标准高斯噪声
        noise.normal_()
        # 计算 x_t = √ᾱ_t · x0 + √(1-ᾱ_t) · noise
        pert = a_bar.sqrt() * x + (1 - a_bar).sqrt() * noise
        if self.num_classes is None: # continuous values
            return pert
        else:
            return pert, x
            
    # 已知当前时刻的 x_t 和模型重建出的 x_0, 采样出 x_{t-1}
    def get_prev_from_recon(self, x_t, x_recon, t, batch):
        # 从预先计算好的系数中，按每个节点对应的时间步取出当前该用的值
        coef_x0 = extract(self.coef_x0, t, batch)
        coef_xt = extract(self.coef_xt, t, batch)
        # 判断每个节点是否属于 t=0 的样本: 因为当已经到 t=0 时，就不应该再继续随机采样噪声了，应该直接输出均值
        time_zero = (t[batch] == 0).unsqueeze(-1)

        # 计算后验均值: μ = coef_x0 * x_recon + coef_xt * x_t
        mu = coef_x0 * x_recon + coef_xt * x_t
        # 取出当前步后验分布的标准差
        sigma = extract(self.std, t, batch)
        # 从后验分布中采样: x_{t-1} = μ + σ * ε, ε ~ N(0,1)
        x_prev = mu + sigma * torch.randn_like(mu)
        # 如果当前节点属于 t=0 的样本，则直接输出均值，否则从后验分布中采样
        x_prev = torch.where(time_zero, mu, x_prev)
        # 返回采样得到的上一步结果 x_{t-1}
        return x_prev


    # 采样初始噪声
    def sample_init(self, shape):
        if self.num_classes is None:
            # 如果处理的是连续变量，则直接采样标准高斯噪声
            return torch.randn(shape).to(self.betas.device)
        else:
            # 如果处理的是离散类别变量，则采样标准高斯噪声，并转换成 one-hot 向量
            return torch.randn([shape, self.num_classes]).to(self.betas.device)


"""
离散变量 v 的扩散过程 q(vt|v0)
V_t = α_t·V_t-1 + (1-α_t) / K
v_t = ᾱ_t·V_0 + (1-ᾱ_t) / K
    以概率 αt 保留原来的类别分布
    以概率 1-αt 变成均匀分布（在所有 K=num_classes 个类别里随机选）
"""
class CategoricalTransition(nn.Module):
    def __init__(self, betas, num_classes):
        super().__init__()
        self.num_classes = num_classes
        # α_t
        alphas  = 1. - betas
        # ᾱ_t
        alphas_bar = np.cumprod(alphas, axis=0)
        # ᾱ_t-1
        alphas_bar_prev = np.concatenate([[1.], alphas_bar[:-1]])
        # 把这些 numpy 数组转成 torch 张量并保存
        self.betas = to_torch_const(betas)
        self.alphas = to_torch_const(alphas)
        self.alphas_bar = to_torch_const(alphas_bar)
        self.alphas_bar_prev = to_torch_const(alphas_bar_prev)
        # log α_t
        log_alphas = np.log(alphas)
        # log ᾱ_t
        log_alphas_bar = np.cumsum(log_alphas)
        # log α_t
        self.log_alphas = to_torch_const(log_alphas)
        # log (1-α_t)
        self.log_1_min_alphas = to_torch_const(log_1_min_a(log_alphas))
        # log ᾱ_t
        self.log_alphas_bar = to_torch_const(log_alphas_bar)
        # log (1-ᾱ_t)
        self.log_1_min_alphas_bar = to_torch_const(log_1_min_a(log_alphas_bar))

    # 给离散变量 v 加离散噪声，得到第 t 步的扰动结果 v_t = ᾱ_t * V0 + (1-ᾱ_t) / K
    def add_noise(self, v, time_step, batch):
        # 把类别编号 v 转成 log one-hot
        log_node_v0 = index_to_log_onehot(v, self.num_classes)
        # 根据前向扩散分布 q(vt|v0) 从中采样得到第 t 步的类别, 得到: 采样得到的类别编号 + 对应的 log one-hot 表示
        v_perturbed, log_node_vt = self.q_vt_sample(log_node_v0, time_step, batch)
        # 把采样出来的类别编号，再变成普通 one-hot
        v_perturbed = F.one_hot(v_perturbed, self.num_classes).float()
        # one-hot 形式的扰动结果 + 扰动后的 log one-hot + 原始类别的 log one-hot
        return v_perturbed, log_node_vt, log_node_v0
    
    # 输入类别编号 v, 输出 one-hot
    def onehot_encode(self, v):
        return F.one_hot(v, self.num_classes).float()

    # 先求 q(vt|v0) 的概率分布，再从这个分布里采样
    def q_vt_sample(self, log_v0, t, batch):
        # 先计算 q(vt|v0) 的 log 概率分布
        log_q_vt_v0 = self.q_vt_pred(log_v0, t, batch)
        # 根据这个类别分布进行采样，得到具体的类别编号
        sample_class = log_sample_categorical(log_q_vt_v0)
        # 把采样得到的类别编号再转成 log one-hot
        log_sample = index_to_log_onehot(sample_class, self.num_classes)
        # 采样类别编号 + 该类别的 log one-hot 表示
        return sample_class, log_sample

    # 已知原始类别 v0, 经过 t 步扩散后变成各类别的概率
    def q_vt_pred(self, log_v0, t, batch):
        # 记录输入张量有几维
        ndim = log_v0.ndim
        # 取出每个节点对应时间步的 log ᾱ_t、log (1-ᾱ_t)
        log_alpha_bar_t = extract(self.log_alphas_bar, t, batch, ndim=ndim)
        log_1_min_alpha_bar = extract(self.log_1_min_alphas_bar, t, batch, ndim=ndim)
        # 计算 log(ᾱ_t * V0 + (1-ᾱ_t) / K)
        log_probs = log_add_exp(
            log_v0 + log_alpha_bar_t,
            log_1_min_alpha_bar - np.log(self.num_classes)
        )
        return log_probs

    # 已知上一时刻的类别 vt-1, 经过一步扩散后变成各类别的概率 q(vt | vt-1)
    def q_v_pred_one_timestep(self, log_vt_1, t, batch):
        # 获取维度数
        ndim = log_vt_1.ndim
        # 取出每个节点对应时间步的 log α_t、log (1-α_t)
        log_alpha_t = extract(self.log_alphas, t, batch, ndim=ndim)
        log_1_min_alpha_t = extract(self.log_1_min_alphas, t, batch, ndim=ndim)
        # 计算 log(α_t * Vt-1 + (1-α_t) / K)
        log_probs = log_add_exp(
            log_vt_1 + log_alpha_t,
            log_1_min_alpha_t - np.log(self.num_classes)
        )
        return log_probs

    """
    计算真实后验 q(vt-1|vt,v0)
    q(vt-1 | vt, v0) = q(vt | vt-1, v0) * q(vt-1 | v0) / q(vt | v0)
                     = q(vt | vt-1) * q(vt-1 | v0) / q(vt | v0)
                     ∝ q(vt | vt-1) * q(vt-1 | v0)
        q(vt | v0) 对 vt-1 来说只是归一化常数，可以忽略
    """
    def q_v_posterior(self, log_v0, log_vt, t, batch):
        t_minus_1 = t - 1
        # 如果 t-1 < 0, 就强制设为 0
        t_minus_1 = torch.where(t_minus_1 < 0, torch.zeros_like(t_minus_1), t_minus_1)  # Remove negative values, will not be used anyway for final decoder
        # 计算 q(vt-1 | v0)
        log_qvtmin_v0 = self.q_vt_pred(log_v0, t_minus_1, batch)  # q(vt-1 | v0)
        # 记录输入维度数
        ndim = log_v0.ndim

        if ndim == 2:
            # 如果维度数为 2, 就在最后一维增加一个维度
            t_expand = t[batch].unsqueeze(-1)
        elif ndim == 3:
            # 如果维度数为 3, 就在最后一维增加两个维度
            t_expand = t[batch].unsqueeze(-1).unsqueeze(-1)
        else:
            raise NotImplementedError('ndim not supported')
        # 当 t=0 时, q(v-1|v0) 没有意义，此时直接把它替换成 log_v0, 也就是说，在 t=0 时，认为前一步就是原始类别本身
        log_qvtmin_v0 = torch.where(t_expand == 0, log_v0, log_qvtmin_v0)
        # 构造后验的未归一化 log 概率 log q(vt-1 | vt) + log q(vt-1 | v0)
        unnormed_logprobs = log_qvtmin_v0 + self.q_v_pred_one_timestep(log_vt, t, batch)
        # 对未归一化的 log 概率做归一化
        log_vtmin_given_vt_v0 = unnormed_logprobs - torch.logsumexp(unnormed_logprobs, dim=-1, keepdim=True)
        # 返回真实后验分布的 log 概率
        return log_vtmin_given_vt_v0

    # 计算离散变量在第 t 步的训练损失
    def compute_v_Lt(self, log_v_post_true, log_v_post_pred, log_v0, t, batch):
        # 计算真实后验和模型预测后验之间的 KL 散度 DKL( q(vt-1|vt,v0) || pθ(vt-1|vt) )
        kl_v = categorical_kl(log_v_post_true, log_v_post_pred)
        # 计算 decoder 的负对数似然 −log pθ​(v0|v1​), 在 t=0 这一步，不再用 KL，而是直接让模型尽量预测出原始类别 v0
        decoder_nll_v = - log_categorical(log_v0, log_v_post_pred)
        # 获取维度数
        ndim = log_v_post_true.ndim
        # 构造一个 mask, 表示每个节点是否属于 t=0 的样本
        if ndim == 2:
            mask = (t == 0).float()[batch]
        elif ndim == 3:
            mask = (t == 0).float()[batch].unsqueeze(-1)
        else:
            raise NotImplementedError('ndim not supported')
        # 当 t=0 时，用 decoder_nll_v; 当 t>0 时，用 kl_v
        loss_v = mask * decoder_nll_v + (1 - mask) * kl_v
        return loss_v
        
    # 生成离散扩散采样时的初始状态 v_T
    def sample_init(self, n):
        # 创建一个形状为 [n, num_classes] 的全零张量，并放到和 betas 相同的设备上
        init_log_atom_vt = torch.zeros(n, self.num_classes).to(self.betas.device)
        # 从均匀分布中采样 n 个初始类别
        init_types = log_sample_categorical(init_log_atom_vt)
        # 把采样出的类别编号转成 one-hot
        init_onehot = self.onehot_encode(init_types)
        # 再把类别编号转成 log one-hot
        log_vt = index_to_log_onehot(init_types, self.num_classes)
        # 返回初始类别编号、初始类别 one-hot 表示和初始类别 log one-hot 表示
        return init_types, init_onehot, log_vt


"""
CategoricalTransition 的更一般化版本, 每一步往一个指定初始分布 init_prob 扰动，可以实现: 
- 往均匀分布扩散
- 往第一个类别“吸收”
- 往最后一个 mask 类“吸收”

betas: 每一步的噪声强度
num_classes: 类别总数
init_prob: 扩散最终趋向的目标分布
"""
class GeneralCategoricalTransition(nn.Module):
    def __init__(self, betas, num_classes, init_prob=None):
        super().__init__()
        self.eps = 1e-30
        self.num_classes = num_classes
        if init_prob is None:
            # 如果没有传 init_prob, 默认设成均匀分布
            self.init_prob = np.ones(num_classes) / num_classes
        elif init_prob == 'absorb':  # absorb all states into the first one
            # 吸收到第一个类别: 先创建一个全是 0.01 的数组, 把第 0 类设成 1, 最后归一化
            init_prob = 0.01 * np.ones(num_classes)
            init_prob[0] = 1
            self.init_prob = init_prob / np.sum(init_prob)
        elif init_prob == 'tomask':  # absorb all states into the the mask type (last one)
            # 吸收到最后一个类别, 通常最后一个类别可能是 mask token
            init_prob = 0.001 * np.ones(num_classes)
            init_prob[-1] = 1.
            self.init_prob = init_prob / np.sum(init_prob)
        elif init_prob == 'uniform':
            # 均匀分布
            self.init_prob = np.ones(num_classes) / num_classes
        else:
            # 如果用户传入的是一个自定义分布, 进行归一化
            self.init_prob = init_prob / np.sum(init_prob)
        self.betas = (betas)
        self.num_timesteps = len(betas)
        
        """
        构造一步转移矩阵 q(x_t | x_t-1)
            对每个时间步 t, 调用 _get_transition_mat(t), 构造对应的转移矩阵 q(x_t | x_t-1)
            每个 Q_t 的形状是: (K,K)
            行: 当前状态 x_t-1
            列: 下一步状态 x_t
            Q_t[i, j] 表示从类别 i 转到类别 j 的概率
        把所有转移矩阵堆叠成一个形状为 (T, K, K) 的张量
        """
        q_one_step_mats = [self._get_transition_mat(t) for t in range(0, self.num_timesteps)]
        q_one_step_mats = np.stack(q_one_step_mats, axis=0)  # (T, K, K)
        
        """"
        构造从初始状态直接到第 t 步的转移矩阵
            先取第 0 步的一步转移矩阵，作为当前累计矩阵
        """
        q_mat_t = q_one_step_mats[0]
        # 先把第一个累计矩阵放进列表里, 即 q_mats[0] = q(x1|x0)
        q_mats = [q_mat_t]
        """
        从第 2 步开始，每次都把当前累计矩阵和下一步转移矩阵做张量积
            q_mat_t 是 q(xt|x0)
            q_one_step_mats[t] 是 q(xt+1|xt)
            那么乘起来就得到: q(xt+1|x0)
        """
        for t in range(1, self.num_timesteps):
            q_mat_t = np.tensordot(q_mat_t, q_one_step_mats[t], axes=[[1], [0]])
            q_mats.append(q_mat_t)
        # 把所有转移矩阵堆叠成一个形状为 (T, K, K) 的张量
        q_mats = np.stack(q_mats, axis=0)
        # 把每个一步转移矩阵做转置, Qt[i,j]=q(xt=j | xt-1=i) -> Qt[j,i]=q(xt=i | xt-1=j)
        transpopse_q_onestep_mats = np.transpose(q_one_step_mats, axes=[0, 2, 1])
        # 转成 torch 常量
        self.q_mats = to_torch_const(q_mats)
        self.transpopse_q_onestep_mats = to_torch_const(transpopse_q_onestep_mats)

    # 构造第 t 步的一步转移矩阵 Qt = q(xt|xt-1)
    def _get_transition_mat(self, t):
        """Computes transition matrix for q(x_t|x_{t-1}).

        Contrary to the band diagonal version, this method constructs a transition
        matrix with uniform probability to all other states.

        Args:
        t: timestep. integer scalar.

        Returns:
        Q_t: transition matrix. shape = (num_classes, num_classes).
        """
        # 构造第 t 步的一步转移矩阵
        beta_t = self.betas[t]
        if self.init_prob is None:
            # 先创建一个矩阵，所有元素都填成 beta_t/K, 给所有类别一个基础噪声概率
            mat = np.full(shape=(self.num_classes, self.num_classes),
                        fill_value=beta_t/float(self.num_classes),
                        dtype=np.float64)
            # 取出对角线位置的索引
            diag_indices = np.diag_indices_from(mat)
            # 计算对角线位置的值 = 1 - beta_t * (K-1)/K = 1 - beta_t + beta_t/K, 保留原类别大部分概率, 同时还给所有类别包括自己一点均匀噪声
            diag_val = 1. - beta_t * (self.num_classes-1.)/self.num_classes
            # 把对角线位置的值赋值给矩阵
            mat[diag_indices] = diag_val
        else:
            # 先把 init_prob 复制成一个矩阵，每一行都一样: 无论当前类别是什么，噪声部分都倾向于跳到 init_prob 指定的分布
            mat = np.repeat(np.expand_dims(self.init_prob, 0), self.num_classes, axis=0)
            # 把上面这个“噪声分布矩阵”乘以 beta_t
            mat = beta_t * mat
            # 计算对角线位置的值 = 1 - beta_t, 保留原类别大部分概率
            mat_diag = np.eye(self.num_classes) * (1. - beta_t)
            # 把“噪声部分”和“保留原类别部分”加起来, Qt = (1-beta_t) * I + beta_t * init_prob, 以 1-beta_t 的概率保留当前类别, 以 beta_t 的概率按 init_prob 去重新采样类别
            mat = mat + mat_diag
        # 返回构造好的第 t 步转移矩阵
        return mat

    # 对离散变量 v 加噪，得到第 t 步的扰动结果
    def add_noise(self, v, time_step, batch):
        """
        v is the type at time 0
        """
        # 把类别编号 v 转成 log one-hot 表示
        log_node_v0 = index_to_log_onehot(v, self.num_classes)
        # 根据前向扩散分布 q(vt|v0) 从中采样得到第 t 步的类别, 得到: 采样得到的类别编号 + 对应的 log one-hot 表示
        v_perturbed, log_node_vt = self.q_vt_sample(log_node_v0, time_step, batch)
        # 把采样出来的类别编号再转成普通 one-hot
        v_perturbed = F.one_hot(v_perturbed, self.num_classes).float()
        # 返回: 扰动后的类别 one-hot 表示 + 对应的 log one-hot 表示 + 原始类别的 log one-hot 表示
        return v_perturbed, log_node_vt, log_node_v0
    
    # 把类别编号转成 one-hot 浮点张量
    def onehot_encode(self, v):
        return F.one_hot(v, self.num_classes).float()

    # 根据前向扩散分布 q(vt|v0) 从中采样得到第 t 步的类别
    def q_vt_sample(self, log_v0, t, batch):
        # 先计算 q(vt|v0) 的 log 概率分布
        log_q_vt_v0 = self.q_vt_pred(log_v0, t, batch)
        # 根据这个类别分布进行采样，得到具体的类别编号
        sample_class = log_sample_categorical(log_q_vt_v0)
        # 把采样得到的类别编号再转成 log one-hot
        log_sample = index_to_log_onehot(sample_class, self.num_classes)
        # 返回: 采样得到的类别编号 + 对应的 log one-hot 表示
        return sample_class, log_sample

    def q_vt_pred(self, log_v0, t, batch):
        # 从累计转移矩阵 self.q_mats 中，按时间步 t 取出对应的矩阵
        qt_mat = extract(self.q_mats, t, batch, ndim=1)
        """
        把 log_v0 从 log one-hot 变回普通 one-hot / 概率形式
        然后和转移矩阵 qt_mat 做矩阵乘法 v0·Qt, 得到 q(vt|v0) 的 log 概率分布
        如果 v0 是 one-hot, 比如类别 2, 那么效果就是: 直接取 Q_t 的第 2 行
        """
        q_vt = torch.einsum('...i,...ij->...j', log_v0.exp(), qt_mat)
        # 把普通概率转回 log 概率
        return torch.log(q_vt + self.eps).clamp_min(-32.)

    """
    计算真实后验 q(vt-1|vt,v0)
    q(vt-1 | vt, v0) = q(vt | vt-1, v0) * q(vt-1 | v0) / q(vt | v0)
                     = q(vt | vt-1) * q(vt-1 | v0) / q(vt | v0)
                     ∝ q(vt | vt-1) * q(vt-1 | v0)
        q(vt | v0) 对 vt-1 来说只是归一化常数，可以忽略
    """
    def q_v_posterior(self, log_v0, log_vt, t, batch, v0_prob):
        t_minus_1 = t - 1
        # 如果 t-1 < 0, 就强制设为 0, 因为 t=0 时, q(v-1|v0) 没有意义
        t_minus_1 = torch.where(t_minus_1 < 0, torch.zeros_like(t_minus_1), t_minus_1)  # Remove negative values, will not be used anyway for final decoder
        # 取出第 t 步的一步转移矩阵的转置
        fact1 = extract(self.transpopse_q_onestep_mats, t, batch, ndim=1)
        # 计算 q(vt | vt-1) 对后验中每个候选的 vt-1 来说的贡献
        fact1 = torch.einsum('bj,bjk->bk', torch.exp(log_vt), fact1)  # (batch, N)
        
        # 如果 v0_prob=False, 表示 log_v0 是由类别编号直接转来的 log one-hot, 也就是原始类别是确定的
        if not v0_prob:  # log_v0 is directly transformed to onehot
            # 取出到 t-1 步的累计转移矩阵 q(vt-1|v0)
            fact2 = extract(self.q_mats, t_minus_1, batch, ndim=1)
            # 从 log_v0 里取出原始类别编号
            class_v0 = log_v0.argmax(dim=-1)
            # 在累计转移矩阵中，选出原始类别 v0 对应的那一行, 得到 q(vt-1 | v0)
            fact2 = fact2[torch.arange(len(class_v0)), class_v0]
        else:  # log_v0 contains the probability information
            """
            如果 v0_prob=True, 说明 log_v0 不是 one-hot, 而是一个分布
            那就不能只取某一行，而是要做 p(v0)·Qt-1
            即根据原始分布加权求出: q(vt-1 | v0)
            """
            fact2 = extract(self.q_mats, t_minus_1, batch, ndim=1)  # (batch, N, N)
            fact2 = torch.einsum('bj,bjk->bk', torch.exp(log_v0), fact2)  # (batch, N)
        # 获取维度数
        ndim = log_v0.ndim
        # 把图级时间步 t 扩展到和节点/边数据的维度匹配
        if ndim == 2:
            t_expand = t[batch].unsqueeze(-1)
        elif ndim == 3:
            t_expand = t[batch].unsqueeze(-1).unsqueeze(-1)
        else:
            raise NotImplementedError('ndim not supported')
        
        # 把 fact1 和 fact2 加起来, 得到 q(vt-1 | vt, v0) 的 log 概率分布
        out = torch.log(fact1 + self.eps).clamp_min(-32.) + torch.log(fact2 + self.eps).clamp_min(-32.)
        # 对后验进行归一化
        out = out - torch.logsumexp(out, dim=-1, keepdim=True)
        # 当 t=0 时, q(v-1|v0) 没有意义，此时直接把它替换成 log_v0, 也就是说，在 t=0 时，认为前一步就是原始类别本身
        out_t0 = log_v0
        # 如果当前时间步是 0，就用 log_v0 替代上面算出来的值
        out = torch.where(t_expand == 0, out_t0, out)
        # 返回真实后验分布的 log 概率
        return out

    # 计算离散变量在第 t 步的训练损失
    def compute_v_Lt(self, log_v_post_true, log_v_post_pred, log_v0, t, batch):
        # 计算真实后验和模型预测后验之间的 KL 散度 KL(q(vt-1|vt,v0) || p(vt-1|vt,v0))
        kl_v = categorical_kl(log_v_post_true, log_v_post_pred)
        # 计算 decoder 的负对数似然 −log pθ​(v0|v1​), 在 t=0 这一步，不再用 KL，而是直接让模型尽量预测出原始类别 v0
        decoder_nll_v = - log_categorical(log_v0, log_v_post_pred)
        # 获取维度数
        ndim = log_v_post_true.ndim
        # 构造一个 mask, 表示每个节点是否属于 t=0 的样本
        if ndim == 2:
            mask = (t == 0).float()[batch]
        elif ndim == 3:
            mask = (t == 0).float()[batch].unsqueeze(-1)
        else:
            raise NotImplementedError('ndim not supported')
        # 当 t=0 时，用 decoder_nll_v; 当 t>0 时，用 kl_v
        loss_v = mask * decoder_nll_v + (1 - mask) * kl_v
        # 返回这个时间步的损失
        return loss_v
        
    # 生成采样时的初始离散状态
    def sample_init(self, n):
        # 先把 init_prob 转成 log 概率
        init_log_atom_vt = torch.log(
            torch.from_numpy(self.init_prob)+self.eps).clamp_min(-32.).to(self.q_mats.device)
        # 把这一个类别分布复制 n 份，得到形状 (n, K), 表示要采样 n 个初始类别
        init_log_atom_vt = init_log_atom_vt.unsqueeze(0).repeat(n, 1)
        # 根据这个类别分布进行采样，得到具体的类别编号
        init_types = log_sample_categorical(init_log_atom_vt)
        # 把采样得到的类别编号再转成 one-hot
        init_onehot = self.onehot_encode(init_types)
        # 把采样出来的类别编号转成 log one-hot
        log_vt = index_to_log_onehot(init_types, self.num_classes)
        # 返回初始类别编号、初始类别 one-hot 表示和初始类别 log one-hot 表示
        return init_types, init_onehot, log_vt
"""
num_classes = 4
init_prob = 'tomask'
最后一个类别 3 是 mask 类

[0.001, 0.001, 0.001, 0.001]
[0.001, 0.001, 0.001, 1.0]
[0.000997, 0.000997, 0.000997, 0.997009]
扩散过程会逐渐把原来的类别“腐蚀”成 mask 类

_get_transition_mat(t)
    先把 init_prob 复制成 4 维矩阵
        不管你当前是哪一类
        一旦走“噪声重采样”
        都会按照这个分布去跳转
    乘上 beta_t = 0.2
    构造保留原类别的对角矩阵
    两部分相加
    Qt=[
        [0.800199, 0.000199, 0.000199, 0.199402],
        [0.000199, 0.800199, 0.000199, 0.199402],
        [0.000199, 0.000199, 0.800199, 0.199402],
        [0.000199, 0.000199, 0.000199, 0.999402]
    ]
    矩阵的每一行表示: “当前是某个类别时，下一步变成各类别的概率”
    如果当前类别是 0, 下一步: 
        变成 0 的概率: 0.800199
        变成 1 的概率: 0.000199
        变成 2 的概率: 0.000199
        变成 3(mask) 的概率: 0.199402
    你会发现: 最主要的噪声方向是流向 mask 类
    所有状态都会逐渐被吸收到 mask 类里，而且一旦进了 mask, 几乎出不来

为什么多走几步后会越来越像 mask
    因为每一步都会重复这个机制: 
        一部分保留原类别
        一部分被拉向 mask
    所以随着时间步增加: 
        普通类别概率会不断流失
        mask 类概率会不断积累
    最后会越来越接近: [0,0,0,1], 也就是“全 mask”


"""