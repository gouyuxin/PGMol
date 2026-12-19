"""方案 B：稀疏蛋白–配体交叉注意力（用法 2：h_pair 拼进 K/V）。

- SparsePLCrossAttn：标准多头（无 local/global）
- SparsePLCrossAttnMixed：头对半拆成 global / local（对齐 bond_plus）
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch_scatter import scatter_softmax, scatter_sum

from models.common import MLP


def rbf_embed(d, D_min=0.0, D_max=6.0, D_count=16):
    d = d.unsqueeze(-1)
    D_mu = torch.linspace(D_min, D_max, D_count, device=d.device, dtype=d.dtype).view(1, -1)
    D_sigma = (D_max - D_min) / max(D_count, 1)
    return torch.exp(-((d - D_mu) / D_sigma) ** 2)


class SparsePLCrossAttn(nn.Module):
    """配体↔口袋稀疏交叉注意力。

    边 (lig_i, prot_j) 上：
      edge_feat = [RBF(d) ‖ h_pair]
      k,v = MLP([edge_feat ‖ h_dst ‖ h_src])
      q = MLP(h_dst)
      α = softmax_dst(q·k/√d)；Δh = Σ α v
    双向各算一次（共享投影），写回两端原子。
    """

    def __init__(
        self,
        hidden_dim,
        n_heads=8,
        pair_dim=None,
        rbf_dim=16,
        cutoff=6.0,
        act_fn='relu',
        norm=True,
        update_x=False,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_heads = int(n_heads)
        assert self.hidden_dim % self.n_heads == 0, 'hidden_dim must be divisible by n_heads'
        self.head_dim = self.hidden_dim // self.n_heads
        self.pair_dim = int(pair_dim if pair_dim is not None else hidden_dim)
        self.rbf_dim = int(rbf_dim)
        self.cutoff = float(cutoff)
        self.update_x = bool(update_x)

        edge_dim = self.rbf_dim + self.pair_dim
        kv_in = edge_dim + self.hidden_dim * 2
        self.xk = MLP(kv_in, self.hidden_dim, self.hidden_dim, norm=norm, act_fn=act_fn)
        self.xv = MLP(kv_in, self.hidden_dim, self.hidden_dim, norm=norm, act_fn=act_fn)
        self.xq = MLP(self.hidden_dim, self.hidden_dim, self.hidden_dim, norm=norm, act_fn=act_fn)
        self.out = nn.Linear(self.hidden_dim, self.hidden_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # 可学习门控，零初始化 → 初期恒等
        self.gate = nn.Parameter(torch.zeros(1))

        if self.update_x:
            self.xv_coord = MLP(kv_in, self.n_heads, self.hidden_dim, norm=norm, act_fn=act_fn)
            self.coord_gate = nn.Parameter(torch.zeros(1))
        else:
            self.xv_coord = None
            self.coord_gate = None

    def _edge_feat(self, dist, h_pair):
        rbf = rbf_embed(dist, D_min=0.0, D_max=self.cutoff, D_count=self.rbf_dim)
        if h_pair is None:
            h_pair = dist.new_zeros(dist.size(0), self.pair_dim)
        elif h_pair.size(-1) != self.pair_dim:
            raise ValueError(
                f'h_pair dim {h_pair.size(-1)} != pair_dim {self.pair_dim}')
        return torch.cat([rbf, h_pair], dim=-1)

    def _directed_update(self, h_dst, h_src, dst_idx, src_idx, dist, h_pair, rel_x=None):
        """单向：消息聚合到 dst 节点。"""
        n_dst = h_dst.size(0)
        if dst_idx.numel() == 0:
            d_h = h_dst.new_zeros(n_dst, self.hidden_dim)
            d_x = None if rel_x is None else h_dst.new_zeros(n_dst, 3)
            return d_h, d_x

        edge_feat = self._edge_feat(dist, h_pair)
        hi, hj = h_dst[dst_idx], h_src[src_idx]
        kv_in = torch.cat([edge_feat, hi, hj], dim=-1)
        k = self.xk(kv_in).view(-1, self.n_heads, self.head_dim)
        v = self.xv(kv_in).view(-1, self.n_heads, self.head_dim)
        q = self.xq(h_dst).view(-1, self.n_heads, self.head_dim)
        score = (q[dst_idx] * k).sum(-1) / math.sqrt(self.head_dim)
        alpha = scatter_softmax(score, dst_idx, dim=0, dim_size=n_dst)
        m = alpha.unsqueeze(-1) * v
        out = scatter_sum(m, dst_idx, dim=0, dim_size=n_dst).reshape(n_dst, self.hidden_dim)
        d_h = self.out(out)

        d_x = None
        if rel_x is not None and self.xv_coord is not None:
            v_x = self.xv_coord(kv_in)  # [E, H]
            m_x = alpha.unsqueeze(-1) * v_x.unsqueeze(-1) * rel_x.unsqueeze(1)  # [E,H,3]
            d_x = scatter_sum(m_x, dst_idx, dim=0, dim_size=n_dst).mean(1)  # [N,3]
        return d_h, d_x

    def forward(self, lig_h, prot_h, lig_pos, prot_pos, lig_idx, prot_idx, h_pair, dist=None):
        """
        lig_idx / prot_idx / h_pair: 稀疏 PL 边（可含残基展开边）
        Returns: new_lig_h, new_prot_h, new_lig_pos (or None), new_prot_pos (or None)
        """
        if lig_idx is None or lig_idx.numel() == 0:
            return lig_h, prot_h, lig_pos, prot_pos

        if dist is None:
            dist = torch.norm(lig_pos[lig_idx] - prot_pos[prot_idx], p=2, dim=-1)

        g = torch.sigmoid(self.gate)

        # → ligand
        d_lig, d_lig_x = self._directed_update(
            lig_h, prot_h, lig_idx, prot_idx, dist, h_pair,
            rel_x=(lig_pos[lig_idx] - prot_pos[prot_idx]) if self.update_x else None,
        )
        # → protein（共享 h_pair）
        d_prot, d_prot_x = self._directed_update(
            prot_h, lig_h, prot_idx, lig_idx, dist, h_pair,
            rel_x=(prot_pos[prot_idx] - lig_pos[lig_idx]) if self.update_x else None,
        )

        new_lig_h = lig_h + g * d_lig
        new_prot_h = prot_h + g * d_prot
        new_lig_pos, new_prot_pos = lig_pos, prot_pos
        if self.update_x and d_lig_x is not None:
            cg = torch.sigmoid(self.coord_gate)
            new_lig_pos = lig_pos + cg * d_lig_x
            # 口袋坐标默认不动
            new_prot_pos = prot_pos
        return new_lig_h, new_prot_h, new_lig_pos, new_prot_pos


class SparsePLCrossAttnMixed(SparsePLCrossAttn):
    """SparsePLCrossAttn + local/global 头（对齐 uni_transformer_bond_plus）。

    - 前半 heads = global：标准 q·k/√d，可选 + MLP(h_pair) bias
    - 后半 heads = local：score *= exp(-d / τ)，强调近接触
    n_heads 须为偶数。
    """

    def __init__(
        self,
        hidden_dim,
        n_heads=8,
        pair_dim=None,
        rbf_dim=16,
        cutoff=6.0,
        act_fn='relu',
        norm=True,
        update_x=False,
        tau=10.0,
        learnable_tau=False,
        use_pair_score_bias=True,
    ):
        super().__init__(
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            pair_dim=pair_dim,
            rbf_dim=rbf_dim,
            cutoff=cutoff,
            act_fn=act_fn,
            norm=norm,
            update_x=update_x,
        )
        if self.n_heads < 2 or (self.n_heads % 2) != 0:
            raise ValueError(
                f'SparsePLCrossAttnMixed requires even n_heads>=2, got {self.n_heads}')
        self.n_global = self.n_heads // 2
        self.n_local = self.n_heads - self.n_global
        self.use_pair_score_bias = bool(use_pair_score_bias)
        if learnable_tau:
            # softplus(raw) 初值 ≈ tau
            raw = math.log(math.exp(max(float(tau), 1e-3)) - 1.0)
            self._tau_raw = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
            self.register_buffer('_tau_const', torch.tensor(float(tau)))
        else:
            self._tau_raw = None
            self.register_buffer('_tau_const', torch.tensor(float(tau)))

        if self.use_pair_score_bias:
            self.pair_score_bias = nn.Linear(self.pair_dim, self.n_global)
            nn.init.zeros_(self.pair_score_bias.weight)
            nn.init.zeros_(self.pair_score_bias.bias)
        else:
            self.pair_score_bias = None

    @property
    def tau(self):
        if self._tau_raw is not None:
            return torch.nn.functional.softplus(self._tau_raw).clamp_min(1e-3)
        return self._tau_const

    def _directed_update(self, h_dst, h_src, dst_idx, src_idx, dist, h_pair, rel_x=None):
        n_dst = h_dst.size(0)
        if dst_idx.numel() == 0:
            d_h = h_dst.new_zeros(n_dst, self.hidden_dim)
            d_x = None if rel_x is None else h_dst.new_zeros(n_dst, 3)
            return d_h, d_x

        edge_feat = self._edge_feat(dist, h_pair)
        hi, hj = h_dst[dst_idx], h_src[src_idx]
        kv_in = torch.cat([edge_feat, hi, hj], dim=-1)
        k = self.xk(kv_in).view(-1, self.n_heads, self.head_dim)
        v = self.xv(kv_in).view(-1, self.n_heads, self.head_dim)
        q = self.xq(h_dst).view(-1, self.n_heads, self.head_dim)
        scale = math.sqrt(self.head_dim)
        score = (q[dst_idx] * k).sum(-1) / scale  # [E, H]

        ng = self.n_global
        score_g = score[:, :ng]
        score_l = score[:, ng:]
        if self.use_pair_score_bias and self.pair_score_bias is not None and h_pair is not None:
            score_g = score_g + self.pair_score_bias(h_pair)

        tau = self.tau
        if not torch.is_tensor(tau):
            tau = dist.new_tensor(float(tau))
        dist_factor = torch.exp(-dist / tau).unsqueeze(-1)  # [E,1]
        score_l = score_l * dist_factor

        alpha_g = scatter_softmax(score_g, dst_idx, dim=0, dim_size=n_dst)
        alpha_l = scatter_softmax(score_l, dst_idx, dim=0, dim_size=n_dst)
        alpha = torch.cat([alpha_g, alpha_l], dim=-1)  # [E, H]

        m = alpha.unsqueeze(-1) * v
        out = scatter_sum(m, dst_idx, dim=0, dim_size=n_dst).reshape(n_dst, self.hidden_dim)
        d_h = self.out(out)

        d_x = None
        if rel_x is not None and self.xv_coord is not None:
            v_x = self.xv_coord(kv_in)
            m_x = alpha.unsqueeze(-1) * v_x.unsqueeze(-1) * rel_x.unsqueeze(1)
            d_x = scatter_sum(m_x, dst_idx, dim=0, dim_size=n_dst).mean(1)
        return d_h, d_x
