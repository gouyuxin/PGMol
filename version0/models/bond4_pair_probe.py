"""bond4：在相互作用 pair 上做 IterProbe 式历史探测。

ProbeMatch 的 learned query 按实体 token 选 refinement 深度。
这里每个 pair 是一个 token，历史是图/超图每一层的 pair 状态。
res_gate 零起步：开训等于覆盖写（和 bond1/2 一样），探针慢慢打开。
不引入 1D 卷积 / Informer。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.bond1_pcim_interaction import Bond1HypergraphGNN
from models.common import build_pair_edges_from_graphpep
from models.interaction_heads import PairPairGraphPepGNN, compose_graphpep_pair_edge_attr


class PairRMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        scale = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * scale * self.weight


class PairLearnedProbeAggregator(nn.Module):
    """每个 pair 用同一个 learned query 在历史深度上做注意力。"""

    def __init__(self, d_model, n_heads=4):
        super().__init__()
        d_model = int(d_model)
        n_heads = int(n_heads)
        if d_model % n_heads != 0:
            raise ValueError(f'd_model={d_model} must be divisible by n_heads={n_heads}')
        self.d_model = d_model
        self.n_heads = n_heads
        self.scale = (d_model // n_heads) ** -0.5
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.res_gate = nn.Parameter(torch.zeros(1))
        self.attn_dropout = nn.Dropout(0.1)
        self.w_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.01)
        self.norm_key = PairRMSNorm(d_model)

    def forward(self, x_current, history_pool):
        if x_current.numel() == 0:
            return x_current
        all_states = torch.stack(history_pool, dim=1)
        n_pair, n_step, _ = all_states.shape
        q = self.w_query.expand(n_pair, -1, -1)
        k = self.k_proj(self.norm_key(all_states))
        v = self.v_proj(all_states)
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        out = torch.matmul(self.attn_dropout(attn), v).squeeze(1)
        out = self.o_proj(out)
        return x_current + self.res_gate * out


def _run_one_pair_gnn_layer(gnn, h, edge_index, edge_attr, layer_i, edge_h=None):
    """复用 InteractionMessageGNN 的一层，不改 interaction_heads.py。"""
    conv, norm = gnn.convs[layer_i], gnn.norms[layer_i]
    if gnn.backbone == 'gine':
        h_res = h
        h = conv(h, edge_index, edge_attr)
        h = norm(h)
        h = F.relu(h)
        return h + h_res
    if gnn.backbone == 'resgated':
        return norm(gnn.dropout(conv(h, edge_index, edge_h)))
    h_res = h
    h = conv(h, edge_index, edge_h)
    h = norm(h)
    h = F.elu(h)
    return gnn.dropout(h) + h_res


class Bond4ProbedPairGNN(nn.Module):
    """GraphPep 每层之后用探针混历史，再进入下一层。"""

    def __init__(self, inner: PairPairGraphPepGNN, d_model, n_heads=4):
        super().__init__()
        self.inner = inner
        n_layers = int(inner.gnn.num_layers)
        self.interaction_gnn_pair_probe = nn.ModuleList(
            [PairLearnedProbeAggregator(d_model, n_heads) for _ in range(n_layers)]
        )

    @property
    def hidden_dim(self):
        return self.inner.hidden_dim

    def forward(self, x_pair, left_idx, right_idx, posi, posj):
        inner = self.inner
        if x_pair.size(0) == 0:
            return x_pair.new_zeros(0, inner.hidden_dim)
        edge_index, edge_angle, edge_dis = build_pair_edges_from_graphpep(
            atomi=left_idx, atomj=right_idx, posi=posi, posj=posj,
            include_pocket_edges=inner.include_pocket_edges,
        )
        if edge_index.numel() == 0:
            edge_index = left_idx.new_zeros(2, 0)
            edge_attr = x_pair.new_zeros(0, inner.rbf_dim + inner.num_angle_bin)
        else:
            edge_attr = compose_graphpep_pair_edge_attr(
                edge_angle, edge_dis,
                num_angle_bin=inner.num_angle_bin,
                rbf_dim=inner.rbf_dim,
            )
        gnn = inner.gnn
        h = gnn.input_proj(x_pair)
        history = [h]
        edge_h = None
        if gnn.backbone in ('resgated', 'gat') and gnn.edge_lin is not None:
            edge_h = gnn.edge_lin(edge_attr)
        for i, probe in enumerate(self.interaction_gnn_pair_probe):
            delta = _run_one_pair_gnn_layer(gnn, h, edge_index, edge_attr, i, edge_h)
            history.append(delta)
            h = probe(delta, history)
        if gnn.use_jk and gnn.jk is not None and len(history) > 2:
            from models.jumping_knowledge import maybe_apply_jk
            return maybe_apply_jk(gnn.jk, history[1:], enabled=True)
        return h


class Bond4ProbedHypergraphGNN(nn.Module):
    """超图每一层 Conv 之后同样做 pair 历史探测。"""

    def __init__(self, inner: Bond1HypergraphGNN, d_model, n_heads=4):
        super().__init__()
        self.inner = inner
        n_layers = len(inner.convs)
        self.interaction_gnn_pair_probe = nn.ModuleList(
            [PairLearnedProbeAggregator(d_model, n_heads) for _ in range(n_layers)]
        )

    def forward(self, x, hyperedge_index, hyperedge_weight=None):
        inner = self.inner
        if x.numel() == 0:
            return x
        h = inner.input_proj(x)
        if hyperedge_index.numel() == 0:
            return h
        weight = None
        if hyperedge_weight is not None:
            weight = hyperedge_weight.to(dtype=h.dtype, device=h.device)
        history = [h]
        for conv, norm, probe in zip(inner.convs, inner.norms, self.interaction_gnn_pair_probe):
            h_res = h
            try:
                if weight is not None:
                    delta = conv(h, hyperedge_index, hyperedge_weight=weight)
                else:
                    delta = conv(h, hyperedge_index)
            except TypeError:
                delta = conv(h, hyperedge_index)
            delta = inner.dropout(F.relu(norm(delta))) + h_res
            history.append(delta)
            h = probe(delta, history)
        return h
