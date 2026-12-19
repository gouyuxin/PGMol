"""Pair-as-node 相互作用图：候选 (配体原子, 口袋原子) 作为计算单元。

相对 BindDM / MSIDiff 的 hard top-k 原子选择：
  - 节点是 6Å 内的 protein–ligand pair，不是原子子集
  - pair–pair 耦合用共享原子的 scatter 聚合，避免 clique 边爆炸
  - 相互作用概率作回传权重；配体坐标用不变标量 × 单位向量保持 SE(3)

两套推理：
  use_slot=False : Atom → Pair → (共享原子 MP) → Atom
  use_slot=True  : Atom → Pair → Slot Attention → Pair → Atom
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch_scatter import scatter_softmax, scatter_sum

from models.common import MLP, build_atom_pair_nodes
from models.interaction_cross_attn import rbf_embed


def _zero_linear(in_dim, out_dim):
    lin = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


def _extract_pl(h, x, mask_ligand, batch):
    lig = mask_ligand.bool()
    lig_idx = lig.nonzero(as_tuple=False).view(-1)
    prot_idx = (~lig).nonzero(as_tuple=False).view(-1)
    return lig_idx, prot_idx


def _others_mean(h_pair, index, n_nodes):
    """同一原子上其它 pair 的均值；孤立 pair 返回 0。O(N_pair)，不物化 clique。"""
    if h_pair.numel() == 0:
        return h_pair
    ones = h_pair.new_ones(h_pair.size(0), 1)
    cnt = scatter_sum(ones, index, dim=0, dim_size=n_nodes)
    tot = scatter_sum(h_pair, index, dim=0, dim_size=n_nodes)
    cnt_i = cnt[index]
    others = (tot[index] - h_pair) / (cnt_i - 1).clamp(min=1.0)
    return torch.where(cnt_i > 1, others, torch.zeros_like(others))


class _ShareRelMP(nn.Module):
    """一种共享关系的 pair–pair MP（自有 MLP / 输出投影 / LayerNorm）。"""

    def __init__(self, hidden_dim, drop_rate=0.0):
        super().__init__()
        self.mlp = MLP(hidden_dim * 2, hidden_dim, hidden_dim, num_layer=2)
        self.out = _zero_linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()

    def delta(self, h_pair, share_index, n_nodes):
        if h_pair.size(0) == 0:
            return h_pair
        others = _others_mean(h_pair, share_index, n_nodes)
        msg = self.mlp(torch.cat([h_pair, others], dim=-1))
        return self.drop(self.out(msg))

    def forward(self, h_pair, share_index, n_nodes):
        if h_pair.size(0) == 0:
            return h_pair
        return self.norm(h_pair + self.delta(h_pair, share_index, n_nodes))


class SharedAtomPairMP(nn.Module):
    """关系化 pair–pair MP：ligand-share 与 protein-share 完全独立参数。

    - ligand-share  (same ligand atom)：不同口袋原子竞争/协同同一个配体原子
    - protein-share (same protein atom)：同一个口袋原子作用到不同配体原子
    - parallel=False（默认）：串联 h' = f_P(f_L(h))
    - parallel=True：h ← LN(h + Δ_lig(h) + Δ_prot(h))
    """

    def __init__(self, hidden_dim, drop_rate=0.0, parallel=False):
        super().__init__()
        self.parallel = bool(parallel)
        self.lig_share = _ShareRelMP(hidden_dim, drop_rate=drop_rate)
        self.prot_share = _ShareRelMP(hidden_dim, drop_rate=drop_rate)
        self.fuse_norm = nn.LayerNorm(hidden_dim) if self.parallel else None

    def forward(self, h_pair, atomi, atomj, n_lig, n_prot):
        if h_pair.size(0) == 0:
            return h_pair
        if self.parallel:
            d_lig = self.lig_share.delta(h_pair, atomi, n_lig)
            d_prot = self.prot_share.delta(h_pair, atomj, n_prot)
            return self.fuse_norm(h_pair + d_lig + d_prot)
        h_pair = self.lig_share(h_pair, atomi, n_lig)
        h_pair = self.prot_share(h_pair, atomj, n_prot)
        return h_pair


def _share_clique_edges(share_index):
    """同一共享原子上的 pair 两两连边（排除自环）。返回 [2, E]。"""
    n_pair = share_index.numel()
    if n_pair <= 1:
        return share_index.new_zeros(2, 0)
    counts = torch.bincount(share_index)
    if counts.numel() == 0 or int(counts.max().item()) <= 1:
        return share_index.new_zeros(2, 0)
    if n_pair <= 4096:
        idx = torch.arange(n_pair, device=share_index.device)
        src, dst = torch.where(
            (share_index.unsqueeze(1) == share_index.unsqueeze(0))
            & (idx.unsqueeze(1) != idx.unsqueeze(0))
        )
        return torch.stack([src, dst], dim=0)
    hot = (counts > 1).nonzero(as_tuple=False).view(-1)
    srcs, dsts = [], []
    for atom in hot.tolist():
        members = (share_index == atom).nonzero(as_tuple=False).view(-1)
        deg = members.numel()
        src = members.repeat_interleave(deg)
        dst = members.repeat(deg)
        keep = src != dst
        srcs.append(src[keep])
        dsts.append(dst[keep])
    return torch.stack([torch.cat(srcs), torch.cat(dsts)], dim=0)


class _ShareRelAttn(nn.Module):
    """同一共享原子上的 pair–pair attention，排除自己；只返回增量 Δ。

    a_ik = softmax_{k≠i} (q(h_i)^T k(h_k) / √H)
    Δ_i  = W_out Σ_k a_ik v(h_k)
    孤立 pair / 无边时 Δ=0。输出投影零起步。
    """

    def __init__(self, hidden_dim, drop_rate=0.0):
        super().__init__()
        self.scale = 1.0 / math.sqrt(float(hidden_dim))
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.to_q = nn.Linear(hidden_dim, hidden_dim)
        self.to_k = nn.Linear(hidden_dim, hidden_dim)
        self.to_v = nn.Linear(hidden_dim, hidden_dim)
        self.out = _zero_linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity()

    def forward(self, h_pair, share_index, n_nodes):
        if h_pair.size(0) == 0:
            return h_pair
        edge_index = _share_clique_edges(share_index)
        if edge_index.numel() == 0:
            return h_pair.new_zeros(h_pair.shape)
        src, dst = edge_index
        q = self.to_q(self.norm_q(h_pair))
        kv = self.norm_kv(h_pair)
        k = self.to_k(kv)
        v = self.to_v(kv)
        logits = (q[dst] * k[src]).sum(-1) * self.scale
        alpha = scatter_softmax(logits, dst, dim=0)
        msg = scatter_sum(
            alpha.unsqueeze(-1) * v[src], dst, dim=0, dim_size=h_pair.size(0),
        )
        return self.drop(self.out(msg))


class SharedAtomPairAttn(nn.Module):
    """pair3：ligand-share / protein-share 并行，避免串联 order bias。

    两套 attention 都读同一份 h，再残差相加：
      h ← LN(h + Δ_lig + Δ_prot)
    """

    def __init__(self, hidden_dim, drop_rate=0.0):
        super().__init__()
        self.lig_share = _ShareRelAttn(hidden_dim, drop_rate=drop_rate)
        self.prot_share = _ShareRelAttn(hidden_dim, drop_rate=drop_rate)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h_pair, atomi, atomj, n_lig, n_prot):
        if h_pair.size(0) == 0:
            return h_pair
        d_lig = self.lig_share(h_pair, atomi, n_lig)
        d_prot = self.prot_share(h_pair, atomj, n_prot)
        return self.norm(h_pair + d_lig + d_prot)


class InteractionSlotAttention(nn.Module):
    """在 invariant pair 特征上做 Slot Attention，得到 motif slots 与 pair–slot 分配。

    方向信息不进入 slot，避免破坏 SE(3)。
    """

    def __init__(self, hidden_dim, num_slots=8, num_iters=3, drop_rate=0.0):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_slots = int(num_slots)
        self.num_iters = int(num_iters)
        self.scale = 1.0 / math.sqrt(self.hidden_dim)

        self.slot_mu = nn.Parameter(torch.randn(1, self.num_slots, hidden_dim) * 0.02)
        self.slot_log_sigma = nn.Parameter(torch.zeros(1, self.num_slots, hidden_dim) - 2.0)

        self.norm_in = nn.LayerNorm(hidden_dim)
        self.norm_slot = nn.LayerNorm(hidden_dim)
        self.norm_mlp = nn.LayerNorm(hidden_dim)
        self.to_q = nn.Linear(hidden_dim, hidden_dim)
        self.to_k = nn.Linear(hidden_dim, hidden_dim)
        self.to_v = nn.Linear(hidden_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(drop_rate) if drop_rate > 0 else nn.Identity(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.exist_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.constant_(self.exist_head[-1].bias, 1.0)
        self.slot_to_pair = _zero_linear(hidden_dim, hidden_dim)

    def _init_slots(self, num_graphs, device, dtype):
        mu = self.slot_mu.to(device=device, dtype=dtype).expand(num_graphs, -1, -1)
        sigma = self.slot_log_sigma.to(device=device, dtype=dtype).exp().expand(num_graphs, -1, -1)
        if self.training:
            return mu + sigma * torch.randn_like(mu)
        return mu

    def forward(self, h_pair, pair_batch, num_graphs):
        """
        Returns:
            h_pair_out: [N_pair, H]
            slots: [B, K, H]
            assign: [N_pair, K]  softmax over slots
            exist: [B, K]
        """
        n_pair, dim = h_pair.shape
        device, dtype = h_pair.device, h_pair.dtype
        slots = self._init_slots(num_graphs, device, dtype)
        empty_assign = h_pair.new_zeros(n_pair, self.num_slots)
        empty_exist = slots.new_ones(num_graphs, self.num_slots)
        if n_pair == 0 or num_graphs == 0:
            return h_pair, slots, empty_assign, empty_exist

        inp = self.norm_in(h_pair)
        k = self.to_k(inp)
        v = self.to_v(inp)

        assign = empty_assign
        for _ in range(self.num_iters):
            q = self.to_q(self.norm_slot(slots))
            q_pair = q[pair_batch]
            logits = (q_pair * k.unsqueeze(1)).sum(-1) * self.scale
            assign = torch.softmax(logits, dim=-1)
            denom = scatter_sum(assign, pair_batch, dim=0, dim_size=num_graphs).clamp_min(1e-8)
            attn = assign / denom[pair_batch]
            updates = scatter_sum(
                attn.unsqueeze(-1) * v.unsqueeze(1),
                pair_batch, dim=0, dim_size=num_graphs,
            )
            bk = num_graphs * self.num_slots
            slots = self.gru(updates.reshape(bk, dim), slots.reshape(bk, dim)).view(
                num_graphs, self.num_slots, dim)
            slots = slots + self.mlp(self.norm_mlp(slots))

        exist = torch.sigmoid(self.exist_head(slots)).squeeze(-1)
        slots_use = slots * exist.unsqueeze(-1)
        delta = (assign.unsqueeze(-1) * self.slot_to_pair(slots_use)[pair_batch]).sum(1)
        return h_pair + delta, slots_use, assign, exist


class PairToAtomReadout(nn.Module):
    """pair → atom：interaction weight 作 gate，atom query 作 attention。"""

    def __init__(self, hidden_dim, update_x=True):
        super().__init__()
        self.update_x = bool(update_x)
        self.w_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q_atom = MLP(hidden_dim, hidden_dim, hidden_dim, num_layer=2)
        self.k_pair = MLP(hidden_dim, hidden_dim, hidden_dim, num_layer=2)
        self.v_pair = MLP(hidden_dim, hidden_dim, hidden_dim, num_layer=2)
        self.to_h = _zero_linear(hidden_dim, hidden_dim)
        if self.update_x:
            self.to_force = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                _zero_linear(hidden_dim, 1),
            )
        else:
            self.to_force = None

    def _aggregate(self, h_atom, h_pair, w, atom_idx, n_atoms):
        if h_pair.size(0) == 0:
            return h_atom.new_zeros(n_atoms, h_atom.size(-1)), w
        q = self.q_atom(h_atom)[atom_idx]
        k = self.k_pair(h_pair)
        logits = (q * k).sum(-1, keepdim=True) / math.sqrt(h_pair.size(-1))
        alpha = scatter_softmax(logits.squeeze(-1), atom_idx, dim=0).unsqueeze(-1)
        gate = (alpha * w).clamp_min(0.0)
        gate_sum = scatter_sum(gate, atom_idx, dim=0, dim_size=n_atoms).clamp_min(1e-8)
        gate = gate / gate_sum[atom_idx]
        msg = scatter_sum(gate * self.v_pair(h_pair), atom_idx, dim=0, dim_size=n_atoms)
        return msg, w

    def forward(
        self, h, x, h_pair, w, ctx_lig, ctx_prot, rel_unit, mask_ligand,
        update_protein=False,
    ):
        n_nodes = h.size(0)
        if h_pair.size(0) == 0:
            return h, x, w

        lig = mask_ligand.bool()
        n_lig = int(lig.sum().item())
        lig_local = torch.zeros(n_nodes, dtype=torch.long, device=h.device)
        lig_local[lig] = torch.arange(n_lig, device=h.device)
        atomi_local = lig_local[ctx_lig]
        h_lig = h[lig]
        msg_l, _ = self._aggregate(h_lig, h_pair, w, atomi_local, n_lig)
        dh = h.new_zeros(n_nodes, h.size(-1))
        dh[lig] = self.to_h(msg_l)

        if update_protein:
            prot = ~lig
            n_prot = int(prot.sum().item())
            prot_local = torch.zeros(n_nodes, dtype=torch.long, device=h.device)
            prot_local[prot] = torch.arange(n_prot, device=h.device)
            atomj_local = prot_local[ctx_prot]
            h_prot = h[prot]
            msg_p, _ = self._aggregate(h_prot, h_pair, w, atomj_local, n_prot)
            dh[prot] = dh[prot] + 0.25 * self.to_h(msg_p)

        h = h + dh

        if self.update_x and self.to_force is not None:
            force_s = self.to_force(h_pair) * w
            dx_pair = force_s * rel_unit
            dx = scatter_sum(dx_pair, ctx_lig, dim=0, dim_size=n_nodes)
            x = x + dx * lig.unsqueeze(-1).to(dtype=x.dtype)
        return h, x, w


class PairInteractionLayer(nn.Module):
    """一层：建 pair → 更新 pair →（可选 slot）→ 回传配体原子/坐标。"""

    def __init__(
        self, hidden_dim, rbf_dim=16, cutoff=6.0, top_k=16,
        num_mp=2, use_slot=False, num_slots=8, slot_iters=3,
        drop_rate=0.0, update_protein=False, update_x=True,
        mp_mode='mean', share_parallel=False,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rbf_dim = int(rbf_dim)
        self.cutoff = float(cutoff)
        self.top_k = None if top_k is None or int(top_k) <= 0 else int(top_k)
        self.use_slot = bool(use_slot)
        self.update_protein = bool(update_protein)
        self.mp_mode = str(mp_mode).lower()
        self.share_parallel = bool(share_parallel)
        if self.mp_mode == 'attn':
            mp_cls = SharedAtomPairAttn
            mp_kwargs = dict(hidden_dim=hidden_dim, drop_rate=drop_rate)
        elif self.mp_mode in ('mean', 'share'):
            mp_cls = SharedAtomPairMP
            mp_kwargs = dict(
                hidden_dim=hidden_dim, drop_rate=drop_rate,
                parallel=self.share_parallel,
            )
        else:
            raise ValueError(f'Unknown pair mp_mode: {mp_mode}')

        pair_in = hidden_dim * 2 + rbf_dim
        self.pair_in = MLP(pair_in, hidden_dim, hidden_dim, num_layer=2)
        self.pair_mp = nn.ModuleList([
            mp_cls(**mp_kwargs) for _ in range(int(num_mp))
        ])
        self.slot_attn = InteractionSlotAttention(
            hidden_dim, num_slots=num_slots, num_iters=slot_iters, drop_rate=drop_rate,
        ) if self.use_slot else None
        self.w_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.readout = PairToAtomReadout(hidden_dim, update_x=update_x)
        self.h_gate = nn.Parameter(torch.zeros(1))
        self.x_gate = nn.Parameter(torch.zeros(1))

    def forward(self, h, x, mask_ligand, batch):
        lig_idx, prot_idx = _extract_pl(h, x, mask_ligand, batch)
        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
            return h, x

        atomi, atomj, posi, posj, dis, pair_batch = build_atom_pair_nodes(
            protein_pos=x[prot_idx],
            ligand_pos=x[lig_idx],
            batch_protein=batch[prot_idx],
            batch_ligand=batch[lig_idx],
            cutoff=self.cutoff,
            top_k=self.top_k,
        )
        if atomi.numel() == 0:
            return h, x

        ctx_lig = lig_idx[atomi]
        ctx_prot = prot_idx[atomj]
        rel = posi - posj
        dist = rel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rel_unit = rel / dist

        rbf = rbf_embed(dis, D_min=0.0, D_max=self.cutoff, D_count=self.rbf_dim)
        h_pair = self.pair_in(torch.cat([h[ctx_lig], h[ctx_prot], rbf], dim=-1))

        n_lig = lig_idx.numel()
        n_prot = prot_idx.numel()
        for mp in self.pair_mp:
            h_pair = mp(h_pair, atomi, atomj, n_lig, n_prot)

        if self.slot_attn is not None:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
            h_pair, _, _, _ = self.slot_attn(h_pair, pair_batch, num_graphs)

        w = torch.sigmoid(self.w_head(h_pair))
        h_new, x_new, _ = self.readout(
            h, x, h_pair, w, ctx_lig, ctx_prot, rel_unit, mask_ligand,
            update_protein=self.update_protein,
        )
        h = h + self.h_gate * (h_new - h)
        x = x + self.x_gate * (x_new - x)
        return h, x


class PairInteractionLayerPP(nn.Module):
    """pair2：显式 GraphPep pair–pair 边 + GNN，替代 SharedAtomPairMP。

    建边：共享配体原子的 pair 连边；可选再连共享口袋原子的 pair。
    边特征：RBF(edge_dis) ‖ 夹角 one-hot。其余与 PairInteractionLayer 相同。
    """

    def __init__(
        self, hidden_dim, rbf_dim=16, cutoff=6.0, top_k=16,
        num_mp=2, use_slot=False, num_slots=8, slot_iters=3,
        drop_rate=0.0, update_protein=False, update_x=True,
        pp_backbone='resgated', pp_include_pocket=True, num_angle_bin=8,
        pp_edge_h_dim=32,
    ):
        super().__init__()
        from models.interaction_heads import PairPairGraphPepGNN

        self.hidden_dim = int(hidden_dim)
        self.rbf_dim = int(rbf_dim)
        self.cutoff = float(cutoff)
        self.top_k = None if top_k is None or int(top_k) <= 0 else int(top_k)
        self.use_slot = bool(use_slot)
        self.update_protein = bool(update_protein)

        pair_in = hidden_dim * 2 + rbf_dim
        self.pair_in = MLP(pair_in, hidden_dim, hidden_dim, num_layer=2)
        self.pair_pp_gnn = PairPairGraphPepGNN(
            in_node_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=int(num_mp),
            num_angle_bin=int(num_angle_bin),
            rbf_dim=rbf_dim,
            drop_rate=drop_rate,
            edge_h_dim=int(pp_edge_h_dim),
            backbone=str(pp_backbone),
            include_pocket_edges=bool(pp_include_pocket),
        )
        self.slot_attn = InteractionSlotAttention(
            hidden_dim, num_slots=num_slots, num_iters=slot_iters, drop_rate=drop_rate,
        ) if self.use_slot else None
        self.w_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.readout = PairToAtomReadout(hidden_dim, update_x=update_x)
        self.h_gate = nn.Parameter(torch.zeros(1))
        self.x_gate = nn.Parameter(torch.zeros(1))

    def forward(self, h, x, mask_ligand, batch):
        lig_idx, prot_idx = _extract_pl(h, x, mask_ligand, batch)
        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
            return h, x

        atomi, atomj, posi, posj, dis, pair_batch = build_atom_pair_nodes(
            protein_pos=x[prot_idx],
            ligand_pos=x[lig_idx],
            batch_protein=batch[prot_idx],
            batch_ligand=batch[lig_idx],
            cutoff=self.cutoff,
            top_k=self.top_k,
        )
        if atomi.numel() == 0:
            return h, x

        ctx_lig = lig_idx[atomi]
        ctx_prot = prot_idx[atomj]
        rel = posi - posj
        dist = rel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rel_unit = rel / dist

        rbf = rbf_embed(dis, D_min=0.0, D_max=self.cutoff, D_count=self.rbf_dim)
        h_pair = self.pair_in(torch.cat([h[ctx_lig], h[ctx_prot], rbf], dim=-1))
        h_pair = self.pair_pp_gnn(h_pair, atomi, atomj, posi, posj)

        if self.slot_attn is not None:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() else 0
            h_pair, _, _, _ = self.slot_attn(h_pair, pair_batch, num_graphs)

        w = torch.sigmoid(self.w_head(h_pair))
        h_new, x_new, _ = self.readout(
            h, x, h_pair, w, ctx_lig, ctx_prot, rel_unit, mask_ligand,
            update_protein=self.update_protein,
        )
        h = h + self.h_gate * (h_new - h)
        x = x + self.x_gate * (x_new - x)
        return h, x
