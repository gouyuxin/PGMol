"""PCIM 相互作用旁路（PCIM + pair probe + h_pair cache）。

对外类 ``PCIMInteractionLayer``：Node/Bond 后的旁路，可选写回原子 h，并 cache 最后一层 h_pair。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HypergraphConv
from torch_scatter import scatter_mean, scatter_min, scatter_softmax, scatter_sum

from models.common import build_atom_pair_nodes, build_residue_atom_pairs, build_pair_edges_from_graphpep
from models.interaction_cross_attn import rbf_embed
from models.interaction_heads import PairPairGraphPepGNN, ResidueSAGPool, compose_graphpep_pair_edge_attr
from models.pair_interaction_graph import PairToAtomReadout, _extract_pl


def _flatten_protein_atom_names(protein_atom_name):
    if protein_atom_name is None:
        return None
    if isinstance(protein_atom_name, (list, tuple)):
        if len(protein_atom_name) > 0 and isinstance(protein_atom_name[0], (list, tuple)):
            out = []
            for names in protein_atom_name:
                out.extend(list(names))
            return out
        return list(protein_atom_name)
    return None


def _masked_mean(x, batch, n_graph):
    if x.numel() == 0 or n_graph <= 0:
        return x.new_zeros(max(n_graph, 0), x.size(-1) if x.dim() == 2 else 0)
    return scatter_mean(x, batch, dim=0, dim_size=n_graph)


def _masked_attn(x, batch, n_graph, score_fn):
    """图内 softmax 注意力池化；score 全 0 时退化为均值。"""
    if x.numel() == 0 or n_graph <= 0:
        return x.new_zeros(max(n_graph, 0), x.size(-1) if x.dim() == 2 else 0)
    logits = score_fn(x).squeeze(-1)
    alpha = scatter_softmax(logits, batch, dim=0)
    return scatter_sum(alpha.unsqueeze(-1) * x, batch, dim=0, dim_size=n_graph)


def _unique_pairs(atomi, seedj, dis):
    if atomi.numel() == 0:
        return atomi, seedj, dis
    n_seed = int(seedj.max().item()) + 1 if seedj.numel() else 1
    key = atomi * n_seed + seedj
    _, inv = torch.unique(key, return_inverse=True)
    idx = torch.arange(key.numel(), device=key.device)
    keep = scatter_min(idx, inv, dim=0)[0]
    return atomi[keep], seedj[keep], dis[keep]


def pairs_to_seed_hyperedges(atomi, seedj):
    """bond7：每个种子一条超边，成员为该种子选中的配体上的全部 pair。

    对配体 l，若种子集合为 S_l，则 l 上每个 pair 都进入 S_l 中每条超边。
    """
    if atomi.numel() == 0:
        empty = atomi.new_zeros(2, 0)
        return empty, atomi.new_zeros(0)
    pair_nodes = []
    he_seed = []
    for lig in atomi.unique():
        mask = atomi == lig
        p_ids = mask.nonzero(as_tuple=False).view(-1)
        s_ids = seedj[mask]
        n = p_ids.numel()
        if n == 0:
            continue
        pair_nodes.append(p_ids.repeat_interleave(n))
        he_seed.append(s_ids.repeat(n))
    if not pair_nodes:
        empty = atomi.new_zeros(2, 0)
        return empty, atomi.new_zeros(0)
    pair_nodes = torch.cat(pair_nodes, dim=0)
    he_seed = torch.cat(he_seed, dim=0)
    _, inv = torch.unique(he_seed, return_inverse=True)
    ne = torch.bincount(inv, minlength=int(inv.max().item()) + 1).to(dtype=torch.float32)
    hyperedge_index = torch.stack([pair_nodes, inv], dim=0)
    return hyperedge_index, torch.sigmoid(ne)


def collect_seed_then_expand_pairs(
    right_pos, ligand_pos, batch_right, batch_ligand, cutoff,
):
    """bond7：先右侧种子选 6Å 配体，再只在这些配体上扩右侧节点。"""
    empty_i = right_pos.new_empty(0, dtype=torch.long)
    empty_d = right_pos.new_zeros(0)
    atomi_1, right_1, _, _, dis_1, _ = build_atom_pair_nodes(
        protein_pos=right_pos,
        ligand_pos=ligand_pos,
        batch_protein=batch_right,
        batch_ligand=batch_ligand,
        cutoff=cutoff,
        top_k=None,
    )
    if atomi_1.numel() == 0:
        return empty_i, empty_i, empty_d

    atomi_2, right_2, _, _, dis_2, _ = build_atom_pair_nodes(
        protein_pos=right_pos,
        ligand_pos=ligand_pos,
        batch_protein=batch_right,
        batch_ligand=batch_ligand,
        cutoff=cutoff,
        top_k=None,
    )
    if atomi_2.numel() == 0:
        return atomi_1, right_1, dis_1

    n_lig = ligand_pos.size(0)
    selected = torch.zeros(n_lig, dtype=torch.bool, device=atomi_1.device)
    selected[atomi_1] = True
    keep = selected[atomi_2]
    if not keep.any():
        return atomi_1, right_1, dis_1
    atomi = torch.cat([atomi_1, atomi_2[keep]], dim=0)
    right = torch.cat([right_1, right_2[keep]], dim=0)
    dis = torch.cat([dis_1, dis_2[keep]], dim=0)
    return _unique_pairs(atomi, right, dis)


class HypergraphGNN(nn.Module):
    """bond7 风格 HypergraphConv；支持 hyperedge_weight。"""

    def __init__(self, in_node_dim, hidden_dim, num_layers=2, drop_rate=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_node_dim, hidden_dim)
        self.convs = nn.ModuleList([
            HypergraphConv(hidden_dim, hidden_dim, dropout=drop_rate)
            for _ in range(int(num_layers))
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(int(num_layers))])
        self.dropout = nn.Dropout(drop_rate)

    def forward(self, x, hyperedge_index, hyperedge_weight=None):
        if x.numel() == 0:
            return x
        h = self.input_proj(x)
        if hyperedge_index.numel() == 0:
            return h
        weight = None
        if hyperedge_weight is not None:
            weight = hyperedge_weight.to(dtype=h.dtype, device=h.device)
        for conv, norm in zip(self.convs, self.norms):
            h_res = h
            try:
                if weight is not None:
                    h = conv(h, hyperedge_index, hyperedge_weight=weight)
                else:
                    h = conv(h, hyperedge_index)
            except TypeError:
                h = conv(h, hyperedge_index)
            h = norm(h)
            h = F.relu(h)
            h = self.dropout(h) + h_res
        return h


class PCIMPairEncoder(nn.Module):
    """PCIM-DTA 2.2：全局条件 + bilinear 相关性 → pair token。"""

    def __init__(self, hidden_dim, pair_dim, rbf_dim, dropout=0.1, pool_mode='mean'):
        super().__init__()
        self.rbf_dim = int(rbf_dim)
        mode = str(pool_mode).lower().strip()
        if mode in ('attn', 'attention'):
            mode = 'attn'
        elif mode not in ('mean', 'avg', 'average'):
            raise ValueError(f'pool_mode must be mean or attn, got {pool_mode!r}')
        self.pool_mode = 'attn' if mode == 'attn' else 'mean'
        self.relevance = nn.Bilinear(hidden_dim, hidden_dim, 1, bias=False)
        self.pair_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1 + self.rbf_dim, pair_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(pair_dim, pair_dim),
        )
        self.condition_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, pair_dim),
            nn.ReLU(),
            nn.Linear(pair_dim, pair_dim),
        )
        self.condition_to_gate = nn.Linear(pair_dim, pair_dim)
        self.norm = nn.LayerNorm(pair_dim)
        # 权重/偏置零初始化：开训时 logits=0，注意力等于均值
        if self.pool_mode == 'attn':
            self.condition_score_l = nn.Linear(hidden_dim, 1)
            self.condition_score_r = nn.Linear(hidden_dim, 1)
            nn.init.zeros_(self.condition_score_l.weight)
            nn.init.zeros_(self.condition_score_l.bias)
            nn.init.zeros_(self.condition_score_r.weight)
            nn.init.zeros_(self.condition_score_r.bias)
        else:
            self.condition_score_l = None
            self.condition_score_r = None

    def _pool_side(self, x, batch, n_graph, score_fn):
        if self.pool_mode == 'attn' and score_fn is not None:
            return _masked_attn(x, batch, n_graph, score_fn)
        return _masked_mean(x, batch, n_graph)

    def forward(
        self, left_h, right_h, left_idx, right_idx, dis,
        batch_left, batch_right, pair_batch, n_graph, cutoff,
    ):
        g_l = self._pool_side(left_h, batch_left, n_graph, self.condition_score_l)
        g_r = self._pool_side(right_h, batch_right, n_graph, self.condition_score_r)
        condition = self.condition_mlp(torch.cat([g_l, g_r], dim=-1))
        h_l = left_h[left_idx]
        h_r = right_h[right_idx]
        relevance = self.relevance(h_l, h_r)
        rbf = rbf_embed(dis, D_min=0.0, D_max=float(cutoff), D_count=self.rbf_dim)
        pair = self.pair_mlp(torch.cat([h_l, h_r, relevance, rbf], dim=-1))
        gate = torch.sigmoid(self.condition_to_gate(condition[pair_batch]))
        pair = self.norm(pair * gate)
        return pair, condition


class PCIMBaseLayer(nn.Module):
    """一层：建 pair → PCIM 特征 → 可选四图 → 残差写回 h。"""

    def __init__(
        self,
        hidden_dim,
        rbf_dim=16,
        cutoff=6.0,
        top_k=5,
        drop_rate=0.1,
        pp_num_layers=2,
        hg_num_layers=2,
        num_angle_bin=8,
        pp_edge_h_dim=32,
        pp_backbone='resgated',
        pp_include_pocket=False,
        use_atom_graph=True,
        use_atom_hypergraph=False,
        use_res_graph=False,
        use_res_hypergraph=False,
        stage_mode='serial',
        stage_mix_gate=False,
        update_protein=True,
        residue_sag_ratio=0.5,
        residue_knn_k=-1,
        res_cutoff=None,
        readout_mode='attn',
        readout_share=True,
        protein_readout_scale=0.25,
        residue_writeback='broadcast',
        condition_pool='mean',
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.rbf_dim = int(rbf_dim)
        self.cutoff = float(cutoff)
        self.res_cutoff = float(cutoff if res_cutoff is None else res_cutoff)
        self.top_k = None if top_k is None or int(top_k) <= 0 else int(top_k)
        self.use_atom_graph = bool(use_atom_graph)
        self.use_atom_hypergraph = bool(use_atom_hypergraph)
        self.use_res_graph = bool(use_res_graph)
        self.use_res_hypergraph = bool(use_res_hypergraph)
        mode = str(stage_mode).lower().strip()
        if mode not in ('serial', 'parallel'):
            raise ValueError(f'stage_mode must be serial or parallel, got {stage_mode!r}')
        self.stage_mode = mode
        self.stage_mix_gate = bool(stage_mix_gate)
        self.update_protein = bool(update_protein)
        mode_r = str(readout_mode).lower().strip()
        if mode_r in ('mean', 'scatter', 'scatter_mean'):
            mode_r = 'mean'
        elif mode_r not in ('attn', 'attention'):
            raise ValueError(f'readout_mode must be attn or mean, got {readout_mode!r}')
        self.readout_mode = 'attn' if mode_r.startswith('attn') else 'mean'
        self.readout_share = bool(readout_share)
        self.protein_readout_scale = float(protein_readout_scale)
        mode_w = str(residue_writeback).lower().strip()
        if mode_w in ('sag', 'weighted', 'score'):
            mode_w = 'sag'
        elif mode_w not in ('broadcast', 'copy', 'all'):
            raise ValueError(
                f'residue_writeback must be broadcast or sag, got {residue_writeback!r}')
        self.residue_writeback = 'sag' if mode_w == 'sag' else 'broadcast'
        mode_c = str(condition_pool).lower().strip()
        if mode_c in ('attn', 'attention'):
            mode_c = 'attn'
        elif mode_c not in ('mean', 'avg', 'average'):
            raise ValueError(f'condition_pool must be mean or attn, got {condition_pool!r}')
        self.condition_pool = 'attn' if mode_c == 'attn' else 'mean'
        self.pocket_meta = {}
        self.enabled = True

        self.interaction_gnn_pcim = PCIMPairEncoder(
            hidden_dim, hidden_dim, rbf_dim, dropout=drop_rate,
            pool_mode=self.condition_pool,
        )
        pp_kwargs = dict(
            in_node_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=int(pp_num_layers),
            num_angle_bin=int(num_angle_bin),
            rbf_dim=self.rbf_dim,
            drop_rate=drop_rate,
            edge_h_dim=int(pp_edge_h_dim),
            backbone=str(pp_backbone),
            include_pocket_edges=bool(pp_include_pocket),
        )
        self.atom_pair_pp_gnn = PairPairGraphPepGNN(**pp_kwargs) if self.use_atom_graph else None
        self.res_pair_pp_gnn = PairPairGraphPepGNN(**pp_kwargs) if self.use_res_graph else None
        self.atom_interaction_hgnn = HypergraphGNN(
            hidden_dim, hidden_dim, num_layers=hg_num_layers, drop_rate=drop_rate,
        ) if self.use_atom_hypergraph else None
        self.res_interaction_hgnn = HypergraphGNN(
            hidden_dim, hidden_dim, num_layers=hg_num_layers, drop_rate=drop_rate,
        ) if self.use_res_hypergraph else None
        self.residue_sag_pool = ResidueSAGPool(
            hidden_dim=hidden_dim,
            ratio=float(residue_sag_ratio),
            knn_k=int(residue_knn_k),
        ) if (self.use_res_graph or self.use_res_hypergraph) else None
        use_attn = self.readout_mode == 'attn'
        need_atom = use_attn and self._use_atom()
        need_res = use_attn and self._use_res()
        # 默认左右共享一套；readout_share=False 时配体 / 口袋（残基）参数独立
        self.atom_interaction_gnn_readout = PairToAtomReadout(
            hidden_dim, update_x=False,
        ) if (need_atom and self.readout_share) else None
        self.res_interaction_gnn_readout = PairToAtomReadout(
            hidden_dim, update_x=False,
        ) if (need_res and self.readout_share) else None
        self.atom_interaction_gnn_readout_l = PairToAtomReadout(
            hidden_dim, update_x=False,
        ) if (need_atom and not self.readout_share) else None
        self.atom_interaction_gnn_readout_r = PairToAtomReadout(
            hidden_dim, update_x=False,
        ) if (need_atom and not self.readout_share) else None
        self.res_interaction_gnn_readout_l = PairToAtomReadout(
            hidden_dim, update_x=False,
        ) if (need_res and not self.readout_share) else None
        self.res_interaction_gnn_readout_r = PairToAtomReadout(
            hidden_dim, update_x=False,
        ) if (need_res and not self.readout_share) else None

        # 名字带 interaction_mp，才能进现有 interaction_lr_scale / enable_iter
        mp = {
            'h_gate': nn.Parameter(torch.zeros(1)),
            'x_gate': nn.Parameter(torch.zeros(1)),
        }
        if self.stage_mix_gate:
            mp['atom_h_gate'] = nn.Parameter(torch.zeros(1))
            mp['res_h_gate'] = nn.Parameter(torch.zeros(1))
        self.interaction_mp = nn.ParameterDict(mp)

    def _use_atom(self):
        return self.use_atom_graph or self.use_atom_hypergraph

    def _use_res(self):
        return self.use_res_graph or self.use_res_hypergraph

    def _align_residue_ids(self, prot_idx, batch, n_nodes):
        meta = self.pocket_meta or {}
        res_id = meta.get('protein_residue_id_global', None)
        batch_protein = meta.get('batch_protein', None)
        if res_id is None or batch_protein is None:
            return None
        res_id = res_id.long().to(prot_idx.device)
        batch_protein = batch_protein.long().to(prot_idx.device)
        ctx_res = res_id.new_full((n_nodes,), -1)
        prot_batch = batch[prot_idx]
        for g in batch_protein.unique().tolist():
            orig = (batch_protein == g).nonzero(as_tuple=False).view(-1)
            ctx = prot_idx[prot_batch == g]
            if orig.numel() == 0 or ctx.numel() == 0:
                continue
            n = min(int(orig.numel()), int(ctx.numel()))
            ctx_res[ctx[:n]] = res_id[orig[:n]]
        local = ctx_res[prot_idx]
        if (local < 0).all():
            return None
        return local

    def _build_residue_meta(self, protein_pos, batch_protein, residue_id_local, protein_atom_name):
        valid = residue_id_local >= 0
        if not valid.any():
            return None
        rid = residue_id_local.long()
        unique_id, inverse = torch.unique(rid, sorted=True, return_inverse=True)
        residue_pos = scatter_mean(protein_pos, inverse, dim=0)
        batch_residue = scatter_min(batch_protein, inverse, dim=0)[0]
        names = _flatten_protein_atom_names(protein_atom_name)
        if names is not None and len(names) == protein_pos.size(0):
            ca_mask = torch.tensor(
                [name == 'CA' for name in names],
                device=protein_pos.device, dtype=torch.bool,
            )
            if ca_mask.any():
                residue_pos[inverse[ca_mask]] = protein_pos[ca_mask]
        return residue_pos, batch_residue, inverse, unique_id

    def _pool_residue_feat(self, protein_h, protein_pos, batch_protein, inverse):
        n_res = int(inverse.max().item()) + 1 if inverse.numel() else 0
        if n_res == 0:
            return protein_h.new_zeros(0, protein_h.size(-1)), None
        if self.residue_sag_pool is None:
            return scatter_mean(protein_h, inverse, dim=0, dim_size=n_res), None
        need_keep = self.residue_writeback == 'sag'
        if need_keep:
            h_res, perm, score = self.residue_sag_pool(
                protein_h, protein_pos, inverse, batch_protein,
                return_perm=True, return_score=True,
            )
            sag_keep = (perm, score)
        else:
            h_res = self.residue_sag_pool(protein_h, protein_pos, inverse, batch_protein)
            sag_keep = None
        if h_res.size(0) < n_res:
            h_res = torch.cat([h_res, h_res.new_zeros(n_res - h_res.size(0), h_res.size(-1))], dim=0)
        elif h_res.size(0) > n_res:
            h_res = h_res[:n_res]
        return h_res, sag_keep

    def _scatter_res_to_atoms(self, d_res, inverse, sag_keep):
        """残基 Δh → 口袋原子。broadcast 复制到全残基；sag 只按选中原子的 softmax 权重写回。"""
        if sag_keep is None or self.residue_writeback != 'sag':
            return d_res[inverse]
        perm, score = sag_keep
        n_atoms = inverse.size(0)
        if perm is None or score is None or perm.numel() == 0:
            return d_res[inverse]
        valid = (perm >= 0) & (perm < n_atoms)
        if not bool(valid.all()):
            perm = perm[valid]
            score = score[valid]
        if perm.numel() == 0:
            return d_res[inverse]
        alpha = scatter_softmax(score.to(dtype=d_res.dtype), inverse[perm], dim=0)
        w = d_res.new_zeros(n_atoms)
        w[perm] = alpha
        return w.unsqueeze(-1) * d_res[inverse]

    def _encode_pairs(self, left_h, right_h, left_idx, right_idx, dis,
                      batch_left, batch_right, cutoff):
        pair_batch = batch_left[left_idx]
        n_graph = int(max(int(batch_left.max().item()), int(batch_right.max().item())) + 1)
        return self.interaction_gnn_pcim(
            left_h, right_h, left_idx, right_idx, dis,
            batch_left, batch_right, pair_batch, n_graph, cutoff,
        )[0]

    def _zero_unused(self, module):
        if module is None:
            return 0.0
        z = 0.0
        for p in module.parameters():
            z = z + p.reshape(-1)[0] * 0.0
        return z

    def _side_readouts(self, kind):
        """返回 (left, right) 读出模块；共享时是同一个对象。"""
        if kind == 'atom':
            shared = self.atom_interaction_gnn_readout
            if shared is not None:
                return shared, shared
            return self.atom_interaction_gnn_readout_l, self.atom_interaction_gnn_readout_r
        shared = self.res_interaction_gnn_readout
        if shared is not None:
            return shared, shared
        return self.res_interaction_gnn_readout_l, self.res_interaction_gnn_readout_r

    def _scale_protein_delta(self, dh_r):
        """口袋/残基写回：旁路只轻微改蛋白，主路径 knn 才是重点。"""
        if not self.update_protein:
            return dh_r * 0.0
        return dh_r * self.protein_readout_scale

    def _readout_pairs(self, readout_l, readout_r, left_h, right_h, h_pair, left_idx, right_idx):
        """pair → 节点：attn（默认共享参数）或 scatter_mean。"""
        dh_l = left_h.new_zeros(left_h.shape)
        dh_r = right_h.new_zeros(right_h.shape)
        if h_pair.size(0) == 0:
            return dh_l, dh_r
        if self.readout_mode == 'mean':
            dh_l = scatter_mean(h_pair, left_idx, dim=0, dim_size=left_h.size(0))
            dh_r = scatter_mean(h_pair, right_idx, dim=0, dim_size=right_h.size(0))
            dh_r = self._scale_protein_delta(dh_r)
            return dh_l, dh_r
        if readout_l is not None:
            w_l = torch.sigmoid(readout_l.w_head(h_pair))
            msg_l, _ = readout_l._aggregate(left_h, h_pair, w_l, left_idx, left_h.size(0))
            dh_l = readout_l.to_h(msg_l)
        if readout_r is not None:
            w_r = torch.sigmoid(readout_r.w_head(h_pair))
            msg_r, _ = readout_r._aggregate(right_h, h_pair, w_r, right_idx, right_h.size(0))
            dh_r = self._scale_protein_delta(readout_r.to_h(msg_r))
        return dh_l, dh_r

    def _atom_stage(self, ligand_h, protein_h, ligand_pos, protein_pos,
                    batch_ligand, batch_protein):
        dh_l = ligand_h.new_zeros(ligand_h.shape)
        dh_p = protein_h.new_zeros(protein_h.shape)
        if not self._use_atom():
            return dh_l, dh_p

        cur_l, cur_p = ligand_h, protein_h
        if self.use_atom_graph:
            atomi, atomj, posi, posj, dis, _ = build_atom_pair_nodes(
                protein_pos=protein_pos,
                ligand_pos=ligand_pos,
                batch_protein=batch_protein,
                batch_ligand=batch_ligand,
                cutoff=self.cutoff,
                top_k=self.top_k,
            )
            if atomi.numel() > 0:
                h_pair = self._encode_pairs(
                    cur_l, cur_p, atomi, atomj, dis,
                    batch_ligand, batch_protein, self.cutoff,
                )
                h_pair = self.atom_pair_pp_gnn(h_pair, atomi, atomj, posi, posj)
                a_l, a_p = self._readout_pairs(
                    *self._side_readouts('atom'),
                    cur_l, cur_p, h_pair, atomi, atomj,
                )
                dh_l, dh_p = dh_l + a_l, dh_p + a_p
                cur_l, cur_p = cur_l + a_l, cur_p + a_p

        if self.use_atom_hypergraph:
            atomi, atomj, dis = collect_seed_then_expand_pairs(
                protein_pos, ligand_pos, batch_protein, batch_ligand, self.cutoff,
            )
            if atomi.numel() > 0:
                h_pair = self._encode_pairs(
                    cur_l, cur_p, atomi, atomj, dis,
                    batch_ligand, batch_protein, self.cutoff,
                )
                hyperedge_index, he_w = pairs_to_seed_hyperedges(atomi, atomj)
                h_pair = self.atom_interaction_hgnn(h_pair, hyperedge_index, he_w)
                a_l, a_p = self._readout_pairs(
                    *self._side_readouts('atom'),
                    cur_l, cur_p, h_pair, atomi, atomj,
                )
                dh_l, dh_p = dh_l + a_l, dh_p + a_p
        return dh_l, dh_p

    def _res_stage(self, ligand_h, protein_h, ligand_pos, protein_pos,
                   batch_ligand, batch_protein, residue_id_local, protein_atom_name):
        dh_l = ligand_h.new_zeros(ligand_h.shape)
        dh_p = protein_h.new_zeros(protein_h.shape)
        if not self._use_res() or residue_id_local is None:
            return dh_l, dh_p
        meta = self._build_residue_meta(
            protein_pos, batch_protein, residue_id_local, protein_atom_name,
        )
        if meta is None:
            return dh_l, dh_p
        residue_pos, batch_residue, inverse, _ = meta
        n_res = residue_pos.size(0)
        if n_res == 0:
            return dh_l, dh_p
        h_res, sag_keep = self._pool_residue_feat(
            protein_h, protein_pos, batch_protein, inverse,
        )
        cur_l = ligand_h

        if self.use_res_graph:
            atomi, resj, posi, posj, dis, _ = build_residue_atom_pairs(
                residue_pos=residue_pos,
                batch_residue=batch_residue,
                ligand_pos=ligand_pos,
                batch_ligand=batch_ligand,
                cutoff=self.res_cutoff,
            )
            if atomi.numel() > 0:
                h_pair = self._encode_pairs(
                    cur_l, h_res, atomi, resj, dis,
                    batch_ligand, batch_residue, self.res_cutoff,
                )
                h_pair = self.res_pair_pp_gnn(h_pair, atomi, resj, posi, posj)
                a_l, d_res = self._readout_pairs(
                    *self._side_readouts('res'),
                    cur_l, h_res, h_pair, atomi, resj,
                )
                dh_l = dh_l + a_l
                dh_p = dh_p + self._scatter_res_to_atoms(d_res, inverse, sag_keep)
                cur_l = cur_l + a_l
                h_res = h_res + d_res

        if self.use_res_hypergraph:
            atomi, resj, dis = collect_seed_then_expand_pairs(
                residue_pos, ligand_pos, batch_residue, batch_ligand, self.res_cutoff,
            )
            if atomi.numel() > 0:
                h_pair = self._encode_pairs(
                    cur_l, h_res, atomi, resj, dis,
                    batch_ligand, batch_residue, self.res_cutoff,
                )
                hyperedge_index, he_w = pairs_to_seed_hyperedges(atomi, resj)
                h_pair = self.res_interaction_hgnn(h_pair, hyperedge_index, he_w)
                a_l, d_res = self._readout_pairs(
                    *self._side_readouts('res'),
                    cur_l, h_res, h_pair, atomi, resj,
                )
                dh_l = dh_l + a_l
                dh_p = dh_p + self._scatter_res_to_atoms(d_res, inverse, sag_keep)
        return dh_l, dh_p

    def forward(self, h, x, mask_ligand, batch):
        if not self.enabled or not (self.pocket_meta or {}).get('enabled', True):
            return h, x
        if not self._use_atom() and not self._use_res():
            return h, x

        lig_idx, prot_idx = _extract_pl(h, x, mask_ligand, batch)
        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
            return h, x

        ligand_h, protein_h = h[lig_idx], h[prot_idx]
        ligand_pos, protein_pos = x[lig_idx], x[prot_idx]
        batch_ligand, batch_protein = batch[lig_idx], batch[prot_idx]
        residue_id_local = self._align_residue_ids(prot_idx, batch, h.size(0))
        protein_atom_name = (self.pocket_meta or {}).get('protein_atom_name', None)

        use_mix = self.stage_mix_gate and self.stage_mode == 'parallel'
        if self.stage_mode == 'parallel':
            a_l = ligand_h.new_zeros(ligand_h.shape)
            a_p = protein_h.new_zeros(protein_h.shape)
            r_l = ligand_h.new_zeros(ligand_h.shape)
            r_p = protein_h.new_zeros(protein_h.shape)
            if self._use_atom():
                a_l, a_p = self._atom_stage(
                    ligand_h, protein_h, ligand_pos, protein_pos,
                    batch_ligand, batch_protein,
                )
            if self._use_res():
                r_l, r_p = self._res_stage(
                    ligand_h, protein_h, ligand_pos, protein_pos,
                    batch_ligand, batch_protein, residue_id_local, protein_atom_name,
                )
            if use_mix:
                ga = self.interaction_mp['atom_h_gate']
                gr = self.interaction_mp['res_h_gate']
                d_l, d_p = ga * a_l + gr * r_l, ga * a_p + gr * r_p
            else:
                d_l, d_p = a_l + r_l, a_p + r_p
        else:
            d_l = ligand_h.new_zeros(ligand_h.shape)
            d_p = protein_h.new_zeros(protein_h.shape)
            cur_l, cur_p = ligand_h, protein_h
            if self._use_atom():
                a_l, a_p = self._atom_stage(
                    cur_l, cur_p, ligand_pos, protein_pos,
                    batch_ligand, batch_protein,
                )
                d_l, d_p = d_l + a_l, d_p + a_p
                cur_l, cur_p = cur_l + a_l, cur_p + a_p
            if self._use_res():
                r_l, r_p = self._res_stage(
                    cur_l, cur_p, ligand_pos, protein_pos,
                    batch_ligand, batch_protein, residue_id_local, protein_atom_name,
                )
                d_l, d_p = d_l + r_l, d_p + r_p

        dh = h.new_zeros(h.shape)
        dh[lig_idx] = d_l
        if self.update_protein:
            dh[prot_idx] = d_p
        unused = (
            self._zero_unused(self.atom_pair_pp_gnn)
            + self._zero_unused(self.atom_interaction_hgnn)
            + self._zero_unused(self.res_pair_pp_gnn)
            + self._zero_unused(self.res_interaction_hgnn)
            + self._zero_unused(self.residue_sag_pool)
            + self._zero_unused(self.interaction_gnn_pcim)
            + self._zero_unused(self.atom_interaction_gnn_readout)
            + self._zero_unused(self.res_interaction_gnn_readout)
            + self._zero_unused(self.atom_interaction_gnn_readout_l)
            + self._zero_unused(self.atom_interaction_gnn_readout_r)
            + self._zero_unused(self.res_interaction_gnn_readout_l)
            + self._zero_unused(self.res_interaction_gnn_readout_r)
        )
        if use_mix:
            h = h + dh + self.interaction_mp['h_gate'] * 0
        else:
            h = h + self.interaction_mp['h_gate'] * dh
            if self.stage_mix_gate:
                h = h + self.interaction_mp['atom_h_gate'] * 0
                h = h + self.interaction_mp['res_h_gate'] * 0
        if isinstance(unused, torch.Tensor):
            h = h + unused
        return h, x

# ---- pair probe ----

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


class ProbedPairGNN(nn.Module):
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


class ProbedHypergraphGNN(nn.Module):
    """超图每一层 Conv 之后同样做 pair 历史探测。"""

    def __init__(self, inner: HypergraphGNN, d_model, n_heads=4):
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

# ---- probe cache helpers ----

def collect_last_probe_pair_cache(refine_net):
    """取 refine 里最后一层写下的原子图探针 pair。"""
    cache = None
    for layer in getattr(refine_net, 'base_block', []):
        pair_layer = getattr(layer, 'pair_layer', None)
        cur = getattr(pair_layer, 'probe_pair_cache', None)
        if isinstance(cur, dict) and cur.get('h_pair') is not None:
            cache = cur
    return cache


class ProbePairCacheWrap(nn.Module):
    """包一层 pair GNN，把输出 pair 记到 layer.probe_pair_cache。"""

    def __init__(self, inner, layer):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, '_host', layer)

    def forward(self, h_pair, atomi, atomj, posi, posj):
        out = self.inner(h_pair, atomi, atomj, posi, posj)
        host = self._host
        batch_ligand = getattr(host, '_dbg_batch_ligand', None)
        if batch_ligand is not None and atomi.numel() > 0:
            pair_batch = batch_ligand[atomi]
        else:
            pair_batch = atomi.new_zeros(atomi.shape)
        host.probe_pair_cache = {
            'h_pair': out,
            'atomi': atomi,
            'atomj': atomj,
            'pair_batch': pair_batch,
        }
        return out


class DbgBatchLigandMixin:
    """forward 前记下配体 batch，供探针 pair 对齐图。"""

    def forward(self, h, x, mask_ligand, batch):
        self.probe_pair_cache = None
        self._dbg_batch_ligand = None
        lig_idx, prot_idx = _extract_pl(h, x, mask_ligand, batch)
        if lig_idx.numel() > 0 and prot_idx.numel() > 0:
            self._dbg_batch_ligand = batch[lig_idx]
        return super().forward(h, x, mask_ligand, batch)


# ---- probed PCIM wrap ----

class PCIMProbedLayer(PCIMBaseLayer):
    def __init__(self, *args, use_pair_probe=True, pair_probe_heads=4, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_pair_probe = bool(use_pair_probe)
        self.pair_probe_heads = int(pair_probe_heads)
        if self.use_pair_probe:
            self._wrap_pair_probes()

    def _wrap_pair_probes(self):
        d = self.hidden_dim
        heads = self.pair_probe_heads
        if self.atom_pair_pp_gnn is not None:
            self.atom_pair_pp_gnn = ProbedPairGNN(self.atom_pair_pp_gnn, d, heads)
        if self.res_pair_pp_gnn is not None:
            self.res_pair_pp_gnn = ProbedPairGNN(self.res_pair_pp_gnn, d, heads)
        if self.atom_interaction_hgnn is not None:
            self.atom_interaction_hgnn = ProbedHypergraphGNN(
                self.atom_interaction_hgnn, d, heads)
        if self.res_interaction_hgnn is not None:
            self.res_interaction_hgnn = ProbedHypergraphGNN(
                self.res_interaction_hgnn, d, heads)

# ---- public layer ----

class PCIMInteractionLayer(DbgBatchLigandMixin, PCIMProbedLayer):
    """PCIM 旁路；``writeback`` 控制是否残差回 ``h``（两种模式都 cache ``h_pair``）。"""

    def __init__(self, *args, writeback: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.writeback = bool(writeback)
        self.probe_pair_cache = None
        if self.atom_pair_pp_gnn is not None:
            self.atom_pair_pp_gnn = ProbePairCacheWrap(self.atom_pair_pp_gnn, self)

    def forward(self, h, x, mask_ligand, batch):
        self.probe_pair_cache = None
        self._dbg_batch_ligand = None
        if not self.enabled or not (self.pocket_meta or {}).get("enabled", True):
            return h, x
        if not self._use_atom() and not self._use_res():
            return h, x

        lig_idx, prot_idx = _extract_pl(h, x, mask_ligand, batch)
        if lig_idx.numel() == 0 or prot_idx.numel() == 0:
            return h, x
        # 供 ProbePairCacheWrap 对齐 pair_batch（多图 batch）
        self._dbg_batch_ligand = batch[lig_idx]

        # PCIM+probe 更新原子 h；ProbePairCacheWrap 仍会写入 cache
        if self.writeback:
            return PCIMProbedLayer.forward(self, h, x, mask_ligand, batch)

        ligand_h, protein_h = h[lig_idx], h[prot_idx]
        ligand_pos, protein_pos = x[lig_idx], x[prot_idx]
        batch_ligand, batch_protein = batch[lig_idx], batch[prot_idx]
        residue_id_local = self._align_residue_ids(prot_idx, batch, h.size(0))
        protein_atom_name = (self.pocket_meta or {}).get("protein_atom_name", None)

        if self._use_atom():
            _ = self._atom_stage(
                ligand_h, protein_h, ligand_pos, protein_pos,
                batch_ligand, batch_protein,
            )
        if self._use_res():
            _ = self._res_stage(
                ligand_h, protein_h, ligand_pos, protein_pos,
                batch_ligand, batch_protein,
                residue_id_local, protein_atom_name,
            )

        unused = (
            self._zero_unused(self.atom_pair_pp_gnn)
            + self._zero_unused(self.atom_interaction_hgnn)
            + self._zero_unused(self.res_pair_pp_gnn)
            + self._zero_unused(self.res_interaction_hgnn)
            + self._zero_unused(self.residue_sag_pool)
            + self._zero_unused(self.interaction_gnn_pcim)
            + self._zero_unused(self.atom_interaction_gnn_readout)
            + self._zero_unused(self.res_interaction_gnn_readout)
            + self._zero_unused(self.atom_interaction_gnn_readout_l)
            + self._zero_unused(self.atom_interaction_gnn_readout_r)
            + self._zero_unused(self.res_interaction_gnn_readout_l)
            + self._zero_unused(self.res_interaction_gnn_readout_r)
        )
        if isinstance(unused, torch.Tensor):
            h = h + unused
        h = h + self.interaction_mp["h_gate"] * 0
        if self.stage_mix_gate:
            h = h + self.interaction_mp["atom_h_gate"] * 0
            h = h + self.interaction_mp["res_h_gate"] * 0
        return h, x



