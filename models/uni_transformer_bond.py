"""
键扩散 + PCIM/probe 相互作用旁路。
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_softmax, scatter_sum
from torch_geometric.nn import radius_graph, knn_graph
from torch_sparse import SparseTensor
from models.common import (
    GaussianSmearing, MLP, AngularEncoding, batch_hybrid_edge_connection,
    outer_product, get_direction_feat,
)
from models.pcim_interaction import PCIMInteractionLayer, collect_last_probe_pair_cache


class NodeUpdateLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_heads, edge_feat_dim,
                 act_fn='relu', norm=True, out_fc=True, direction_match=False):
        super().__init__()
        self.input_dim = input_dim
        # print('input_dim:', input_dim)
        self.hidden_dim = hidden_dim
        # print('hidden_dim:', hidden_dim)
        self.output_dim = output_dim
        # print('output_dim:', output_dim)
        self.n_heads = n_heads
        self.act_fn = act_fn
        self.edge_feat_dim = edge_feat_dim
        # print('edge_feat_dim:', edge_feat_dim)
        # self.r_feat_dim = r_feat_dim
        self.out_fc = out_fc

        # attention key func
        kv_input_dim = input_dim * 2 + edge_feat_dim
        kv_input_dim = kv_input_dim + 9 if direction_match else kv_input_dim
        # print('kv_input_dim:', kv_input_dim)
        self.hk_func = MLP(kv_input_dim, output_dim, hidden_dim, norm=norm, act_fn=act_fn)

        # attention value func
        self.hv_func = MLP(kv_input_dim, output_dim, hidden_dim, norm=norm, act_fn=act_fn)

        # attention query func
        self.hq_func = MLP(input_dim, output_dim, hidden_dim, norm=norm, act_fn=act_fn)

        if self.out_fc:
            self.node_output = MLP(2 * hidden_dim, hidden_dim, hidden_dim, norm=norm, act_fn=act_fn)

    def forward(self, h, edge_feat, edge_index, e_w=None):
        N = h.size(0)
        src, dst = edge_index
        hi, hj = h[dst], h[src]

        # multi-head attention
        kv_input = torch.cat([edge_feat, hi, hj], -1)
        # print(edge_feat.shape)
        # print(hi.shape)
        # print(kv_input.shape)

        # compute k
        k = self.hk_func(kv_input).view(-1, self.n_heads, self.output_dim // self.n_heads)

        # compute v
        v = self.hv_func(kv_input)
        e_w = e_w.view(-1, 1) if e_w is not None else 1.
        v = v * e_w

        v = v.view(-1, self.n_heads, self.output_dim // self.n_heads)

        # compute q
        q = self.hq_func(h).view(-1, self.n_heads, self.output_dim // self.n_heads)

        # compute attention weights
        alpha = scatter_softmax((q[dst] * k / np.sqrt(k.shape[-1])).sum(-1), dst, dim=0)  # [num_edges, n_heads]

        # perform attention-weighted message-passing
        m = alpha.unsqueeze(-1) * v  # (E, heads, H_per_head)
        output = scatter_sum(m, dst, dim=0, dim_size=N)  # (N, heads, H_per_head)
        output = output.view(-1, self.output_dim)
        if self.out_fc:
            output = self.node_output(torch.cat([output, h], -1))

        # output = output + h
        return output


class BondUpdateLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_heads, norm=True, act_fn='relu', include_h_node=False):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_heads = n_heads

        self.distance_expansion = GaussianSmearing()
        self.angle_expansion = AngularEncoding()
        # attention key func
        kv_input_dim = input_dim + 20 * 2 + self.angle_expansion.get_out_dim(1)
        q_input_dim = input_dim
        if include_h_node:
            kv_input_dim += input_dim * 2
            q_input_dim += input_dim

        self.hk_func = MLP(kv_input_dim, output_dim, hidden_dim, norm=norm, act_fn=act_fn)

        # attention value func
        self.hv_func = MLP(kv_input_dim, output_dim, hidden_dim, norm=norm, act_fn=act_fn)

        # attention query func
        self.hq_func = MLP(q_input_dim, output_dim, hidden_dim, norm=norm, act_fn=act_fn)
        self.include_h_node = include_h_node

    @staticmethod
    def triplets(edge_index, num_nodes):
        row, col = edge_index  # j->i

        value = torch.arange(row.size(0), device=row.device)
        adj_t = SparseTensor(row=col, col=row, value=value,
                             sparse_sizes=(num_nodes, num_nodes))
        adj_t_row = adj_t[row]
        num_triplets = adj_t_row.set_value(None).sum(dim=1).to(torch.long)

        # Node indices (k->j->i) for triplets.
        idx_i = col.repeat_interleave(num_triplets)
        idx_j = row.repeat_interleave(num_triplets)
        idx_k = adj_t_row.storage.col()
        mask = idx_i != idx_k  # Remove i == k triplets.
        idx_i, idx_j, idx_k = idx_i[mask], idx_j[mask], idx_k[mask]

        # Edge indices (k->j, j->i) for triplets.
        idx_kj = adj_t_row.storage.value()[mask]
        idx_ji = adj_t_row.storage.row()[mask]
        return col, row, idx_i, idx_j, idx_k, idx_kj, idx_ji

    def forward(self, h, h_bond, pos, bond_index):
        N, E = h.size(0), h_bond.size(0)
        i, j, idx_i, idx_j, idx_k, idx_kj, idx_ji = self.triplets(bond_index, num_nodes=N)

        # Calculate distances.
        dist = (pos[i] - pos[j]).pow(2).sum(dim=-1).sqrt()  # (E, )

        # Calculate angles.
        pos_i = pos[idx_i]
        pos_ji, pos_ki = pos[idx_j] - pos_i, pos[idx_k] - pos_i
        a = (pos_ji * pos_ki).sum(dim=-1)
        b = torch.cross(pos_ji, pos_ki).norm(dim=-1)
        angle = torch.atan2(b, a)  # (E3, )

        r_feat = self.distance_expansion(dist)  # (E, 20)
        a_feat = self.angle_expansion(angle)  # (E3, ?)

        # multi-head attention
        hi, hj, hk = h[idx_i], h[idx_j], h[idx_k]
        h_bond_kj, h_bond_ji = h_bond[idx_kj], h_bond[idx_ji]
        r_feat_kj, r_feat_ji = r_feat[idx_kj], r_feat[idx_ji]

        if self.include_h_node:
            kv_input = torch.cat([h_bond_kj, r_feat_kj, r_feat_ji, a_feat, hk, hj], -1)  # whether to include hk, hj
            q_input = torch.cat([h_bond_ji, hi], -1)  # whether to include hi
        else:
            kv_input = torch.cat([h_bond_kj, r_feat_kj, r_feat_ji, a_feat], -1)
            q_input = h_bond_ji

        # compute k, v, q
        k = self.hk_func(kv_input).view(-1, self.n_heads, self.output_dim // self.n_heads)
        v = self.hv_func(kv_input).view(-1, self.n_heads, self.output_dim // self.n_heads)
        q = self.hq_func(q_input).view(-1, self.n_heads, self.output_dim // self.n_heads)

        # compute attention weights
        alpha = scatter_softmax((q * k / np.sqrt(k.shape[-1])).sum(-1), idx_ji, dim=0)  # [E3, n_heads]

        # perform attention-weighted message-passing
        m = alpha.unsqueeze(-1) * v  # (E3, heads, H_per_head)
        output = scatter_sum(m, idx_ji, dim=0, dim_size=E)  # (E, heads, H_per_head)
        output = output.view(-1, self.output_dim)
        # output = output + h_bond
        return output


class PosUpdateLayer(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, n_heads, edge_feat_dim,
                 act_fn='relu', norm=True, direction_match=False):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.n_heads = n_heads
        self.edge_feat_dim = edge_feat_dim
        # self.r_feat_dim = r_feat_dim
        self.act_fn = act_fn

        kv_input_dim = input_dim * 2 + edge_feat_dim
        kv_input_dim = kv_input_dim + 9 if direction_match else kv_input_dim

        self.xk_func = MLP(kv_input_dim, output_dim, hidden_dim, norm=norm, act_fn=act_fn)
        self.xv_func = MLP(kv_input_dim, self.n_heads, hidden_dim, norm=norm, act_fn=act_fn)
        self.xq_func = MLP(input_dim, output_dim, hidden_dim, norm=norm, act_fn=act_fn)

    def forward(self, h, rel_x, edge_feat, edge_index, e_w=None):
        N = h.size(0)
        src, dst = edge_index
        hi, hj = h[dst], h[src]

        # multi-head attention
        kv_input = torch.cat([edge_feat, hi, hj], -1)

        k = self.xk_func(kv_input).view(-1, self.n_heads, self.output_dim // self.n_heads)
        v = self.xv_func(kv_input)
        e_w = e_w.view(-1, 1) if e_w is not None else 1.
        v = v * e_w

        v = v.unsqueeze(-1) * rel_x.unsqueeze(1)   # (xi - xj) [n_edges, n_heads, 3]
        q = self.xq_func(h).view(-1, self.n_heads, self.output_dim // self.n_heads)

        # Compute attention weights
        alpha = scatter_softmax((q[dst] * k / np.sqrt(k.shape[-1])).sum(-1), dst, dim=0)  # (E, heads)

        # Perform attention-weighted message-passing
        m = alpha.unsqueeze(-1) * v  # (E, heads, 3)
        output = scatter_sum(m, dst, dim=0, dim_size=N)  # (N, heads, 3)
        return output.mean(1)  # [num_nodes, 3]



class AttentionLayerO2TwoUpdateNodeGeneral(nn.Module):
    """Node → Bond → Pair(只改 h) → Pos。"""

    def __init__(self, hidden_dim, n_heads, num_r_gaussian, edge_feat_dim, act_fn='relu',
                 norm=True, r_min=0., r_max=10., include_h_node=False, x2h_out_fc=True,
                 direction_match=False, pair_layer=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.edge_feat_dim = edge_feat_dim
        self.num_r_gaussian = num_r_gaussian
        self.norm = norm
        self.act_fn = act_fn
        self.r_min, self.r_max = r_min, r_max
        self.x2h_out_fc = x2h_out_fc
        self.direction_match = direction_match
        self.pair_layer = pair_layer

        self.distance_expansion = GaussianSmearing(self.r_min, self.r_max, num_gaussians=num_r_gaussian)
        self.lin_node = nn.Linear(hidden_dim, hidden_dim)
        self.node_layer_with_edge = NodeUpdateLayer(
            hidden_dim, hidden_dim, hidden_dim, n_heads,
            edge_feat_dim=num_r_gaussian * edge_feat_dim + edge_feat_dim,
            act_fn=act_fn, norm=norm, out_fc=self.x2h_out_fc,
            direction_match=direction_match,
        )
        self.node_layer_with_bond = NodeUpdateLayer(
            hidden_dim, hidden_dim, hidden_dim, n_heads,
            edge_feat_dim=hidden_dim,
            act_fn=act_fn, norm=norm, out_fc=self.x2h_out_fc,
        )
        self.bond_layer = BondUpdateLayer(
            hidden_dim, hidden_dim, hidden_dim, n_heads,
            act_fn=act_fn, norm=norm, include_h_node=include_h_node,
        )
        self.pos_layer_with_edge = PosUpdateLayer(
            hidden_dim, hidden_dim, hidden_dim, n_heads,
            edge_feat_dim=num_r_gaussian * edge_feat_dim + edge_feat_dim,
            act_fn=act_fn, norm=norm, direction_match=direction_match,
        )
        self.pos_layer_with_bond = PosUpdateLayer(
            hidden_dim, hidden_dim, hidden_dim, n_heads,
            edge_feat_dim=hidden_dim,
            act_fn=act_fn, norm=norm,
        )
        if self.direction_match:
            self.dire_embedding = nn.Linear(3, 9)

    def forward(self, h, x, edge_attr, edge_index, h_bond, bond_index, mask_ligand,
                e_w=None, phore_norm=None, batch=None):
        src, dst = edge_index
        rel_x = x[dst] - x[src]
        dist = torch.norm(rel_x, p=2, dim=-1, keepdim=True)

        dist_feat = self.distance_expansion(dist)
        dist_feat = outer_product(edge_attr, dist_feat)
        edge_feat = torch.cat([dist_feat, edge_attr], dim=-1)
        if self.direction_match:
            dire_feat = get_direction_feat(
                x=x, phore_norm=phore_norm,
                edge_index=edge_index,
                mask_ligand=mask_ligand,
                batch=batch,
            )
            dire_feat = self.dire_embedding(dire_feat)
            edge_feat = torch.cat([edge_feat, dire_feat], dim=-1)

        new_h_with_edge = self.node_layer_with_edge(h, edge_feat, edge_index, e_w=e_w)
        new_h_with_bond = self.node_layer_with_bond(h, h_bond, bond_index)
        new_h_bond = h_bond + self.bond_layer(h, h_bond, x, bond_index)
        new_h = h + self.lin_node(new_h_with_edge + new_h_with_bond)

        if self.pair_layer is not None:
            new_h, x = self.pair_layer(new_h, x, mask_ligand, batch)

        delta_x_with_edge = self.pos_layer_with_edge(
            new_h, rel_x, edge_feat, edge_index, e_w=e_w,
        )
        bond_src, bond_dst = bond_index
        rel_bond_x = x[bond_dst] - x[bond_src]
        delta_x_with_bond = self.pos_layer_with_bond(
            new_h, rel_bond_x, new_h_bond, bond_index,
        )
        delta_x = delta_x_with_edge + delta_x_with_bond
        x = x + delta_x * mask_ligand[:, None]
        return new_h, new_h_bond, x


class UniTransformerO2TwoUpdateGeneral(nn.Module):
    """默认骨干：Node → Bond → PCIM+probe → Pos。"""

    def __init__(
        self, num_blocks, num_layers, hidden_dim, n_heads=1, k=32,
        num_r_gaussian=50, edge_feat_dim=4, act_fn='relu', norm=True,
        cutoff_mode='knn', use_global_ew=True,
        r_max=10., x2h_out_fc=True, h_node_in_bond_net=False, direction_match=False,
        use_pair_graph=True,
        pair_cutoff=6.0, pair_rbf_dim=16, pair_top_k=5, pair_drop_rate=0.1,
        pair_update_protein=True,
        use_atom_graph=True, use_atom_hypergraph=False,
        use_res_graph=False, use_res_hypergraph=False,
        stage_mode='serial',
        stage_mix_gate=False,
        pp_num_layers=2, hg_num_layers=2,
        pp_include_pocket=True, pp_backbone='gat',
        interaction_num_angle_bin=8, interaction_pp_edge_h_dim=32,
        residue_sag_ratio=0.5, residue_knn_k=-1, res_cutoff=None,
        readout_mode='attn',
        readout_share=True,
        protein_readout_scale=0.25,
        residue_writeback='broadcast',
        condition_pool='mean',
        pair_probe=True,
        pair_probe_heads=4,
        pair_writeback=True,
    ):
        pending = getattr(type(self), '_pending_probe', None)
        if pending is not None:
            pair_probe, pair_probe_heads, pair_writeback = pending

        super().__init__()
        self.num_blocks = num_blocks
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.num_r_gaussian = num_r_gaussian
        self.edge_feat_dim = edge_feat_dim
        self.act_fn = act_fn
        self.norm = norm
        self.cutoff_mode = cutoff_mode
        self.k = k
        self.r_max = r_max
        self.x2h_out_fc = x2h_out_fc
        self.h_node_in_bond_net = h_node_in_bond_net
        self.direction_match = direction_match
        self.use_global_ew = use_global_ew
        self.distance_expansion = GaussianSmearing(0., r_max, num_gaussians=num_r_gaussian)
        if self.use_global_ew:
            self.edge_pred_layer = MLP(num_r_gaussian, 1, hidden_dim)

        self.use_pair_graph = bool(use_pair_graph)
        self.use_interaction_mp = True
        self.pocket_meta = {}
        self.pair_probe = bool(pair_probe)
        self.pair_probe_heads = int(pair_probe_heads)
        self.pair_writeback = bool(pair_writeback)
        self._pcim_kwargs = dict(
            hidden_dim=hidden_dim,
            rbf_dim=pair_rbf_dim,
            cutoff=pair_cutoff,
            top_k=pair_top_k,
            drop_rate=pair_drop_rate,
            pp_num_layers=pp_num_layers,
            hg_num_layers=hg_num_layers,
            num_angle_bin=interaction_num_angle_bin,
            pp_edge_h_dim=interaction_pp_edge_h_dim,
            pp_backbone=pp_backbone,
            pp_include_pocket=pp_include_pocket,
            use_atom_graph=use_atom_graph,
            use_atom_hypergraph=use_atom_hypergraph,
            use_res_graph=use_res_graph,
            use_res_hypergraph=use_res_hypergraph,
            stage_mode=stage_mode,
            stage_mix_gate=stage_mix_gate,
            update_protein=pair_update_protein,
            residue_sag_ratio=residue_sag_ratio,
            residue_knn_k=residue_knn_k,
            res_cutoff=res_cutoff,
            readout_mode=readout_mode,
            readout_share=readout_share,
            protein_readout_scale=protein_readout_scale,
            residue_writeback=residue_writeback,
            condition_pool=condition_pool,
        )
        self.base_block = self._build_share_blocks()

    def __repr__(self):
        return (
            f'UniTransformerO2(num_blocks={self.num_blocks}, num_layers={self.num_layers}, '
            f'n_heads={self.n_heads}, act_fn={self.act_fn}, norm={self.norm}, '
            f'cutoff_mode={self.cutoff_mode}, pair_probe={self.pair_probe}, '
            f'pair_writeback={self.pair_writeback})'
        )

    @classmethod
    def from_config(cls, config):
        writeback = bool(getattr(config, 'pair_writeback', True))
        ix = getattr(config, 'interaction', None)
        if ix is not None and hasattr(ix, 'writeback'):
            writeback = bool(getattr(ix, 'writeback'))
        elif isinstance(ix, dict) and 'writeback' in ix:
            writeback = bool(ix['writeback'])
        cls._pending_probe = (
            bool(getattr(config, 'use_pair_probe', True)),
            int(getattr(config, 'pair_probe_heads', 4)),
            writeback,
        )
        try:
            return cls(
                num_blocks=config.num_blocks,
                num_layers=config.num_layers,
                hidden_dim=config.hidden_dim,
                n_heads=config.n_heads,
                k=config.knn,
                edge_feat_dim=4,
                num_r_gaussian=config.num_r_gaussian,
                act_fn=config.act_fn,
                norm=config.norm,
                cutoff_mode=config.cutoff_mode,
                r_max=config.r_max,
                x2h_out_fc=config.x2h_out_fc,
                h_node_in_bond_net=config.h_node_in_bond_net,
                direction_match=False,
                use_pair_graph=bool(getattr(config, 'use_pair_graph', True)),
                pair_cutoff=float(getattr(config, 'interaction_cutoff',
                                          getattr(config, 'pair_cutoff', 6.0))),
                pair_rbf_dim=int(getattr(config, 'interaction_rbf_dim',
                                         getattr(config, 'pair_rbf_dim', 16))),
                pair_top_k=int(getattr(config, 'interaction_top_k',
                                       getattr(config, 'pair_top_k', 5))),
                pair_drop_rate=float(getattr(config, 'drop_rate', 0.1)),
                pair_update_protein=bool(getattr(config, 'pair_update_protein', True)),
                use_atom_graph=bool(getattr(config, 'use_atom_graph', True)),
                use_atom_hypergraph=bool(getattr(config, 'use_atom_hypergraph', False)),
                use_res_graph=bool(getattr(config, 'use_res_graph', False)),
                use_res_hypergraph=bool(getattr(config, 'use_res_hypergraph', False)),
                stage_mode=str(getattr(config, 'interaction_stage_mode', 'serial')),
                stage_mix_gate=bool(getattr(config, 'interaction_stage_mix_gate', False)),
                pp_num_layers=int(getattr(config, 'interaction_pp_num_layers', 2)),
                hg_num_layers=int(getattr(config, 'interaction_hg_num_layers', 2)),
                pp_include_pocket=bool(getattr(config, 'interaction_pp_include_pocket', True)),
                pp_backbone=str(getattr(config, 'interaction_pp_backbone', 'gat')),
                interaction_num_angle_bin=int(getattr(config, 'interaction_num_angle_bin', 8)),
                interaction_pp_edge_h_dim=int(getattr(config, 'edge_h_dim', 32)),
                residue_sag_ratio=float(getattr(config, 'residue_sag_ratio', 0.5)),
                residue_knn_k=int(getattr(config, 'residue_knn_k', -1)),
                res_cutoff=getattr(config, 'interaction_res_cutoff', None),
                readout_mode=str(getattr(config, 'interaction_readout', 'attn')),
                readout_share=bool(getattr(config, 'interaction_readout_share', True)),
                protein_readout_scale=float(getattr(config, 'interaction_readout_protein_scale', 0.25)),
                residue_writeback=str(getattr(config, 'residue_writeback', 'broadcast')),
                condition_pool=str(getattr(config, 'condition_pool', 'mean')),
            )
        finally:
            cls._pending_probe = None

    def set_pocket_meta(self, meta):
        self.pocket_meta = dict(meta or {})
        enabled = bool(getattr(self, 'use_interaction_mp', True))
        self.pocket_meta['enabled'] = enabled and self.pocket_meta.get('enabled', True)
        for layer in self.base_block:
            pair_layer = getattr(layer, 'pair_layer', None)
            if pair_layer is None:
                continue
            pair_layer.pocket_meta = self.pocket_meta
            pair_layer.enabled = enabled

    def _build_share_blocks(self):
        probe = bool(getattr(self, 'pair_probe', True))
        heads = int(getattr(self, 'pair_probe_heads', 4))
        writeback = bool(getattr(self, 'pair_writeback', False))
        base_block = []
        for _ in range(self.num_layers):
            pair_layer = None
            if self.use_pair_graph:
                pair_layer = PCIMInteractionLayer(
                    **self._pcim_kwargs,
                    use_pair_probe=probe,
                    pair_probe_heads=heads,
                    writeback=writeback,
                )
            base_block.append(AttentionLayerO2TwoUpdateNodeGeneral(
                self.hidden_dim, self.n_heads, self.num_r_gaussian, self.edge_feat_dim,
                act_fn=self.act_fn, norm=self.norm, r_max=self.r_max,
                x2h_out_fc=self.x2h_out_fc, include_h_node=self.h_node_in_bond_net,
                direction_match=self.direction_match, pair_layer=pair_layer,
            ))
        return nn.ModuleList(base_block)

    def last_probe_pair_cache(self):
        return collect_last_probe_pair_cache(self)

    def _connect_edge(self, x, mask_ligand, batch):
        if self.cutoff_mode == 'radius':
            edge_index = radius_graph(x, r=self.r, batch=batch, flow='source_to_target')
        elif self.cutoff_mode == 'knn':
            edge_index = knn_graph(x, k=self.k, batch=batch, flow='source_to_target')
        elif self.cutoff_mode == 'hybrid':
            edge_index = batch_hybrid_edge_connection(
                x, k=self.k, mask_ligand=mask_ligand, batch=batch, add_p_index=True)
        else:
            raise ValueError(f'Not supported cutoff mode: {self.cutoff_mode}')
        return edge_index

    def _build_edge_type(self, edge_index, mask_ligand, decomp_group_idx=None):
        src, dst = edge_index
        edge_type = torch.zeros(len(src)).to(edge_index)
        n_src = mask_ligand[src] == 1
        n_dst = mask_ligand[dst] == 1
        edge_type[n_src & n_dst] = 0
        edge_type[n_src & ~n_dst] = 1
        edge_type[~n_src & n_dst] = 2
        edge_type[~n_src & ~n_dst] = 3
        edge_type = F.one_hot(edge_type, num_classes=4)
        if decomp_group_idx is not None:
            decomp_type = torch.zeros(len(src)).to(edge_index)
            g_src = decomp_group_idx[src]
            g_dst = decomp_group_idx[dst]
            decomp_type[g_src == g_dst] = 1
            decomp_type = F.one_hot(decomp_type, num_classes=2)
            edge_type = torch.cat([edge_type, decomp_type], dim=-1)
        return edge_type

    def forward(self, h, x, bond_index, h_bond, mask_ligand, batch,
                return_all=False, fix_x=False):
        self.set_pocket_meta(getattr(self, 'pocket_meta', {}))
        all_x = [x]
        all_h = [h]
        all_h_bond = [h_bond]

        for _ in range(self.num_blocks):
            edge_index = self._connect_edge(x, mask_ligand, batch)
            edge_type = self._build_edge_type(edge_index, mask_ligand)
            src, dst = edge_index
            if self.use_global_ew:
                dist = torch.norm(x[dst] - x[src], p=2, dim=-1, keepdim=True)
                dist_feat = self.distance_expansion(dist)
                logits = self.edge_pred_layer(dist_feat)
                e_w = torch.sigmoid(logits)
            else:
                e_w = None

            for layer in self.base_block:
                h, h_bond, x = layer(
                    h, x, edge_type, edge_index, h_bond, bond_index, mask_ligand,
                    e_w=e_w, phore_norm=None, batch=batch,
                )
            all_x.append(x)
            all_h.append(h)
            all_h_bond.append(h_bond)

        outputs = {'x': x, 'h': h, 'h_bond': h_bond}
        if return_all:
            outputs.update({'all_x': all_x, 'all_h': all_h, 'all_h_bond': all_h_bond})
        return outputs
