"""guide_bond_pair1：pair 插在 Node/Bond 之后、Pos 之前。

相对 guide_bond_pair：
  - 不再挂在整层 AttentionLayer 外面
  - pair 只改原子特征（pair_update_x=False），坐标交给随后的 PosUpdate
  - 同时回写口袋原子特征（pair_update_protein=True）
"""

import torch
import torch.nn as nn

from models.common import get_direction_feat, outer_product
from models.pair_interaction_graph import PairInteractionLayer
from models.uni_transformer_bond import (
    AttentionLayerO2TwoUpdateNodeGeneral,
    UniTransformerO2TwoUpdateGeneral,
)


class AttentionLayerO2TwoUpdateNodeGeneralPair1(AttentionLayerO2TwoUpdateNodeGeneral):
    """一层原子更新：Node → Bond → Pair(只改 h) → Pos。"""

    def __init__(self, hidden_dim, n_heads, num_r_gaussian, edge_feat_dim, act_fn='relu',
                 norm=True, r_min=0., r_max=10., include_h_node=False, x2h_out_fc=True,
                 direction_match=False, pair_layer=None):
        super().__init__(
            hidden_dim=hidden_dim, n_heads=n_heads, num_r_gaussian=num_r_gaussian,
            edge_feat_dim=edge_feat_dim, act_fn=act_fn, norm=norm,
            r_min=r_min, r_max=r_max, include_h_node=include_h_node,
            x2h_out_fc=x2h_out_fc, direction_match=direction_match,
        )
        self.pair_layer = pair_layer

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

        # pair：用当前 x 建 6Å 图，回写配体+口袋 h；不改 x，避免和下面 rel_x 错位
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


class UniTransformerO2TwoUpdateGeneralPair1(UniTransformerO2TwoUpdateGeneral):
    def __init__(
        self, num_blocks, num_layers, hidden_dim, n_heads=1, k=32,
        num_r_gaussian=50, edge_feat_dim=4, act_fn='relu', norm=True,
        cutoff_mode='knn', use_global_ew=True,
        r_max=10., x2h_out_fc=True, h_node_in_bond_net=False, direction_match=False,
        use_pair_graph=True, use_slot=False,
        pair_cutoff=6.0, pair_rbf_dim=16, pair_top_k=16, pair_num_mp=2,
        pair_num_slots=8, pair_slot_iters=3, pair_drop_rate=0.0,
        pair_update_protein=True, pair_update_x=False,
        pair_share_parallel=False,
    ):
        self.use_pair_graph = bool(use_pair_graph)
        self.use_slot = bool(use_slot)
        self._pair_layer_kwargs = dict(
            hidden_dim=hidden_dim,
            rbf_dim=pair_rbf_dim,
            cutoff=pair_cutoff,
            top_k=pair_top_k,
            num_mp=pair_num_mp,
            use_slot=self.use_slot,
            num_slots=pair_num_slots,
            slot_iters=pair_slot_iters,
            drop_rate=pair_drop_rate,
            update_protein=True,
            update_x=False,
            share_parallel=pair_share_parallel,
        )
        super().__init__(
            num_blocks=num_blocks, num_layers=num_layers, hidden_dim=hidden_dim,
            n_heads=n_heads, k=k, num_r_gaussian=num_r_gaussian,
            edge_feat_dim=edge_feat_dim, act_fn=act_fn, norm=norm,
            cutoff_mode=cutoff_mode, use_global_ew=use_global_ew,
            r_max=r_max, x2h_out_fc=x2h_out_fc,
            h_node_in_bond_net=h_node_in_bond_net, direction_match=direction_match,
        )

    def _build_share_blocks(self):
        base_block = []
        for _ in range(self.num_layers):
            pair_layer = None
            if self.use_pair_graph:
                pair_layer = PairInteractionLayer(**self._pair_layer_kwargs)
            base_block.append(AttentionLayerO2TwoUpdateNodeGeneralPair1(
                self.hidden_dim, self.n_heads, self.num_r_gaussian, self.edge_feat_dim,
                act_fn=self.act_fn, norm=self.norm, r_max=self.r_max,
                x2h_out_fc=self.x2h_out_fc, include_h_node=self.h_node_in_bond_net,
                direction_match=self.direction_match, pair_layer=pair_layer,
            ))
        return nn.ModuleList(base_block)
