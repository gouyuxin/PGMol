"""guide_bond1：PCIM 相互作用旁路插在每一层 Node/Bond 之后、Pos 之前。

复用 pair1 的 Attention 层顺序；pair 层换成 Bond1PCIMInteractionLayer。
每层独立 h_gate，控制该层写回强度。
"""

import torch.nn as nn

from models.bond1_pcim_interaction import Bond1PCIMInteractionLayer
from models.uni_transformer_bond import UniTransformerO2TwoUpdateGeneral
from models.uni_transformer_bond_pair1 import AttentionLayerO2TwoUpdateNodeGeneralPair1


class UniTransformerO2TwoUpdateGeneralBond1(UniTransformerO2TwoUpdateGeneral):
    def __init__(
        self, num_blocks, num_layers, hidden_dim, n_heads=1, k=32,
        num_r_gaussian=50, edge_feat_dim=4, act_fn='relu', norm=True,
        cutoff_mode='knn', use_global_ew=True,
        r_max=10., x2h_out_fc=True, h_node_in_bond_net=False, direction_match=False,
        use_pair_graph=True,
        pair_cutoff=6.0, pair_rbf_dim=16, pair_top_k=5, pair_drop_rate=0.1,
        pair_update_protein=True,
        use_atom_graph=True, use_atom_hypergraph=False,
        use_res_graph=False, use_res_hypergraph=True,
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
    ):
        self.use_pair_graph = bool(use_pair_graph)
        self.use_interaction_mp = True
        self.pocket_meta = {}
        self._bond1_kwargs = dict(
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
        super().__init__(
            num_blocks=num_blocks, num_layers=num_layers, hidden_dim=hidden_dim,
            n_heads=n_heads, k=k, num_r_gaussian=num_r_gaussian,
            edge_feat_dim=edge_feat_dim, act_fn=act_fn, norm=norm,
            cutoff_mode=cutoff_mode, use_global_ew=use_global_ew,
            r_max=r_max, x2h_out_fc=x2h_out_fc,
            h_node_in_bond_net=h_node_in_bond_net, direction_match=direction_match,
        )

    @classmethod
    def from_config(cls, config):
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
            use_res_hypergraph=bool(getattr(config, 'use_res_hypergraph', True)),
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
        base_block = []
        for _ in range(self.num_layers):
            pair_layer = None
            if self.use_pair_graph:
                pair_layer = Bond1PCIMInteractionLayer(**self._bond1_kwargs)
            base_block.append(AttentionLayerO2TwoUpdateNodeGeneralPair1(
                self.hidden_dim, self.n_heads, self.num_r_gaussian, self.edge_feat_dim,
                act_fn=self.act_fn, norm=self.norm, r_max=self.r_max,
                x2h_out_fc=self.x2h_out_fc, include_h_node=self.h_node_in_bond_net,
                direction_match=self.direction_match, pair_layer=pair_layer,
            ))
        return nn.ModuleList(base_block)

    def forward(self, h, x, bond_index, h_bond, mask_ligand, batch,
                return_all=False, fix_x=False):
        self.set_pocket_meta(getattr(self, 'pocket_meta', {}))
        return super().forward(
            h, x, bond_index, h_bond, mask_ligand, batch,
            return_all=return_all, fix_x=fix_x,
        )
