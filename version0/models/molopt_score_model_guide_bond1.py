"""guide_bond1：在 guide_bond 主干上接入 PCIM + phore4_9/bond7 相互作用旁路。

不修改 guide_bond / pair1 源码；本文件只替换 refine_net，并在 forward
前注入口袋残基元信息。

训练 / 采样仍走原接口：
  python scripts/train_vpflow_guide_ba_ddp.py \\
    --config configs/training_guide_bond1.yml --model_variant guide_bond1
  python scripts/sample_flow_VP_guide_bond_lj_safe.py \\
    --config configs/training_guide_bond1.yml --model_variant guide_bond1
"""

from models.molopt_score_model_guide_bond import ScorePosNet3D_guided_flow as _GuideBondScore
from models.uni_transformer_bond1 import UniTransformerO2TwoUpdateGeneralBond1


class ScorePosNet3D_guided_flow(_GuideBondScore):
    def __init__(self, config, protein_atom_feature_dim, ligand_atom_feature_dim,
                 ligand_edge_feature_dim, device=None):
        super().__init__(
            config, protein_atom_feature_dim, ligand_atom_feature_dim,
            ligand_edge_feature_dim, device=device,
        )
        self.refine_net = UniTransformerO2TwoUpdateGeneralBond1.from_config(config)
        self._use_interaction_mp = bool(getattr(config, 'use_interaction_mp', True))
        self.refine_net.use_interaction_mp = self._use_interaction_mp

    @property
    def use_interaction_mp(self):
        return bool(getattr(self.refine_net, 'use_interaction_mp', True))

    @use_interaction_mp.setter
    def use_interaction_mp(self, enabled):
        enabled = bool(enabled)
        self._use_interaction_mp = enabled
        if hasattr(self, 'refine_net'):
            self.refine_net.use_interaction_mp = enabled
            self.refine_net.set_pocket_meta(getattr(self.refine_net, 'pocket_meta', {}))

    def _merge_pocket_meta(
        self, batch_protein, protein_residue_id_global=None, protein_atom_name=None,
    ):
        meta = dict(getattr(self.refine_net, 'pocket_meta', {}) or {})
        if protein_residue_id_global is not None:
            meta['protein_residue_id_global'] = protein_residue_id_global
        if protein_atom_name is not None:
            meta['protein_atom_name'] = protein_atom_name
        meta['batch_protein'] = batch_protein
        meta['enabled'] = self.use_interaction_mp
        self.refine_net.set_pocket_meta(meta)

    def get_VP_ba_loss(
        self, protein_pos, protein_v, batch_protein,
        ligand_pos, ligand_v, affinity, batch_ligand,
        ligand_bond_index, f_edge_index, f_edge_attr, f_edge_attr_batch,
        time_step=None,
        protein_residue_id_global=None, protein_atom_name=None, **kwargs,
    ):
        # 父类 get_VP_ba_loss 不会把残基字段传给 forward；这里先注入。
        self._merge_pocket_meta(
            batch_protein, protein_residue_id_global, protein_atom_name,
        )
        return super().get_VP_ba_loss(
            protein_pos, protein_v, batch_protein,
            ligand_pos, ligand_v, affinity, batch_ligand,
            ligand_bond_index, f_edge_index, f_edge_attr, f_edge_attr_batch,
            time_step=time_step,
        )

    def forward(
        self, protein_pos, protein_v, batch_protein, init_ligand_pos, init_ligand_v,
        batch_ligand, ligand_edge_feat=None, ligand_edge_index=None,
        ligand_edge_batch=None, time_step=None, return_all=False, fix_x=False,
        protein_element=None, protein_residue_id_global=None, protein_atom_name=None,
        **kwargs,
    ):
        self._merge_pocket_meta(
            batch_protein, protein_residue_id_global, protein_atom_name,
        )
        return super().forward(
            protein_pos, protein_v, batch_protein, init_ligand_pos, init_ligand_v,
            batch_ligand, ligand_edge_feat=ligand_edge_feat,
            ligand_edge_index=ligand_edge_index, ligand_edge_batch=ligand_edge_batch,
            time_step=time_step, return_all=return_all, fix_x=fix_x,
            protein_element=protein_element,
            protein_residue_id_global=protein_residue_id_global,
            protein_atom_name=protein_atom_name, **kwargs,
        )
