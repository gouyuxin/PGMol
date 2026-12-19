"""bond4 PCIM + pair probe；可选是否写回原子 ``h``，始终 cache 最后一层 ``h_pair``。

层内：Node → Bond → 旁路 → Pos（由 pair1 AttentionLayer 编排）。

- ``writeback=True``（默认，对齐原始 bond4）：旁路 Δh 残差回原子特征
- ``writeback=False``：只跑旁路并 cache ``h_pair``，不改节点 ``h``
"""

from __future__ import annotations

import torch

from models.bond4_pcim_interaction import Bond4PCIMInteractionLayer
from models.bond5_dbg_common import DbgBatchLigandMixin, ProbePairCacheWrap
from models.pair_interaction_graph import _extract_pl


class Bond4PredictOnlyPCIMInteractionLayer(DbgBatchLigandMixin, Bond4PCIMInteractionLayer):
    """bond4 旁路；``writeback`` 控制是否残差回 ``h``（两种模式都 cache ``h_pair``）。"""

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

        # 与原始 bond4 一致：PCIM+probe 更新原子 h；ProbePairCacheWrap 仍会写入 cache
        if self.writeback:
            return Bond4PCIMInteractionLayer.forward(self, h, x, mask_ligand, batch)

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
