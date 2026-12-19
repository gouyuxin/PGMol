"""guide_bond4 + ProLIF predict-interactions。

层内：Node → Bond → PCIM+pair-probe（默认不写回 h）→ Pos；
取最后一层 ``h_pair`` → ``InteractionLogitsHead`` → 稀疏 BCE。

训练 / 采样：
  python scripts/train_vpflow_guide_ba_ddp.py \\
    --config configs/training_guide_bond4.yml --model_variant guide_bond4
  python scripts/sample_flow_VP_guide_bond_lj_safe.py \\
    --config configs/training_guide_bond4.yml --model_variant guide_bond4
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch

from models.interaction_pair_head import (
    InteractionLogitsHead,
    gather_pair_labels,
    sparse_interaction_bce,
)
from models.molopt_score_model_guide_bond1 import (
    ScorePosNet3D_guided_flow as _GuideBond1Score,
)
from models.uni_transformer_bond4 import UniTransformerO2TwoUpdateGeneralBond4
from utils.interactions.types import DEFAULT_PROLIF_INTERACTIONS


def _as_dict(obj) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "items"):
        try:
            return dict(obj.items())
        except Exception:
            pass
    out = {}
    for k in dir(obj):
        if k.startswith("_"):
            continue
        try:
            out[k] = getattr(obj, k)
        except Exception:
            pass
    return out


class ScorePosNet3D_guided_flow(_GuideBond1Score):
    def __init__(
        self,
        config,
        protein_atom_feature_dim,
        ligand_atom_feature_dim,
        ligand_edge_feature_dim,
        device=None,
    ):
        # merge interaction.* → flat attrs used by UniT.from_config
        ix = _as_dict(getattr(config, "interaction", None))
        if ix:
            # writeback: True=写回原子 h（原始 bond4）；False=只预测不写回
            if "writeback" in ix:
                setattr(config, "pair_writeback", bool(ix["writeback"]))
            elif not hasattr(config, "pair_writeback"):
                setattr(config, "pair_writeback", True)
            if "use_pair_probe" in ix:
                setattr(config, "use_pair_probe", bool(ix["use_pair_probe"]))
            if "pair_probe_heads" in ix:
                setattr(config, "pair_probe_heads", int(ix["pair_probe_heads"]))
            for k_src, k_dst in (
                ("cutoff", "interaction_cutoff"),
                ("top_k", "interaction_top_k"),
                ("rbf_dim", "interaction_rbf_dim"),
            ):
                if k_src in ix:
                    setattr(config, k_dst, ix[k_src])
            setattr(config, "use_pair_graph", True)

        super().__init__(
            config,
            protein_atom_feature_dim,
            ligand_atom_feature_dim,
            ligand_edge_feature_dim,
            device=device,
        )
        self.refine_net = UniTransformerO2TwoUpdateGeneralBond4.from_config(config)
        self._use_interaction_mp = bool(getattr(config, "use_interaction_mp", True))
        self.refine_net.use_interaction_mp = self._use_interaction_mp

        types = list(ix.get("interaction_types") or []) or list(
            DEFAULT_PROLIF_INTERACTIONS
        )
        self.interaction_types = types
        self.n_interaction_types = len(types)
        self.loss_interaction_weight = float(ix.get("loss_interaction_weight", 1.0))
        mode = str(ix.get("mode", "predict")).lower()
        enabled = bool(ix.get("enabled", True))
        self.predict_interactions = enabled and mode in ("predict", "both")

        if self.predict_interactions:
            self.interaction_logits_head = InteractionLogitsHead(
                pair_dim=int(getattr(config, "hidden_dim", 128)),
                n_types=self.n_interaction_types,
                dropout=float(ix.get("dropout", 0.0)),
            )
        else:
            self.interaction_logits_head = None

    def get_VP_ba_loss(
        self,
        protein_pos,
        protein_v,
        batch_protein,
        ligand_pos,
        ligand_v,
        affinity,
        batch_ligand,
        ligand_bond_index,
        f_edge_index,
        f_edge_attr,
        f_edge_attr_batch,
        time_step=None,
        protein_residue_id_global=None,
        protein_atom_name=None,
        interaction_arrs: Optional[Sequence] = None,
        interaction_valid: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        results = super().get_VP_ba_loss(
            protein_pos,
            protein_v,
            batch_protein,
            ligand_pos,
            ligand_v,
            affinity,
            batch_ligand,
            ligand_bond_index,
            f_edge_index,
            f_edge_attr,
            f_edge_attr_batch,
            time_step=time_step,
            protein_residue_id_global=protein_residue_id_global,
            protein_atom_name=protein_atom_name,
        )

        device = ligand_pos.device
        loss_ix = ligand_pos.new_zeros(())
        interaction_logits = None

        if (
            self.predict_interactions
            and self.interaction_logits_head is not None
            and interaction_arrs is not None
            and hasattr(self.refine_net, "last_probe_pair_cache")
        ):
            cache = self.refine_net.last_probe_pair_cache()
            if cache is not None and cache.get("h_pair") is not None:
                h_pair = cache["h_pair"]
                atomi = cache["atomi"]
                atomj = cache["atomj"]
                pair_batch = cache["pair_batch"]
                interaction_logits = self.interaction_logits_head(h_pair)
                # keep head in graph even if no valid labels
                loss_ix = interaction_logits.sum() * 0.0

                if interaction_valid is None:
                    interaction_valid = torch.tensor(
                        [a is not None for a in interaction_arrs],
                        device=device,
                        dtype=torch.bool,
                    )
                else:
                    interaction_valid = interaction_valid.to(device=device).bool()

                if interaction_logits.numel() > 0 and bool(interaction_valid.any()):
                    keep = interaction_valid[pair_batch]
                    if bool(keep.any()):
                        logits_k = interaction_logits[keep]
                        atomi_k = atomi[keep]
                        atomj_k = atomj[keep]
                        pair_batch_k = pair_batch[keep]
                        arrs: List[torch.Tensor] = []
                        for g, a in enumerate(interaction_arrs):
                            if a is None or not bool(interaction_valid[g]):
                                arrs.append(
                                    torch.zeros(
                                        1,
                                        1,
                                        self.n_interaction_types,
                                        device=device,
                                    )
                                )
                            else:
                                arrs.append(a.to(device=device))
                        labels = gather_pair_labels(
                            arrs,
                            atomi_k,
                            atomj_k,
                            pair_batch_k,
                            batch_ligand,
                            batch_protein,
                        )
                        if labels.size(-1) == self.n_interaction_types:
                            loss_ix = sparse_interaction_bce(logits_k, labels)

        results["loss_interaction"] = (
            loss_ix.detach() if torch.is_tensor(loss_ix) else loss_ix
        )
        results["interaction_logits"] = interaction_logits
        if self.predict_interactions:
            results["loss"] = results["loss"] + self.loss_interaction_weight * loss_ix
        return results
