"""Interaction logits on bond4 last-layer ``h_pair`` (no write-back).

``h_pair`` itself comes from ``UniTransformerO2TwoUpdateGeneralBond4`` /
``Bond4PredictOnlyPCIMInteractionLayer`` probe cache — this module only
projects to type logits and defines sparse BCE vs dense ProLIF labels.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class InteractionLogitsHead(nn.Module):
    """``h_pair [n_pair, d] → logits [n_pair, n_types]``."""

    def __init__(self, pair_dim: int, n_types: int, dropout: float = 0.0):
        super().__init__()
        self.n_types = int(n_types)
        self.proj = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Dropout(dropout),
            nn.Linear(pair_dim, n_types),
        )

    def forward(self, h_pair: torch.Tensor) -> torch.Tensor:
        if h_pair is None or h_pair.numel() == 0:
            d = self.proj[-1].out_features
            device = next(self.parameters()).device
            return torch.zeros(0, d, device=device)
        return self.proj(h_pair)


def gather_pair_labels(
    interaction_arrs: Sequence[torch.Tensor],
    atomi: torch.Tensor,
    atomj: torch.Tensor,
    pair_batch: torch.Tensor,
    batch_ligand: torch.Tensor,
    batch_protein: torch.Tensor,
) -> torch.Tensor:
    """Gather dense ``[Nl,Np,Nt]`` labels for selected pairs → ``[n_pair, Nt]``.

    ``atomi`` / ``atomj`` index into concatenated ligand / protein atom lists
    (same convention as ``build_atom_pair_nodes`` / bond4 cache).
    """
    if atomi.numel() == 0:
        nt = int(torch.as_tensor(interaction_arrs[0]).shape[-1]) if interaction_arrs else 0
        return atomi.new_zeros(0, nt)

    device = atomi.device
    n_graph = int(pair_batch.max().item()) + 1
    lig_local = torch.zeros_like(batch_ligand)
    prot_local = torch.zeros_like(batch_protein)
    for g in range(n_graph):
        lm = batch_ligand == g
        pm = batch_protein == g
        lig_local[lm] = torch.arange(int(lm.sum()), device=device)
        prot_local[pm] = torch.arange(int(pm.sum()), device=device)

    li = lig_local[atomi]
    pj = prot_local[atomj]
    nt = int(torch.as_tensor(interaction_arrs[0]).shape[-1])
    out = atomi.new_zeros(atomi.numel(), nt, dtype=torch.float32)
    for g in range(n_graph):
        m = pair_batch == g
        if not bool(m.any()):
            continue
        arr = interaction_arrs[g]
        if not torch.is_tensor(arr):
            arr = torch.as_tensor(arr)
        arr = arr.to(device=device)
        out[m] = arr[li[m], pj[m]].float()
    return out


def sparse_interaction_bce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(
        logits, labels.float(), pos_weight=pos_weight
    )


# Back-compat alias used by older imports
InteractionPairHead = InteractionLogitsHead
