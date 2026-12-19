"""guide_bond4 相互作用旁路：bond1 的 PCIM + 图/超图，pair 上加历史探针。

不改 bond1_pcim_interaction.py；本层继承后包装 GraphPep / 超图。
"""

from __future__ import annotations

from models.bond1_pcim_interaction import Bond1PCIMInteractionLayer
from models.bond4_pair_probe import Bond4ProbedHypergraphGNN, Bond4ProbedPairGNN


class Bond4PCIMInteractionLayer(Bond1PCIMInteractionLayer):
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
            self.atom_pair_pp_gnn = Bond4ProbedPairGNN(self.atom_pair_pp_gnn, d, heads)
        if self.res_pair_pp_gnn is not None:
            self.res_pair_pp_gnn = Bond4ProbedPairGNN(self.res_pair_pp_gnn, d, heads)
        if self.atom_interaction_hgnn is not None:
            self.atom_interaction_hgnn = Bond4ProbedHypergraphGNN(
                self.atom_interaction_hgnn, d, heads)
        if self.res_interaction_hgnn is not None:
            self.res_interaction_hgnn = Bond4ProbedHypergraphGNN(
                self.res_interaction_hgnn, d, heads)
