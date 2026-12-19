"""guide_bond4 UniTransformer：Node → Bond → PCIM+probe 旁路 → Pos。

``pair_writeback`` / ``interaction.writeback``：
  - True（默认）：旁路写回原子 ``h``（对齐原始 bond4）
  - False：只预测，不写回
两种模式都 cache 最后一层 ``h_pair`` 供 interaction logits。
"""

from __future__ import annotations

import torch.nn as nn

from models.bond4_predict_only import Bond4PredictOnlyPCIMInteractionLayer
from models.bond5_dbg_common import collect_last_probe_pair_cache
from models.uni_transformer_bond1 import UniTransformerO2TwoUpdateGeneralBond1
from models.uni_transformer_bond_pair1 import AttentionLayerO2TwoUpdateNodeGeneralPair1


class UniTransformerO2TwoUpdateGeneralBond4(UniTransformerO2TwoUpdateGeneralBond1):
    def __init__(
        self,
        *args,
        pair_probe=True,
        pair_probe_heads=4,
        pair_writeback=True,
        **kwargs,
    ):
        pending = getattr(type(self), "_pending_probe", None)
        if pending is not None:
            pair_probe, pair_probe_heads, pair_writeback = pending
        self.pair_probe = bool(pair_probe)
        self.pair_probe_heads = int(pair_probe_heads)
        self.pair_writeback = bool(pair_writeback)
        super().__init__(*args, **kwargs)

    @classmethod
    def from_config(cls, config):
        # 默认 True：与原始 bond4 写回原子特征对齐
        writeback = bool(getattr(config, "pair_writeback", True))
        ix = getattr(config, "interaction", None)
        if ix is not None and hasattr(ix, "writeback"):
            writeback = bool(getattr(ix, "writeback"))
        elif isinstance(ix, dict) and "writeback" in ix:
            writeback = bool(ix["writeback"])
        cls._pending_probe = (
            bool(getattr(config, "use_pair_probe", True)),
            int(getattr(config, "pair_probe_heads", 4)),
            writeback,
        )
        try:
            return super().from_config(config)
        finally:
            cls._pending_probe = None

    def _build_share_blocks(self):
        probe = bool(getattr(self, "pair_probe", True))
        heads = int(getattr(self, "pair_probe_heads", 4))
        writeback = bool(getattr(self, "pair_writeback", False))
        base_block = []
        for _ in range(self.num_layers):
            pair_layer = None
            if self.use_pair_graph:
                pair_layer = Bond4PredictOnlyPCIMInteractionLayer(
                    **self._bond1_kwargs,
                    use_pair_probe=probe,
                    pair_probe_heads=heads,
                    writeback=writeback,
                )
            base_block.append(
                AttentionLayerO2TwoUpdateNodeGeneralPair1(
                    self.hidden_dim,
                    self.n_heads,
                    self.num_r_gaussian,
                    self.edge_feat_dim,
                    act_fn=self.act_fn,
                    norm=self.norm,
                    r_max=self.r_max,
                    x2h_out_fc=self.x2h_out_fc,
                    include_h_node=self.h_node_in_bond_net,
                    direction_match=self.direction_match,
                    pair_layer=pair_layer,
                )
            )
        return nn.ModuleList(base_block)

    def last_probe_pair_cache(self):
        """最后一层原子图 ``h_pair`` 缓存。"""
        return collect_last_probe_pair_cache(self)
