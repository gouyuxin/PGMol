"""bond5_dbg 共用：最后一层原子图探针 pair 缓存。"""

from __future__ import annotations

import torch.nn as nn

from models.pair_interaction_graph import _extract_pl


def collect_last_probe_pair_cache(refine_net):
    """取 refine 里最后一层写下的原子图探针 pair。"""
    cache = None
    for layer in getattr(refine_net, 'base_block', []):
        pair_layer = getattr(layer, 'pair_layer', None)
        cur = getattr(pair_layer, 'probe_pair_cache', None)
        if isinstance(cur, dict) and cur.get('h_pair') is not None:
            cache = cur
    return cache


def empty_contact_from_head(head, ref):
    out = head._empty(ref)
    out['contact_logits'] = out['contact_logits'] + head._param_anchor(ref)
    return out


def contact_from_probe_cache(head, cache, ref):
    """用探针 pair 向量打接触分，不再 PCIM 重编码。"""
    if cache is None:
        return empty_contact_from_head(head, ref)
    h_pair = cache.get('h_pair')
    atomi = cache.get('atomi')
    atomj = cache.get('atomj')
    pair_batch = cache.get('pair_batch')
    if h_pair is None or (not hasattr(h_pair, 'numel')) or h_pair.numel() == 0:
        return empty_contact_from_head(head, ref)
    logits = head.interaction_gnn_score(h_pair).squeeze(-1)
    logits = logits + head._param_anchor(h_pair)
    prob = logits.sigmoid()
    pred = (prob > float(head.threshold)).to(dtype=logits.dtype)
    return {
        'contact_atomi': atomi,
        'contact_atomj': atomj,
        'contact_logits': logits,
        'contact_prob': prob,
        'contact_pred': pred,
        'contact_pair_batch': pair_batch,
        'contact_pair': h_pair,
    }


class ProbePairCacheWrap(nn.Module):
    """包一层 pair GNN，把输出 pair 记到 layer.probe_pair_cache。"""

    def __init__(self, inner, layer):
        super().__init__()
        self.inner = inner
        # 不要 self.layer=layer，否则父模块被注册成子模块，train/eval 会死循环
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
