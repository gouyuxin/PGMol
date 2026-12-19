"""把 extract_plip_pairs.py 的结果挂到 ProteinLigandData 上。"""

from __future__ import annotations

import os
import pickle

import torch

from datasets.pl_data import ProteinLigandData


class AttachPLIPPairs:
    """按 ligand_filename 查找 PLIP 正样本原子对。

    plip_valid=1：该复合物有标注（即使 0 对，候选全为负）
    plip_valid=0：未跑 PLIP / 失败，loss 里跳过这些图
    """

    def __init__(self, plip_path=None):
        self.plip_path = plip_path
        self.table = {}
        if plip_path and os.path.isfile(plip_path):
            with open(plip_path, "rb") as f:
                raw = pickle.load(f)
            if isinstance(raw, dict) and "pairs" in raw:
                self.table = raw["pairs"]
            elif isinstance(raw, dict):
                self.table = raw

    def __call__(self, data: ProteinLigandData):
        empty = torch.zeros(0, dtype=torch.long)
        fn = getattr(data, "ligand_filename", None)
        rec = self.table.get(fn) if fn is not None else None
        if rec is None or not rec.get("ok", False):
            data.plip_ligand_index = empty
            data.plip_protein_index = empty.clone()
            data.plip_pair_index = empty.new_zeros((2, 0))
            data.plip_valid = torch.zeros(1, dtype=torch.long)
            return data

        lig = torch.as_tensor(rec["plip_ligand_index"], dtype=torch.long).view(-1)
        prot = torch.as_tensor(rec["plip_protein_index"], dtype=torch.long).view(-1)
        n_l = int(data.ligand_element.size(0))
        n_p = int(data.protein_element.size(0))
        if lig.numel() != prot.numel():
            n = min(int(lig.numel()), int(prot.numel()))
            lig, prot = lig[:n], prot[:n]
        if lig.numel() > 0:
            keep = (lig >= 0) & (lig < n_l) & (prot >= 0) & (prot < n_p)
            lig, prot = lig[keep], prot[keep]
        data.plip_ligand_index = lig.contiguous()
        data.plip_protein_index = prot.contiguous()
        data.plip_pair_index = torch.stack([lig, prot], dim=0).contiguous()
        data.plip_valid = torch.ones(1, dtype=torch.long)
        return data
