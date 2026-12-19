"""
采样侧辅助：用 SiteVoteNetESPAtomNum 同时得到位点中心与配体原子数。

不改原 sample_*.py；在新采样脚本里这样用：

  from sample_atom_num_from_site import load_site_atomnum_model, predict_center_and_atom_num

  site_model = load_site_atomnum_model(config, ckpt, protein_feat_dim, device)
  centers, scores, atom_nums = predict_center_and_atom_num(
      site_model, data, device, esp_cache=esp_cache, n_data=batch_size,
      atom_num_std=0.01,
  )
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from torch_scatter import scatter_sum

from models.common import add_batch_global_protein_residue_id
from models.site_votenet_esp_atomnum import SiteVoteNetESPAtomNum


def load_site_atomnum_model(config, ckpt_path, protein_atom_feature_dim, device):
    model = SiteVoteNetESPAtomNum(
        config, protein_atom_feature_dim=protein_atom_feature_dim,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    if any(k.startswith('module.') for k in state):
        state = {k.replace('module.', '', 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def predict_center_and_atom_num(
    model, data, device, esp_cache=None, n_data=1,
    atom_num_std=0.0, mode='single', top_k=None,
):
    """
    对单个 PyG Data（一个口袋）预测：
      - centers: [1, K, 3]
      - scores:  [1, K]
      - ligand_num_atoms: length-n_data list[int]（同一口袋重复采样时加噪声）
    """
    # 复制成 batch=1 的视图
    protein_pos = data.protein_pos.to(device)
    protein_v = data.protein_atom_feature.float().to(device)
    batch_protein = torch.zeros(protein_pos.size(0), dtype=torch.long, device=device)

    # 构造临时 batch 属性以复用 residue id 逻辑
    class _Tmp:
        pass
    tmp = _Tmp()
    for k in (
        'protein_element', 'protein_atom_name', 'protein_filename',
        'protein_residue_id', 'residue_id',
    ):
        if hasattr(data, k):
            setattr(tmp, k, getattr(data, k))
    tmp.protein_pos = protein_pos
    tmp.protein_element_batch = batch_protein
    tmp.num_graphs = 1
    add_batch_global_protein_residue_id(tmp)

    fn = getattr(data, 'protein_filename', None)
    if isinstance(fn, (bytes, bytearray)):
        fns = [fn.decode()]
    elif isinstance(fn, str):
        fns = [fn]
    elif isinstance(fn, (list, tuple)) and len(fn) > 0:
        x = fn[0]
        fns = [x.decode() if isinstance(x, (bytes, bytearray)) else str(x)]
    else:
        fns = None

    atom_nums = []
    centers_out, scores_out = None, None
    for _ in range(n_data):
        centers, scores, an = model.predict_sites_and_atom_num(
            protein_v=protein_v,
            protein_pos=protein_pos,
            batch_protein=batch_protein,
            protein_residue_id_global=getattr(tmp, 'protein_residue_id_global', None),
            protein_atom_name=getattr(data, 'protein_atom_name', None),
            protein_filenames=fns,
            esp_cache=esp_cache,
            top_k=top_k,
            mode=mode,
            atom_num_std=atom_num_std,
            round_atom_num=True,
        )
        centers_out, scores_out = centers, scores
        atom_nums.append(int(an[0].item()))

    return centers_out, scores_out, atom_nums
