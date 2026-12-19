"""
空腔半空间约束：让配体原子留在 cavity 侧，抑制镜像/穿平面。

约定：n_cav 指向空腔，要求 s_i = (x_i - pc) · n_cav ≥ margin。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch_scatter import scatter_mean


def signed_distances(pos, pc, n_cav, batch_ligand):
    """s_i = (x_i - pc[g]) · n[g]，形状 [N_lig]."""
    pc_b = pc[batch_ligand]
    n_b = n_cav[batch_ligand]
    return ((pos - pc_b) * n_b).sum(dim=-1)


def cavity_side_loss(pos, batch_ligand, pc, n_cav, margin=1.0, reduction='mean'):
    """
    L_side = mean ReLU(margin - s_i)^2
    pos / pc 须在同一坐标系（通常为原始 PDB 坐标）。
    """
    s = signed_distances(pos, pc, n_cav, batch_ligand)
    pen = torch.relu(float(margin) - s).pow(2)
    if reduction == 'sum':
        return pen.sum()
    if reduction == 'none':
        return pen
    return pen.mean()


def project_to_cavity_side(pos, batch_ligand, pc, n_cav, margin=1.0):
    """硬投影：若 s_i < margin，沿 n_cav 推到 s_i = margin。"""
    s = signed_distances(pos, pc, n_cav, batch_ligand)
    delta = (float(margin) - s).clamp_min(0.0)
    n_b = n_cav[batch_ligand]
    return pos + delta.unsqueeze(-1) * n_b


def flip_molecule_if_wrong_side(pos, batch_ligand, pc, n_cav, num_graphs=None):
    """
    若分子 mean(s) < 0，整体关于平面反射到空腔侧。
    用于整分子跑到镜像侧时的一次纠正。
    """
    if num_graphs is None:
        num_graphs = int(batch_ligand.max().item()) + 1
    s = signed_distances(pos, pc, n_cav, batch_ligand)
    mean_s = scatter_mean(s, batch_ligand, dim=0, dim_size=num_graphs)
    out = pos.clone()
    for g in range(num_graphs):
        if float(mean_s[g]) >= 0.0:
            continue
        m = batch_ligand == g
        # reflect: x' = x - 2 s n
        out[m] = pos[m] - (2.0 * s[m]).unsqueeze(-1) * n_cav[g].unsqueeze(0)
    return out


def build_cavity_planes_batch(
    protein_pos,
    batch_protein,
    plane_fn,
    num_graphs=None,
):
    """
    plane_fn(protein_pos_g) -> (pc, n_cav)
    返回 pc [G,3], n_cav [G,3]
    """
    if num_graphs is None:
        num_graphs = int(batch_protein.max().item()) + 1
    device = protein_pos.device
    dtype = protein_pos.dtype
    pcs = protein_pos.new_zeros(num_graphs, 3)
    ns = protein_pos.new_zeros(num_graphs, 3)
    ns[:, 2] = 1.0
    for g in range(num_graphs):
        m = batch_protein == g
        if not m.any():
            continue
        pc, n = plane_fn(protein_pos[m])
        pcs[g] = pc.to(device=device, dtype=dtype)
        ns[g] = n.to(device=device, dtype=dtype)
    # normalize
    ns = ns / (ns.norm(dim=-1, keepdim=True) + 1e-8)
    return pcs, ns


def clearance_offset_along_normal(protein_pos_g, com, n_cav, tmax=8.0, step=0.25, soft_r=3.5):
    """沿 ±n 从 COM 扫描，找 clearance 最优的有符号偏移（Å）。"""
    best_s, best_t = -1e9, 0.0
    t = 0.0
    while t <= float(tmax) + 1e-9:
        for sign in (+1.0, -1.0):
            p = com + sign * t * n_cav
            dmin = (protein_pos_g - p).norm(dim=-1).min()
            d = float(dmin.item()) if torch.is_tensor(dmin) else float(dmin)
            score = d if d < soft_r else soft_r - 0.5 * (d - soft_r)
            if score > best_s:
                best_s, best_t = score, sign * t
        t += float(step)
    return float(best_t), float(best_s)


def side_risk_flag_for_pocket(
    protein_pos_g,
    flat_eps=0.25,
    clearance_off_min=5.0,
    dmin_com_max=1.6,
    plane_kwargs=None,
):
    """
    方案 B 风险判断（无配体）：
      ON  if crowding 两侧几乎对称（平口袋，如 61）
      OR  |clearance_off| 大且 COM 挤（偏心代理，如 46）
    test100 默认阈值约命中 {32,46,60,61,86}。
    """
    from utils.esp_complementarity import cavity_oriented_plane_from_coords

    kw = dict(plane_kwargs or {})
    pc, n_cav, info = cavity_oriented_plane_from_coords(protein_pos_g, **kw)
    gap = abs(float(info['crowding_cavity']) - float(info['crowding_opposite']))
    com = protein_pos_g.mean(dim=0)
    dmin_com = float((protein_pos_g - com).norm(dim=-1).min().item())
    off, _ = clearance_offset_along_normal(protein_pos_g, com, n_cav)
    flat = gap < float(flat_eps)
    eccentric = (abs(off) >= float(clearance_off_min)) and (dmin_com <= float(dmin_com_max))
    on = bool(flat or eccentric)
    return on, {
        'crowd_gap': gap,
        'clearance_off': off,
        'dmin_com': dmin_com,
        'flat': flat,
        'eccentric': eccentric,
    }


def side_risk_tier_for_pocket(
    protein_pos_g,
    flat_eps=0.25,
    clearance_off_min=5.0,
    dmin_com_max=1.6,
    plane_kwargs=None,
):
    """
    三档风险（推荐）：
      T3：flat 且 dmin_com ≤ dmin_com_max  → 挤的平口袋（test100 仅 61）
      T2：eccentric（偏心代理）            → 如 32、46
      T0：其余（含 flat 但不挤的 60/86）
    返回 (tier: int, info: dict)，tier ∈ {0,2,3}
    """
    _, info = side_risk_flag_for_pocket(
        protein_pos_g,
        flat_eps=flat_eps,
        clearance_off_min=clearance_off_min,
        dmin_com_max=dmin_com_max,
        plane_kwargs=plane_kwargs,
    )
    if info['flat'] and info['dmin_com'] <= float(dmin_com_max):
        tier = 3
    elif info['eccentric']:
        tier = 2
    else:
        tier = 0
    info = dict(info)
    info['tier'] = tier
    return tier, info
