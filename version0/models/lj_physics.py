"""
ReBIND 风格 LJ 力 -> 吸引力/排斥力矩阵，用于结合位点蛋白原子与配体原子。
参考: ReBIND/models/rebind/modeling_rebind.py, models/modules/utils.py

蛋白节点特征 protein_v 为 27 维，并非 27 种元素：
  - [:6]   元素 one-hot，对应 FeaturizeProteinAtom.atomic_numbers [H,C,N,O,S,Se]
  - [6:26] 氨基酸类型 one-hot（20 类）
  - [26]   是否骨架原子
LJ 只依赖元素（原子序数），应优先使用 batch.protein_element（PDB 真实 Z），
否则从 protein_v[:, :6] 解码。
"""

import torch

# 与 utils/transforms.py FeaturizeProteinAtom.atomic_numbers 一致
PROTEIN_FEATURE_ELEMENT_Z = torch.tensor([1, 6, 7, 8, 16, 34])  # H, C, N, O, S, Se

# 原子序数 -> (sigma Angstrom, epsilon kcal/mol)，扩展自 ReBIND lj_parameters
ATOMIC_NUM_TO_LJ = {
    1: (2.886, 0.0440),   # H
    6: (3.431, 0.1050),   # C
    7: (3.260, 0.0690),   # N
    8: (3.118, 0.0600),   # O
    9: (2.996, 0.0500),   # F
    11: (2.983, 0.0300),  # Na
    12: (2.905, 0.1110),  # Mg
    15: (3.694, 0.3050),  # P
    16: (3.594, 0.2740),  # S
    17: (3.516, 0.2270),  # Cl
    19: (3.812, 0.0350),  # K
    20: (3.487, 0.2380),  # Ca
    25: (3.174, 0.0130),  # Fe
    26: (3.144, 0.0130),  # Co
    27: (3.116, 0.0130),  # Ni
    29: (3.002, 0.1240),  # Zn
    30: (3.002, 0.1240),  # Zn (备用)
    34: (4.403, 0.2510),  # Se
    35: (4.463, 0.2200),  # Br
}
_DEFAULT_LJ = ATOMIC_NUM_TO_LJ[6]
_MAX_ATOMIC_NUM = 86


def _build_lj_lookup(device, dtype=torch.float32):
    sigma = torch.full((_MAX_ATOMIC_NUM + 1,), _DEFAULT_LJ[0], device=device, dtype=dtype)
    epsilon = torch.full((_MAX_ATOMIC_NUM + 1,), _DEFAULT_LJ[1], device=device, dtype=dtype)
    for z, (s, e) in ATOMIC_NUM_TO_LJ.items():
        sigma[z] = s
        epsilon[z] = e
    return sigma, epsilon


def protein_atomic_numbers_from_element(protein_element):
    """batch.protein_element：PDB 解析得到的真实原子序数 [N_prot]。"""
    return protein_element.view(-1).long()


def protein_atomic_numbers_from_feature(protein_v):
    """
    从 27 维蛋白特征的前 6 维元素 one-hot 解码原子序数。
    若 6 维全 0（不在 H/C/N/O/S/Se 集合内），回退为 C(6)。
    """
    element_oh = protein_v[:, :6]
    idx = element_oh.argmax(dim=-1)
    has_element = element_oh.sum(dim=-1) > 0
    z = PROTEIN_FEATURE_ELEMENT_Z.to(protein_v.device)[idx]
    z = torch.where(has_element, z, torch.full_like(z, 6))
    return z


def resolve_protein_atomic_numbers(protein_v, protein_element=None):
    """优先用真实 protein_element，否则从 27 维特征前 6 维解码。"""
    if protein_element is not None:
        return protein_atomic_numbers_from_element(protein_element)
    return protein_atomic_numbers_from_feature(protein_v)


def retain_top_k_bipartite(D_matrix, num_retain, descending=True):
    """
    对每个配体原子（列）在结合位点维度（行）上保留 top-k，逻辑同 ReBIND retain_top_k。
    D_matrix: [N_site, N_lig]
    返回 0/1 mask，形状与 D_matrix 相同。
    """
    N_site, N_lig = D_matrix.shape
    if N_site == 0 or N_lig == 0:
        return D_matrix.new_zeros(D_matrix.shape)

    k = min(int(num_retain), N_site)
    sorted_values, sorted_indices = torch.sort(D_matrix, dim=0, descending=descending)
    row_indices = torch.arange(N_site, device=D_matrix.device).view(-1, 1).expand(N_site, N_lig)
    mask = row_indices < k
    top_k_values = sorted_values * mask.float()

    reordered = torch.zeros_like(D_matrix)
    reordered.scatter_(0, sorted_indices, top_k_values)
    nonzeros = reordered.nonzero(as_tuple=False)
    if nonzeros.numel() > 0:
        reordered[nonzeros[:, 0], nonzeros[:, 1]] = 1.0
    return reordered


def lj_params_from_atomic_numbers(atomic_nums, device=None):
    device = device or atomic_nums.device
    atomic_nums = atomic_nums.view(-1).long().clamp(0, _MAX_ATOMIC_NUM)
    sigma_lut, epsilon_lut = _build_lj_lookup(device)
    sigma = sigma_lut[atomic_nums]
    epsilon = epsilon_lut[atomic_nums]
    return sigma, epsilon


def pair_lj_potential(dis, atomic_nums_a, atomic_nums_b, min_dist=1e-2):
    """成对 LJ 势能 4ε[(σ/r)^12 - (σ/r)^6]，返回 [N] 标量。"""
    device = dis.device
    sigma_a, eps_a = lj_params_from_atomic_numbers(atomic_nums_a, device)
    sigma_b, eps_b = lj_params_from_atomic_numbers(atomic_nums_b, device)
    sigma = 0.5 * (sigma_a + sigma_b)
    eps = torch.sqrt(eps_a * eps_b + 1e-12)
    d = dis.clamp(min=min_dist)
    s = sigma / d
    s6 = s ** 6
    return 4.0 * eps * (s6 * s6 - s6)


def pair_lj_attr_rep_features(dis, atomic_nums_a, atomic_nums_b, min_dist=1e-2):
    """LJ 势能及吸引/排斥分量，形状 [N, 3]。"""
    lj = pair_lj_potential(dis, atomic_nums_a, atomic_nums_b, min_dist=min_dist)
    attr = torch.relu(-lj)
    rep = torch.relu(lj)
    return torch.stack([lj, attr, rep], dim=-1)


def compute_binding_site_lj_matrices(
    site_pos,
    lig_pos,
    site_atomic_nums,
    lig_atomic_nums,
    num_near_edges=8,
    min_dist=1e-8,
):
    """
    结合位点原子 × 配体原子 的 LJ 力及吸引/排斥矩阵（稠密，单图）。

    Returns:
        attraction: [N_site, N_lig], 非零为 1
        repulsion: [N_site, N_lig], 非零为 -1
    """
    N_site, N_lig = site_pos.size(0), lig_pos.size(0)
    device = site_pos.device
    attraction = site_pos.new_zeros(N_site, N_lig)
    repulsion = site_pos.new_zeros(N_site, N_lig)
    if N_site == 0 or N_lig == 0:
        return attraction, repulsion

    D = torch.cdist(site_pos, lig_pos).clamp(min=min_dist)

    sigma_s, eps_s = lj_params_from_atomic_numbers(site_atomic_nums, device)
    sigma_l, eps_l = lj_params_from_atomic_numbers(lig_atomic_nums, device)
    sigma_ij = (sigma_s.unsqueeze(1) + sigma_l.unsqueeze(0)) * 0.5
    epsilon_ij = torch.sqrt(eps_s.unsqueeze(1) * eps_l.unsqueeze(0))

    s = sigma_ij / D
    s6 = s ** 6
    lj_force_orig = 24 * epsilon_ij * (s6 / D) * (2 * s6 - 1)
    lj_force = lj_force_orig.abs()

    ret_val = retain_top_k_bipartite(lj_force, num_near_edges, descending=True)
    lj_nonzero = lj_force > 0

    attraction = lj_nonzero.float() * (lj_force_orig < 0).float() * ret_val
    repulsion = lj_nonzero.float() * (lj_force_orig > 0).float() * ret_val * (-1.0)
    return attraction, repulsion


def map_sparse_pair_feat_to_edges(
    edge_index,
    mask_ligand,
    lig_ctx_index,
    prot_ctx_index,
    pair_feat,
):
    """将稀疏 PL 原子对特征 [E_pair, D] 映射到 UniT edge_index → [E, D]。"""
    E = edge_index.size(1)
    device = edge_index.device
    if pair_feat is None or lig_ctx_index is None or lig_ctx_index.numel() == 0 or E == 0:
        d = 0 if pair_feat is None else int(pair_feat.size(-1))
        return edge_index.new_zeros(E, d, dtype=torch.float32) if d == 0 else \
            pair_feat.new_zeros(E, pair_feat.size(-1))

    D = pair_feat.size(-1)
    edge_out = pair_feat.new_zeros(E, D)
    src, dst = edge_index
    src_lig = mask_ligand[src]
    dst_lig = mask_ligand[dst]
    cross = (src_lig & (~dst_lig)) | ((~src_lig) & dst_lig)
    e_lig = torch.where(src_lig, src, dst)
    e_prot = torch.where(src_lig, dst, src)

    n = int(edge_index.max().item()) + 1
    pair_key = lig_ctx_index.long() * n + prot_ctx_index.long()
    uniq_key, inv = torch.unique(pair_key, return_inverse=True)
    ones = pair_feat.new_ones(pair_key.size(0), 1)
    cnt = torch.zeros(uniq_key.size(0), 1, device=device, dtype=pair_feat.dtype)
    cnt.scatter_add_(0, inv.unsqueeze(-1), ones)
    sum_feat = torch.zeros(uniq_key.size(0), D, device=device, dtype=pair_feat.dtype)
    sum_feat.scatter_add_(0, inv.unsqueeze(-1).expand_as(pair_feat), pair_feat)
    uniq_feat = sum_feat / cnt.clamp_min(1.0)

    order = uniq_key.argsort()
    key_s = uniq_key[order]
    feat_s = uniq_feat[order]
    edge_key = e_lig.long() * n + e_prot.long()
    if key_s.numel() == 0:
        return edge_out
    pos = torch.searchsorted(key_s, edge_key).clamp(max=key_s.numel() - 1)
    matched = cross & (key_s[pos] == edge_key)
    if matched.any():
        edge_out[matched] = feat_s[pos[matched]]
    return edge_out


def map_sparse_pair_bias_to_edges(
    edge_index,
    mask_ligand,
    lig_ctx_index,
    prot_ctx_index,
    bias_att,
    bias_rep=None,
):
    """将稀疏 PL 原子对 bias 映射到 UniT 的 edge_index（仅 cross 边）。

    lig_ctx_index / prot_ctx_index: 组成 context 图中的节点下标 [E_pair]
    bias_att / bias_rep: [E_pair] 或 [E_pair, H]
    返回 edge_att, edge_rep，形状 [E] 或 [E, H]，与 bias 维数一致。
    """
    E = edge_index.size(1)
    device = edge_index.device
    if bias_rep is None:
        bias_rep = torch.zeros_like(bias_att)

    multi = bias_att.dim() > 1
    if multi:
        H = bias_att.size(-1)
        edge_att = bias_att.new_zeros(E, H)
        edge_rep = bias_rep.new_zeros(E, H)
    else:
        edge_att = bias_att.new_zeros(E)
        edge_rep = bias_rep.new_zeros(E)

    if lig_ctx_index is None or lig_ctx_index.numel() == 0 or E == 0:
        return edge_att, edge_rep

    src, dst = edge_index
    src_lig = mask_ligand[src]
    dst_lig = mask_ligand[dst]
    cross = (src_lig & (~dst_lig)) | ((~src_lig) & dst_lig)
    e_lig = torch.where(src_lig, src, dst)
    e_prot = torch.where(src_lig, dst, src)

    n = int(edge_index.max().item()) + 1
    pair_key = lig_ctx_index.long() * n + prot_ctx_index.long()
    # 同一 (lig,prot) 多条时取均值
    uniq_key, inv = torch.unique(pair_key, return_inverse=True)
    if multi:
        ones = bias_att.new_ones(pair_key.size(0), 1)
        cnt = torch.zeros(uniq_key.size(0), 1, device=device, dtype=bias_att.dtype)
        cnt.scatter_add_(0, inv.unsqueeze(-1), ones)
        sum_att = torch.zeros(uniq_key.size(0), bias_att.size(-1), device=device, dtype=bias_att.dtype)
        sum_rep = torch.zeros_like(sum_att)
        sum_att.scatter_add_(0, inv.unsqueeze(-1).expand_as(bias_att), bias_att)
        sum_rep.scatter_add_(0, inv.unsqueeze(-1).expand_as(bias_rep), bias_rep)
        uniq_att = sum_att / cnt.clamp_min(1.0)
        uniq_rep = sum_rep / cnt.clamp_min(1.0)
    else:
        ones = bias_att.new_ones(pair_key.size(0))
        cnt = torch.zeros(uniq_key.size(0), device=device, dtype=bias_att.dtype)
        cnt.scatter_add_(0, inv, ones)
        sum_att = torch.zeros(uniq_key.size(0), device=device, dtype=bias_att.dtype)
        sum_rep = torch.zeros_like(sum_att)
        sum_att.scatter_add_(0, inv, bias_att)
        sum_rep.scatter_add_(0, inv, bias_rep)
        uniq_att = sum_att / cnt.clamp_min(1.0)
        uniq_rep = sum_rep / cnt.clamp_min(1.0)

    order = uniq_key.argsort()
    key_s = uniq_key[order]
    att_s = uniq_att[order]
    rep_s = uniq_rep[order]

    edge_key = e_lig.long() * n + e_prot.long()
    pos = torch.searchsorted(key_s, edge_key).clamp(max=max(key_s.numel() - 1, 0))
    if key_s.numel() == 0:
        return edge_att, edge_rep
    matched = cross & (key_s[pos] == edge_key)
    if matched.any():
        edge_att[matched] = att_s[pos[matched]]
        edge_rep[matched] = rep_s[pos[matched]]
    return edge_att, edge_rep


def map_lj_matrices_to_edges(
    edge_index,
    mask_ligand,
    site_node_index,
    lig_node_index,
    attraction_ij,
    repulsion_ij,
):
    """
    将 [N_site, N_lig] 吸引/排斥矩阵映射到稀疏图边。

    site_node_index: [N_site] 结合位点在全图中的节点编号
    lig_node_index: [N_lig] 配体在全图中的节点编号
    """
    E = edge_index.size(1)
    device = edge_index.device
    N = int(max(site_node_index.max().item() if site_node_index.numel() else 0,
                lig_node_index.max().item() if lig_node_index.numel() else 0)) + 1
    N = max(N, int(edge_index.max().item()) + 1 if E > 0 else 1)

    site_local_map = torch.full((N,), -1, dtype=torch.long, device=device)
    lig_local_map = torch.full((N,), -1, dtype=torch.long, device=device)
    site_local_map[site_node_index] = torch.arange(site_node_index.size(0), device=device)
    lig_local_map[lig_node_index] = torch.arange(lig_node_index.size(0), device=device)

    edge_att = torch.zeros(E, device=device)
    edge_rep = torch.zeros(E, device=device)
    src, dst = edge_index
    src_lig = mask_ligand[src]
    dst_lig = mask_ligand[dst]
    cross = (~src_lig) & dst_lig | src_lig & (~dst_lig)
    prot_idx = torch.where(src_lig, dst, src)
    lig_idx = torch.where(src_lig, src, dst)

    si = site_local_map[prot_idx]
    lj = lig_local_map[lig_idx]
    valid = cross & (si >= 0) & (lj >= 0)
    if valid.any():
        edge_att[valid] = attraction_ij[si[valid], lj[valid]]
        edge_rep[valid] = repulsion_ij[si[valid], lj[valid]]
    return edge_att, edge_rep


def compute_batch_binding_site_lj_edges(
    edge_index,
    mask_ligand,
    pos,
    batch,
    binding_site_weight,
    protein_atomic_nums,
    ligand_atomic_nums,
    batch_protein,
    batch_ligand,
    binding_site_threshold=0.5,
    num_near_edges=8,
):
    """
    按 batch 计算结合位点-配体 LJ 矩阵并映射到 edge_index 上的吸引/排斥偏置。

    binding_site_weight: [N_prot] 结合位点权重；通常为 binding_site_flag
        (= pred_binding_site > binding_site_threshold)，与 molopt 中 flag 定义一致。
    """
    device = pos.device
    E = edge_index.size(1)
    edge_att = pos.new_zeros(E)
    edge_rep = pos.new_zeros(E)
    num_graphs = int(max(batch.max().item(), batch_protein.max().item(), batch_ligand.max().item())) + 1

    for g in range(num_graphs):
        p_mask = batch_protein == g
        l_mask = batch_ligand == g
        if p_mask.sum() == 0 or l_mask.sum() == 0:
            continue

        site_sel = binding_site_weight[p_mask] > binding_site_threshold

        if not site_sel.any():
            continue

        prot_glob = (~mask_ligand).nonzero(as_tuple=True)[0]
        prot_g_in_batch = prot_glob[batch[prot_glob] == g]
        site_glob = prot_g_in_batch[site_sel]

        lig_glob = (mask_ligand & (batch == g)).nonzero(as_tuple=True)[0]
        site_pos = pos[site_glob]
        lig_pos = pos[lig_glob]

        site_atomic = protein_atomic_nums[p_mask][site_sel]
        lig_atomic = ligand_atomic_nums[l_mask]

        att_ij, rep_ij = compute_binding_site_lj_matrices(
            site_pos, lig_pos, site_atomic, lig_atomic, num_near_edges=num_near_edges,
        )

        att_e, rep_e = map_lj_matrices_to_edges(
            edge_index, mask_ligand, site_glob, lig_glob, att_ij, rep_ij,
        )
        edge_att = edge_att + att_e
        edge_rep = edge_rep + rep_e

    return edge_att, edge_rep


def compute_batch_clash_burial_energy(
    ligand_pos,
    protein_pos,
    batch_ligand,
    batch_protein,
    ligand_atomic_nums,
    protein_atomic_nums,
    clash_grad_w=1.0,
    burial_grad_w=1.0,
    clash_cutoff=6.0,
    burial_r_max=5.0,
    clash_scale=0.8,
    min_dist=1e-2,
):
    """配体–蛋白碰撞 + 埋藏能量，可对 ligand_pos 反传。

    clash（soft-sphere，数值比 LJ^12 稳）：
      对 d < clash_cutoff 的成对，惩罚 relu(clash_scale * σ_ij - d)^2
      σ_ij 取 LJ 半径均值。
    burial：
      每个配体原子到蛋白最近距离若 > burial_r_max，惩罚 (d_min - r_max)^2

    用于采样引导：dx -= ∇_x E。无需指定口袋哪一侧；错侧常伴随高 clash。
    """
    device = ligand_pos.device
    dtype = ligand_pos.dtype
    num_graphs = int(batch_protein.max().item()) + 1
    clash_e = ligand_pos.new_zeros(())
    burial_e = ligand_pos.new_zeros(())
    n_lig_atoms = 0

    lig_z = ligand_atomic_nums.view(-1).long().to(device)
    prot_z = protein_atomic_nums.view(-1).long().to(device)

    for g in range(num_graphs):
        lig_mask = batch_ligand == g
        prot_mask = batch_protein == g
        if (not lig_mask.any()) or (not prot_mask.any()):
            continue
        lig = ligand_pos[lig_mask]
        prot = protein_pos[prot_mask]
        D = torch.cdist(lig, prot)  # [Nl, Np]
        d_min = D.min(dim=1).values
        burial_e = burial_e + torch.relu(d_min - burial_r_max).pow(2).sum()
        n_lig_atoms += int(lig.size(0))

        if clash_grad_w != 0:
            # soft-sphere：只对可能穿模的近邻累加；按配体原子数归一化
            pair_mask = D < clash_cutoff
            if pair_mask.any():
                li, pi = pair_mask.nonzero(as_tuple=True)
                dis = D[li, pi].clamp(min=min_dist)
                sigma_a, _ = lj_params_from_atomic_numbers(lig_z[lig_mask][li], device)
                sigma_b, _ = lj_params_from_atomic_numbers(prot_z[prot_mask][pi], device)
                sigma = 0.5 * (sigma_a + sigma_b)
                clash_e = clash_e + torch.relu(float(clash_scale) * sigma - dis).pow(2).sum()

    if n_lig_atoms > 0:
        burial_e = burial_e / float(n_lig_atoms)
        clash_e = clash_e / float(n_lig_atoms)

    return float(clash_grad_w) * clash_e.to(dtype) + float(burial_grad_w) * burial_e.to(dtype)

@torch.no_grad()
def push_ligand_away_from_protein(
    ligand_pos,
    protein_pos,
    batch_ligand,
    batch_protein,
    ligand_atomic_nums,
    protein_atomic_nums,
    clash_scale=0.85,
    min_dist=1e-3,
):
    """
    硬推出：若配体原子到最近蛋白原子距离 < clash_scale·σ，
    沿 (x_lig - x_prot) 方向推到边界。减轻穿模；不改化学键拓扑。
    """
    device = ligand_pos.device
    out = ligand_pos.clone()
    lig_z = ligand_atomic_nums.view(-1).long().to(device)
    prot_z = protein_atomic_nums.view(-1).long().to(device)
    num_graphs = int(batch_protein.max().item()) + 1

    for g in range(num_graphs):
        lig_mask = batch_ligand == g
        prot_mask = batch_protein == g
        if (not lig_mask.any()) or (not prot_mask.any()):
            continue
        lig = out[lig_mask]
        prot = protein_pos[prot_mask]
        D = torch.cdist(lig, prot)
        d_min, nn = D.min(dim=1)
        nearest = prot[nn]
        vec = lig - nearest
        dist = vec.norm(dim=-1).clamp(min=min_dist)
        dir_u = vec / dist.unsqueeze(-1)

        sigma_l, _ = lj_params_from_atomic_numbers(lig_z[lig_mask], device)
        sigma_p, _ = lj_params_from_atomic_numbers(prot_z[prot_mask][nn], device)
        sigma = 0.5 * (sigma_l + sigma_p)
        target = float(clash_scale) * sigma
        need = d_min < target
        if need.any():
            push = (target - d_min).clamp_min(0.0)
            lig = lig.clone()
            lig[need] = lig[need] + push[need].unsqueeze(-1) * dir_u[need]
            out[lig_mask] = lig
    return out
