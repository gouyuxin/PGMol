"""可微 MMFF94 风格能量：E = MMFF94(X) + E_vdW(X,Y) + E_Q(X,Y)。

对齐 AstraZeneca/NVIDIA 论文与 MolecularAI/TorchMMFF94 的势能形式：
  - 分子内：键伸缩 + 键角 + 二面角 + buffered 14-7 vdW + 静电
  - 分子间：配体–口袋 buffered 14-7 vdW + 静电
参数按元素取 MMFF94 代表值（采样中途图往往不能 RDKit 定型）。
"""

from __future__ import annotations

import itertools

import torch

from models.lj_physics import resolve_protein_atomic_numbers

MDYNE_A_TO_KCAL_MOL = 143.9325
DIEL = 332.0716
VDW1 = 1.07
VDW2 = 1.12
ELE_DELTA = 0.05
SC_1_4_ELE = 0.75

# Z -> (R* Å, ε kcal/mol)，MMFF94 Table III 代表类型
_MMFF_VDW = {
    1: (1.21, 0.0157),
    6: (1.96, 0.0560),
    7: (1.82, 0.0262),
    8: (1.71, 0.0598),
    9: (1.61, 0.0371),
    15: (2.22, 0.1680),
    16: (2.11, 0.2020),
    17: (2.03, 0.2400),
    34: (2.18, 0.2200),
    35: (2.17, 0.3200),
    53: (2.36, 0.4000),
}
_DEFAULT_VDW = _MMFF_VDW[6]

# 共价半径（Å），用于 r0 ≈ r_i + r_j
_COV_R = {
    1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    15: 1.07, 16: 1.05, 17: 1.02, 34: 1.20, 35: 1.20, 53: 1.39,
}

# 粗粒度部分电荷（无 RDKit MMFF 电荷时）
_Q = {
    1: 0.06, 6: 0.00, 7: -0.40, 8: -0.50, 9: -0.25,
    15: 0.40, 16: -0.20, 17: -0.20, 34: -0.15, 35: -0.15, 53: -0.10,
}

_MAX_Z = 86


def _lookup_table(mapping, default, device, dtype):
    tab = torch.full((_MAX_Z + 1,), float(default), device=device, dtype=dtype)
    for z, val in mapping.items():
        tab[int(z)] = float(val)
    return tab


def _vdw_tables(device, dtype):
    rstar = torch.full((_MAX_Z + 1,), _DEFAULT_VDW[0], device=device, dtype=dtype)
    eps = torch.full((_MAX_Z + 1,), _DEFAULT_VDW[1], device=device, dtype=dtype)
    for z, (r, e) in _MMFF_VDW.items():
        rstar[z] = r
        eps[z] = e
    return rstar, eps


def _params_from_z(atomic_nums, device, dtype):
    z = atomic_nums.view(-1).long().clamp(0, _MAX_Z)
    rstar, eps = _vdw_tables(device, dtype)
    cov = _lookup_table(_COV_R, 0.76, device, dtype)
    q = _lookup_table(_Q, 0.0, device, dtype)
    return rstar[z], eps[z], cov[z], q[z]


def _buffered_14_7(dist, r_star, eps, min_dist=0.6):
    """MMFF94 buffered 14-7 vdW。dist/r_star/eps 同形。"""
    d = dist.clamp(min=min_dist)
    a = VDW1 * r_star / (d + (VDW1 - 1.0) * r_star + 1e-8)
    a7 = a.pow(7)
    r7 = r_star.pow(7)
    d7 = d.pow(7)
    b = VDW2 * r7 / (d7 + (VDW2 - 1.0) * r7 + 1e-8) - 2.0
    return eps * a7 * b


def _bond_order_scale(bond_type):
    """0=无键, 1=单, 2=双, 3=三, 4=芳香。"""
    t = bond_type.long()
    scale = torch.ones_like(t, dtype=torch.float32)
    scale = torch.where(t == 2, torch.full_like(scale, 1.55), scale)
    scale = torch.where(t == 3, torch.full_like(scale, 2.10), scale)
    scale = torch.where(t == 4, torch.full_like(scale, 1.20), scale)
    r_scale = torch.ones_like(scale)
    r_scale = torch.where(t == 2, torch.full_like(r_scale, 0.90), r_scale)
    r_scale = torch.where(t == 3, torch.full_like(r_scale, 0.80), r_scale)
    r_scale = torch.where(t == 4, torch.full_like(r_scale, 0.95), r_scale)
    return scale, r_scale


def _undirected_bonds(edge_index, edge_type):
    """全连接有向边 → 无向成键 (i<j, type>0)。"""
    if edge_index is None or edge_type is None or edge_index.numel() == 0:
        device = edge_index.device if edge_index is not None else torch.device('cpu')
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty, empty
    src, dst = edge_index
    keep = (edge_type > 0) & (src < dst)
    return src[keep], dst[keep], edge_type[keep]


def _angle_index_from_bonds(n, src, dst, device):
    """由无向键构造角 (i, j, k)，j 为顶点。"""
    if src.numel() == 0 or n < 3:
        return torch.zeros(0, 3, dtype=torch.long, device=device)
    adj = [[] for _ in range(n)]
    for a, b in zip(src.tolist(), dst.tolist()):
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    triples = []
    for j, nb in enumerate(adj):
        if len(nb) < 2:
            continue
        for i, k in itertools.combinations(nb, 2):
            triples.append((i, j, k))
    if not triples:
        return torch.zeros(0, 3, dtype=torch.long, device=device)
    return torch.tensor(triples, dtype=torch.long, device=device)


def _torsion_index_from_bonds(n, src, dst, device):
    """由无向键构造二面角 (i,j,k,l)。"""
    if src.numel() == 0 or n < 4:
        return torch.zeros(0, 4, dtype=torch.long, device=device)
    adj = [[] for _ in range(n)]
    for a, b in zip(src.tolist(), dst.tolist()):
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    quads = []
    for j in range(n):
        for k in adj[j]:
            if k <= j:
                continue
            for i in adj[j]:
                if i == k:
                    continue
                for l in adj[k]:
                    if l == j or l == i:
                        continue
                    quads.append((i, j, k, l))
    if not quads:
        return torch.zeros(0, 4, dtype=torch.long, device=device)
    return torch.tensor(quads, dtype=torch.long, device=device)


def _pair_hop_mask(n, src, dst, device):
    """返回 hop12, hop13, hop14 布尔矩阵 [n,n]（无向）。"""
    hop12 = torch.zeros(n, n, dtype=torch.bool, device=device)
    if src.numel() > 0:
        hop12[src, dst] = True
        hop12[dst, src] = True
    hop13 = hop12.float().matmul(hop12.float()) > 0
    hop13.fill_diagonal_(False)
    hop13 = hop13 & (~hop12)
    hop14 = hop13.float().matmul(hop12.float()) > 0
    hop14.fill_diagonal_(False)
    hop14 = hop14 & (~hop12) & (~hop13)
    return hop12, hop13, hop14


def mmff94_one_graph(
    lig_pos,
    prot_pos,
    lig_z,
    prot_z,
    edge_index=None,
    edge_type=None,
    intra_w=1.0,
    vdw_w=1.0,
    elec_w=1.0,
    pl_cutoff=12.0,
    min_dist=0.6,
):
    """单图能量标量。lig_pos: [Nl,3] 需可反传。"""
    device = lig_pos.device
    dtype = lig_pos.dtype
    n = int(lig_pos.size(0))
    if n == 0:
        return lig_pos.new_zeros(())

    r_l, eps_l, cov_l, q_l = _params_from_z(lig_z, device, dtype)
    src, dst, btype = _undirected_bonds(edge_index, edge_type)
    e = lig_pos.new_zeros(())

    # ----- MMFF94(X)：键 -----
    if src.numel() > 0 and float(intra_w) != 0.0:
        d_bond = (lig_pos[src] - lig_pos[dst]).norm(dim=-1).clamp(min=min_dist, max=3.0)
        kb_scale, r_scale = _bond_order_scale(btype)
        r0 = (cov_l[src] + cov_l[dst]) * r_scale.to(dtype)
        kb = 4.4 * kb_scale.to(dtype)
        delta = d_bond - r0
        cs, c3 = -2.0, 7.0 / 12.0
        e_bond = 0.5 * MDYNE_A_TO_KCAL_MOL * kb * delta.pow(2) * (
            1.0 + cs * delta + c3 * cs * cs * delta.pow(2)
        )
        e = e + float(intra_w) * e_bond.sum()

        # ----- 角 -----
        ang_idx = _angle_index_from_bonds(n, src, dst, device)
        if ang_idx.numel() > 0:
            p1, p2, p3 = lig_pos[ang_idx[:, 0]], lig_pos[ang_idx[:, 1]], lig_pos[ang_idx[:, 2]]
            v1 = p1 - p2
            v2 = p3 - p2
            n1 = v1.norm(dim=-1).clamp(min=1e-8)
            n2 = v2.norm(dim=-1).clamp(min=1e-8)
            cos_t = (v1 * v2).sum(-1) / (n1 * n2)
            theta = torch.arccos(cos_t.clamp(-1.0, 1.0))
            theta0 = torch.full_like(theta, 109.47 * 3.141592653589793 / 180.0)
            # 三配位顶点更接近 120°
            deg = torch.zeros(n, device=device)
            deg.index_add_(0, src, torch.ones_like(src, dtype=dtype))
            deg.index_add_(0, dst, torch.ones_like(dst, dtype=dtype))
            theta0 = torch.where(
                deg[ang_idx[:, 1]] <= 3,
                torch.full_like(theta0, 120.0 * 3.141592653589793 / 180.0),
                theta0,
            )
            angle_deg = (theta - theta0) * (180.0 / 3.141592653589793)
            cb = -0.006981317
            c2 = MDYNE_A_TO_KCAL_MOL * (3.141592653589793 / 180.0) ** 2
            ka = 0.75
            e_ang = 0.5 * c2 * ka * angle_deg.pow(2) * (1.0 + cb * angle_deg)
            e = e + float(intra_w) * e_ang.sum()

        # ----- 二面角（弱通用 V） -----
        tor_idx = _torsion_index_from_bonds(n, src, dst, device)
        if tor_idx.numel() > 0:
            r1 = lig_pos[tor_idx[:, 0]] - lig_pos[tor_idx[:, 1]]
            r2 = lig_pos[tor_idx[:, 2]] - lig_pos[tor_idx[:, 1]]
            r3 = lig_pos[tor_idx[:, 1]] - lig_pos[tor_idx[:, 2]]
            r4 = lig_pos[tor_idx[:, 3]] - lig_pos[tor_idx[:, 2]]
            t1 = torch.cross(r1, r2, dim=-1)
            t2 = torch.cross(r3, r4, dim=-1)
            t1n = t1.norm(dim=-1).clamp(min=1e-8)
            t2n = t2.norm(dim=-1).clamp(min=1e-8)
            cos_phi = ((t1 * t2).sum(-1) / (t1n * t2n)).clamp(-1.0, 1.0)
            cos2 = 2.0 * cos_phi * cos_phi - 1.0
            cos3 = cos_phi * (2.0 * cos2 - 1.0)
            v1, v2, v3 = 0.2, 0.6, 0.2
            e_tor = 0.5 * (v1 * (1.0 + cos_phi) + v2 * (1.0 - cos2) + v3 * (1.0 + cos3))
            e = e + float(intra_w) * e_tor.sum()

    # ----- 分子内非键：vdW + Q -----
    if n >= 2 and (float(vdw_w) != 0.0 or float(elec_w) != 0.0):
        d_ll = torch.cdist(lig_pos, lig_pos).clamp(min=min_dist)
        hop12, hop13, hop14 = _pair_hop_mask(n, src, dst, device)
        eye = torch.eye(n, dtype=torch.bool, device=device)
        nb_mask = ~(hop12 | hop13 | eye)
        rstar_ij = 0.5 * (r_l.unsqueeze(1) + r_l.unsqueeze(0))
        eps_ij = torch.sqrt(eps_l.unsqueeze(1) * eps_l.unsqueeze(0) + 1e-12)
        if float(vdw_w) != 0.0:
            e_vdw = _buffered_14_7(d_ll, rstar_ij, eps_ij, min_dist=min_dist)
            e_vdw = e_vdw * nb_mask.float()
            tri = torch.triu(torch.ones(n, n, device=device, dtype=torch.bool), diagonal=1)
            e = e + float(vdw_w) * e_vdw[tri].sum()
        if float(elec_w) != 0.0:
            qij = q_l.unsqueeze(1) * q_l.unsqueeze(0)
            den = torch.zeros(n, n, device=device, dtype=dtype)
            den = torch.where(hop14, torch.full_like(den, SC_1_4_ELE), den)
            far = nb_mask & (~hop14)
            den = torch.where(far, torch.ones_like(den), den)
            e_q = DIEL * qij / (d_ll + ELE_DELTA) * den
            tri = torch.triu(torch.ones(n, n, device=device, dtype=torch.bool), diagonal=1)
            e = e + float(elec_w) * e_q[tri].sum()

    # ----- 分子间 E_vdW(X,Y) + E_Q(X,Y) -----
    if prot_pos is not None and prot_pos.size(0) > 0 and (
        float(vdw_w) != 0.0 or float(elec_w) != 0.0
    ):
        r_p, eps_p, _, q_p = _params_from_z(prot_z, device, dtype)
        d_lp = torch.cdist(lig_pos, prot_pos).clamp(min=min_dist)
        pair_m = (d_lp <= float(pl_cutoff)).float()
        if float(vdw_w) != 0.0:
            rstar_lp = 0.5 * (r_l.unsqueeze(1) + r_p.unsqueeze(0))
            eps_lp = torch.sqrt(eps_l.unsqueeze(1) * eps_p.unsqueeze(0) + 1e-12)
            e_vdw_lp = _buffered_14_7(d_lp, rstar_lp, eps_lp, min_dist=min_dist)
            e = e + float(vdw_w) * (e_vdw_lp * pair_m).sum()
        if float(elec_w) != 0.0:
            q_lp = q_l.unsqueeze(1) * q_p.unsqueeze(0)
            e_q_lp = DIEL * q_lp / (d_lp + ELE_DELTA)
            e = e + float(elec_w) * (e_q_lp * pair_m).sum()

    return torch.nan_to_num(e, nan=0.0, posinf=1e4, neginf=0.0)


def compute_batch_mmff94_energy(
    ligand_pos,
    protein_pos,
    batch_ligand,
    batch_protein,
    ligand_atomic_nums,
    protein_atomic_nums,
    ligand_edge_index=None,
    ligand_edge_type=None,
    ligand_edge_batch=None,
    intra_w=1.0,
    vdw_w=1.0,
    elec_w=1.0,
    pl_cutoff=12.0,
    min_dist=0.6,
    normalize=True,
):
    """batch 上 E = MMFF94(X)+EvdW+EQ，可对 ligand_pos 反传。"""
    device = ligand_pos.device
    num_graphs = int(batch_ligand.max().item()) + 1
    total = ligand_pos.new_zeros(())
    n_atoms = 0
    lig_z = ligand_atomic_nums.view(-1).long().to(device)
    prot_z = protein_atomic_nums.view(-1).long().to(device)

    for g in range(num_graphs):
        lig_m = batch_ligand == g
        prot_m = batch_protein == g
        if (not lig_m.any()) or (not prot_m.any()):
            continue
        lig = ligand_pos[lig_m]
        prot = protein_pos[prot_m]
        e_idx = e_typ = None
        if ligand_edge_index is not None and ligand_edge_type is not None:
            if ligand_edge_batch is not None:
                em = ligand_edge_batch == g
            else:
                em = lig_m[ligand_edge_index[0]] & lig_m[ligand_edge_index[1]]
            if em.any():
                loc = torch.full((int(batch_ligand.size(0)),), -1, dtype=torch.long, device=device)
                loc[lig_m] = torch.arange(int(lig_m.sum().item()), device=device)
                e_idx = loc[ligand_edge_index[:, em]]
                e_typ = ligand_edge_type[em]
        total = total + mmff94_one_graph(
            lig, prot, lig_z[lig_m], prot_z[prot_m],
            edge_index=e_idx, edge_type=e_typ,
            intra_w=intra_w, vdw_w=vdw_w, elec_w=elec_w,
            pl_cutoff=pl_cutoff, min_dist=min_dist,
        )
        n_atoms += int(lig.size(0))

    if normalize and n_atoms > 0:
        total = total / float(n_atoms)
    return total


def mmff94_guidance_grad(
    ligand_pos,
    protein_pos,
    batch_ligand,
    batch_protein,
    ligand_v,
    protein_v,
    protein_element=None,
    ligand_atom_mode='add_aromatic',
    ligand_edge_index=None,
    ligand_edge_type=None,
    ligand_edge_batch=None,
    intra_w=1.0,
    vdw_w=1.0,
    elec_w=1.0,
    pl_cutoff=12.0,
    min_dist=0.6,
    grad_clip=5.0,
    grad_wrt=None,
):
    """E 对 ligand_pos（或 grad_wrt）的梯度；失败时返回全 0。

    论文在 E(X̂1,Y) 上取 ∇_{Xt}：coords=x1_pred, grad_wrt=xt。
    """
    import utils.transforms as _trans

    if not ligand_pos.requires_grad:
        ligand_pos = ligand_pos.detach().requires_grad_(True)
        if grad_wrt is None:
            grad_wrt = ligand_pos

    prot_z = resolve_protein_atomic_numbers(protein_v, protein_element)
    if ligand_v.dim() > 1:
        ligand_v = ligand_v.argmax(dim=-1)
    lig_z = torch.as_tensor(
        _trans.get_atomic_number_from_index(ligand_v.detach(), mode=ligand_atom_mode),
        device=ligand_pos.device, dtype=torch.long,
    )
    E = compute_batch_mmff94_energy(
        ligand_pos, protein_pos, batch_ligand, batch_protein,
        lig_z, prot_z,
        ligand_edge_index=ligand_edge_index,
        ligand_edge_type=ligand_edge_type,
        ligand_edge_batch=ligand_edge_batch,
        intra_w=intra_w, vdw_w=vdw_w, elec_w=elec_w,
        pl_cutoff=pl_cutoff, min_dist=min_dist,
    )
    wrt = ligand_pos if grad_wrt is None else grad_wrt
    g = torch.autograd.grad(E, wrt, retain_graph=True, allow_unused=True)[0]
    if g is None:
        return torch.zeros_like(wrt), E.detach()
    if grad_clip is not None and float(grad_clip) > 0:
        gn = g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        g = g * (float(grad_clip) / gn).clamp(max=1.0)
    return g, E.detach()
