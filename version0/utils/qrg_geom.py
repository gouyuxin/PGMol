"""PoseBusters 距离界上的商残差，以及按采样步长封顶的投递。

键长、键角、分子内碰撞用 RDKit 距离几何界，放宽比例与 dock.yml 一致
（键和角 0.25，碰撞 0.30）。双键平面只推动四个取代基。饱和六元环若会被
压到离平面不足 0.05 Å，这一步的几何残差丢掉。蛋白排斥单独算，不并进键角。
"""
from __future__ import annotations

from functools import lru_cache

import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import GetPeriodicTable
from rdkit.Chem.rdDistGeom import GetMoleculeBoundsMatrix
from rdkit.Chem.rdmolops import SanitizeFlags, SanitizeMol

_PT = GetPeriodicTable()
RDLogger.DisableLog("rdApp.*")
_BOND_WIDEN = 0.25
_ANGLE_WIDEN = 0.25
_CLASH_WIDEN = 0.30
_PLANE_TOL = 0.25
_RING_MIN = 0.05
_PROT_FRAC = 0.75
_BOUNDS_KW = {
    "set15bounds": True,
    "scaleVDW": True,
    "doTriangleSmoothing": True,
    "useMacrocycle14config": False,
}
_BOND = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}
_DBL_SMARTS = "[C;X3;^2](*)(*)=[C;X3;^2](*)(*)"
_RING_SMARTS = (
    "[C,O,S,N;R1]~1[C,O,S,N;R1][C,O,S,N;R1][C,O,S,N;R1][C,O,S,N;R1][C,O,S,N;R1]1",
    "[C;R1]~1[C;R1][C,O,S,N;R1]~[C,O,S,N;R1][C;R1][C;R1]1",
    "[C;R1]~1[C;R1][C;R1]~[C;R1][C,O,S,N;R1][C;R1]1",
    "[C;R1]~1[C;R1][C;R1][C,O,S,N;R1]~[C,O,S,N;R1][C;R1]1",
    "[C;R1]~1[C;R1][C,O,S,N;R1][C;R1]~[C;R1][C;R1]1",
)


def vdw_radius(z):
    z = int(z)
    if z <= 0:
        return 1.70
    try:
        return float(_PT.GetRvdw(z))
    except Exception:
        return 1.70


def _empty():
    return {
        "ok": False,
        "bond_ij": (),
        "bond_lo": (),
        "bond_hi": (),
        "ang_ijk": (),
        "ang_lo": (),
        "ang_hi": (),
        "clash_ij": (),
        "clash_lo": (),
        "flats": (),
        "rings": (),
    }


def _mol_from_graph(elements, bond_ij, orders):
    rw = Chem.RWMol()
    for z in elements:
        atom = Chem.Atom(int(z))
        rw.AddAtom(atom)
    for (i, j), order in zip(bond_ij, orders):
        kind = _BOND.get(int(order))
        if kind is None:
            continue
        rw.AddBond(int(i), int(j), kind)
    mol = rw.GetMol()
    try:
        SanitizeMol(mol)
    except Exception:
        try:
            SanitizeMol(
                mol,
                sanitizeOps=SanitizeFlags.SANITIZE_ALL ^ SanitizeFlags.SANITIZE_KEKULIZE,
            )
        except Exception:
            return None
    if mol.GetNumConformers() == 0:
        mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
    return mol


def _pair_key(i, j):
    return (i, j) if i < j else (j, i)


def _angles_from_bonds(bonds):
    angles = []
    for a, (i, j) in enumerate(bonds):
        for k, l in bonds[a + 1:]:
            shared = {i, j} & {k, l}
            if len(shared) != 1 or len({i, j, k, l}) != 3:
                continue
            center = shared.pop()
            leaves = [x for x in (i, j, k, l) if x != center]
            angles.append((leaves[0], center, leaves[1]))
    return angles


def _flat_and_rings(mol, bond_ij, orders, n_atom):
    flats = []
    query = Chem.MolFromSmarts(_DBL_SMARTS)
    if query is not None:
        for match in mol.GetSubstructMatches(query):
            group = tuple(int(x) for x in match)
            subst = (group[1], group[2], group[4], group[5])
            flats.append((group, subst))
    if not flats:
        adj = [[] for _ in range(n_atom)]
        for i, j in bond_ij:
            adj[i].append(j)
            adj[j].append(i)
        for (i, j), order in zip(bond_ij, orders):
            if int(order) != 2:
                continue
            ni = [x for x in adj[i] if x != j]
            nj = [x for x in adj[j] if x != i]
            if len(ni) != 2 or len(nj) != 2:
                continue
            group = (i, ni[0], ni[1], j, nj[0], nj[1])
            subst = (ni[0], ni[1], nj[0], nj[1])
            flats.append((group, subst))

    rings = []
    seen = set()
    for smarts in _RING_SMARTS:
        query = Chem.MolFromSmarts(smarts)
        if query is None:
            continue
        for match in mol.GetSubstructMatches(query):
            group = tuple(sorted(int(x) for x in match))
            if len(group) != 6 or group in seen:
                continue
            seen.add(group)
            rings.append(group)
    return tuple(flats), tuple(rings)


@lru_cache(maxsize=256)
def _bounds_cached(elements, bond_ij, orders):
    if not bond_ij:
        return _empty()
    mol = _mol_from_graph(elements, bond_ij, orders)
    if mol is None:
        return _empty()
    try:
        bounds = GetMoleculeBoundsMatrix(mol, **_BOUNDS_KW)
    except Exception:
        return _empty()
    n_atom = len(elements)
    bonds = list(bond_ij)
    bond_set = {_pair_key(i, j) for i, j in bonds}
    angles = _angles_from_bonds(bonds)
    angle_set = {_pair_key(a, c) for a, _, c in angles}

    def lookup(i, j):
        a, b = _pair_key(i, j)
        lo = float(bounds[b, a])
        hi = float(bounds[a, b])
        if not (lo > 0 and hi > 0 and hi >= lo):
            return None
        return lo, hi

    bond_pairs, bond_lo, bond_hi = [], [], []
    for i, j in bonds:
        got = lookup(i, j)
        if got is None:
            continue
        lo, hi = got
        bond_pairs.append(_pair_key(i, j))
        bond_lo.append(lo * (1.0 - _BOND_WIDEN))
        bond_hi.append(hi * (1.0 + _BOND_WIDEN))

    ang_ijk, ang_lo, ang_hi = [], [], []
    for a, center, c in angles:
        got = lookup(a, c)
        if got is None:
            continue
        lo, hi = got
        ang_ijk.append((a, center, c) if a < c else (c, center, a))
        ang_lo.append(lo * (1.0 - _ANGLE_WIDEN))
        ang_hi.append(hi * (1.0 + _ANGLE_WIDEN))

    clash_ij, clash_lo = [], []
    for i in range(n_atom):
        for j in range(i + 1, n_atom):
            if (i, j) in bond_set or (i, j) in angle_set:
                continue
            got = lookup(i, j)
            if got is None:
                continue
            lo, _hi = got
            clash_ij.append((i, j))
            clash_lo.append(lo * (1.0 - _CLASH_WIDEN))

    flats, rings = _flat_and_rings(mol, bond_ij, orders, n_atom)
    return {
        "ok": True,
        "bond_ij": tuple(bond_pairs),
        "bond_lo": tuple(bond_lo),
        "bond_hi": tuple(bond_hi),
        "ang_ijk": tuple(ang_ijk),
        "ang_lo": tuple(ang_lo),
        "ang_hi": tuple(ang_hi),
        "clash_ij": tuple(clash_ij),
        "clash_lo": tuple(clash_lo),
        "flats": flats,
        "rings": rings,
    }


def graph_bounds(elements, bond_ij, orders):
    """键图上的 PoseBusters 安全区间。坐标无关，结果按图缓存。"""
    elem_t = tuple(int(z) for z in elements)
    bonds_t = tuple(sorted(_pair_key(int(i), int(j)) for i, j in bond_ij))
    order_of = {_pair_key(int(i), int(j)): int(o) for (i, j), o in zip(bond_ij, orders)}
    orders_t = tuple(order_of[b] for b in bonds_t)
    return _bounds_cached(elem_t, bonds_t, orders_t)


def _as_tensor(pairs, values, device, dtype):
    if not pairs:
        return torch.zeros(0, len(pairs[0]) if False else 2, dtype=torch.long, device=device), torch.zeros(0, device=device, dtype=dtype)
    width = len(pairs[0])
    idx = torch.tensor(pairs, dtype=torch.long, device=device)
    if width != idx.shape[-1]:
        idx = idx.view(-1, width)
    val = torch.tensor(values, dtype=dtype, device=device) if values is not None else None
    return idx, val


def tensors_on(bounds, device, dtype):
    bond_ij, bond_lo = _as_tensor(bounds["bond_ij"], bounds["bond_lo"], device, dtype)
    _, bond_hi = _as_tensor(bounds["bond_ij"], bounds["bond_hi"], device, dtype)
    if bounds["ang_ijk"]:
        ang_ijk = torch.tensor(bounds["ang_ijk"], dtype=torch.long, device=device)
        ang_lo = torch.tensor(bounds["ang_lo"], dtype=dtype, device=device)
        ang_hi = torch.tensor(bounds["ang_hi"], dtype=dtype, device=device)
    else:
        ang_ijk = torch.zeros(0, 3, dtype=torch.long, device=device)
        ang_lo = torch.zeros(0, dtype=dtype, device=device)
        ang_hi = torch.zeros(0, dtype=dtype, device=device)
    clash_ij, clash_lo = _as_tensor(bounds["clash_ij"], bounds["clash_lo"], device, dtype)
    return {
        "ok": bounds["ok"],
        "bond_ij": bond_ij,
        "bond_lo": bond_lo,
        "bond_hi": bond_hi,
        "ang_ijk": ang_ijk,
        "ang_lo": ang_lo,
        "ang_hi": ang_hi,
        "clash_ij": clash_ij,
        "clash_lo": clash_lo,
        "flats": bounds["flats"],
        "rings": bounds["rings"],
    }


def _dists(pos, pairs):
    if pairs.numel() == 0:
        return pos.new_zeros(0)
    return (pos[pairs[:, 0]] - pos[pairs[:, 1]]).norm(dim=-1)


def max_oop(pos, idxs):
    idx = torch.tensor(list(idxs), dtype=torch.long, device=pos.device)
    x = pos[idx]
    x = x - x.mean(dim=0, keepdim=True)
    if int(x.shape[0]) < 3:
        return pos.new_zeros(())
    _u, _s, vh = torch.linalg.svd(x, full_matrices=False)
    normal = vh[-1]
    return (x * normal).abs().max()


def violation_counts(pos, spec):
    """超出放宽后的距离界的条数。"""
    if not spec["ok"]:
        zero = {"n_len": 0, "n_ang": 0, "n_clash": 0, "n_flat": 0, "n_ring": 0}
        return zero
    bond_d = _dists(pos, spec["bond_ij"])
    n_len = int(((bond_d < spec["bond_lo"]) | (bond_d > spec["bond_hi"])).sum()) if bond_d.numel() else 0
    if spec["ang_ijk"].numel():
        ang_d = _dists(pos, spec["ang_ijk"][:, [0, 2]])
        n_ang = int(((ang_d < spec["ang_lo"]) | (ang_d > spec["ang_hi"])).sum())
    else:
        n_ang = 0
    clash_d = _dists(pos, spec["clash_ij"])
    n_clash = int((clash_d < spec["clash_lo"]).sum()) if clash_d.numel() else 0
    n_flat = 0
    for group, _subst in spec["flats"]:
        if float(max_oop(pos, group)) > _PLANE_TOL:
            n_flat += 1
    n_ring = 0
    for ring in spec["rings"]:
        if float(max_oop(pos, ring)) < _RING_MIN:
            n_ring += 1
    return {
        "n_len": n_len,
        "n_ang": n_ang,
        "n_clash": n_clash,
        "n_flat": n_flat,
        "n_ring": n_ring,
    }


def violation_mask(pos, spec, counts=None):
    n = int(pos.shape[0])
    mask = torch.zeros(n, dtype=torch.bool, device=pos.device)
    if not spec["ok"]:
        return mask
    counts = counts or violation_counts(pos, spec)
    bond_d = _dists(pos, spec["bond_ij"])
    if bond_d.numel() and counts["n_len"]:
        bad = (bond_d < spec["bond_lo"]) | (bond_d > spec["bond_hi"])
        mask[spec["bond_ij"][bad].reshape(-1)] = True
    if spec["ang_ijk"].numel() and counts["n_ang"]:
        ang_d = _dists(pos, spec["ang_ijk"][:, [0, 2]])
        bad = (ang_d < spec["ang_lo"]) | (ang_d > spec["ang_hi"])
        mask[spec["ang_ijk"][bad].reshape(-1)] = True
    clash_d = _dists(pos, spec["clash_ij"])
    if clash_d.numel() and counts["n_clash"]:
        bad = clash_d < spec["clash_lo"]
        mask[spec["clash_ij"][bad].reshape(-1)] = True
    for group, subst in spec["flats"]:
        if float(max_oop(pos, group)) > _PLANE_TOL:
            mask[list(subst)] = True
    for ring in spec["rings"]:
        if float(max_oop(pos, ring)) < _RING_MIN:
            mask[list(ring)] = True
    return mask


def hinge_loss(pos, spec):
    """键、1–3 距离、碰撞、双键平面、过平的饱和环。"""
    loss = pos.sum() * 0.0
    if not spec["ok"]:
        return loss
    if spec["bond_ij"].numel():
        d = _dists(pos, spec["bond_ij"]).clamp_min(1e-8)
        loss = loss + (
            (spec["bond_lo"] - d).clamp(min=0).pow(2)
            + (d - spec["bond_hi"]).clamp(min=0).pow(2)
        ).mean()
    if spec["ang_ijk"].numel():
        d = _dists(pos, spec["ang_ijk"][:, [0, 2]]).clamp_min(1e-8)
        loss = loss + (
            (spec["ang_lo"] - d).clamp(min=0).pow(2)
            + (d - spec["ang_hi"]).clamp(min=0).pow(2)
        ).mean()
    if spec["clash_ij"].numel():
        d = _dists(pos, spec["clash_ij"]).clamp_min(1e-8)
        loss = loss + (spec["clash_lo"] - d).clamp(min=0).pow(2).mean()
    for group, subst in spec["flats"]:
        idx = torch.tensor(group, dtype=torch.long, device=pos.device)
        x = pos[idx]
        with torch.no_grad():
            centered = x - x.mean(dim=0, keepdim=True)
            _u, _s, vh = torch.linalg.svd(centered, full_matrices=False)
            normal = vh[-1]
            origin = x.mean(dim=0)
        sidx = torch.tensor(subst, dtype=torch.long, device=pos.device)
        dist = ((pos[sidx] - origin) * normal).abs()
        loss = loss + (dist - _PLANE_TOL).clamp(min=0).pow(2).mean()
    for ring in spec["rings"]:
        idx = torch.tensor(ring, dtype=torch.long, device=pos.device)
        x = pos[idx]
        with torch.no_grad():
            centered = x - x.mean(dim=0, keepdim=True)
            _u, _s, vh = torch.linalg.svd(centered, full_matrices=False)
            normal = vh[-1]
            origin = x.mean(dim=0)
        dist = ((x - origin) * normal).abs()
        loss = loss + (_RING_MIN - dist.max()).clamp(min=0).pow(2)
    return loss


def ring_would_flatten(pos, step, rings):
    if not rings or step is None:
        return False
    new = pos + step
    for ring in rings:
        old = float(max_oop(pos, ring))
        nxt = float(max_oop(new, ring))
        if nxt < _RING_MIN and nxt < old - 1e-4:
            return True
    return False


def _local_bonds(edge_index, edge_type, offset):
    src = edge_index[0].detach().cpu().tolist()
    dst = edge_index[1].detach().cpu().tolist()
    types = edge_type.detach().cpu().tolist()
    bonds, orders = [], []
    seen = set()
    for i, j, order in zip(src, dst, types):
        a, b = int(i) - offset, int(j) - offset
        if a >= b or int(order) <= 0:
            continue
        key = (a, b)
        if key in seen:
            continue
        seen.add(key)
        bonds.append(key)
        orders.append(int(order))
    return bonds, orders


def quotient_step(pos, elements, bond_ij, orders):
    """一个分子的几何下降方向，已去掉整体平移。环会被压平则返回 0。"""
    bounds = graph_bounds(elements, bond_ij, orders)
    spec = tensors_on(bounds, pos.device, pos.dtype)
    if not spec["ok"]:
        return torch.zeros_like(pos), spec
    with torch.enable_grad():
        work = pos.detach().clone().requires_grad_(True)
        loss = hinge_loss(work, spec)
        if not loss.requires_grad:
            return torch.zeros_like(pos), spec
        grad = torch.autograd.grad(loss, work, allow_unused=True)[0]
    if grad is None:
        return torch.zeros_like(pos), spec
    step = -torch.nan_to_num(grad.detach())
    step = step - step.mean(dim=0, keepdim=True)
    gap = _max_excess(pos.detach(), spec)
    norm = float(step.norm())
    if norm < 1e-8 or gap <= 0:
        return torch.zeros_like(pos), spec
    step = step / step.norm() * gap
    if ring_would_flatten(pos.detach(), step, spec["rings"]):
        step = torch.zeros_like(pos)
    return step, spec


def _max_excess(pos, spec):
    gaps = []
    if spec["bond_ij"].numel():
        d = _dists(pos, spec["bond_ij"])
        gaps.append((spec["bond_lo"] - d).clamp(min=0).max())
        gaps.append((d - spec["bond_hi"]).clamp(min=0).max())
    if spec["ang_ijk"].numel():
        d = _dists(pos, spec["ang_ijk"][:, [0, 2]])
        gaps.append((spec["ang_lo"] - d).clamp(min=0).max())
        gaps.append((d - spec["ang_hi"]).clamp(min=0).max())
    if spec["clash_ij"].numel():
        d = _dists(pos, spec["clash_ij"])
        gaps.append((spec["clash_lo"] - d).clamp(min=0).max())
    for group, _subst in spec["flats"]:
        over = float(max_oop(pos, group)) - _PLANE_TOL
        if over > 0:
            gaps.append(pos.new_tensor(over))
    if not gaps:
        return 0.0
    return float(torch.stack(gaps).max())


def flow_corrections(pos, batch, v_cls, edge_index, edge_type, prot_pos, prot_batch, prot_z, atom_mode):
    """逐分子的几何下降和蛋白推开，单位是坐标位移，尚未按采样步长封顶。"""
    from utils.transforms import get_atomic_number_from_index

    geo = torch.zeros_like(pos)
    prot = torch.zeros_like(pos)
    if batch.numel() == 0:
        return geo, prot
    n_graph = int(batch.max().item()) + 1
    counts = torch.bincount(batch.detach().long().cpu(), minlength=n_graph)
    offset = 0
    for g in range(n_graph):
        n = int(counts[g])
        if n == 0:
            continue
        sl = slice(offset, offset + n)
        elements = get_atomic_number_from_index(v_cls[sl].detach().cpu(), atom_mode)
        e_mask = (edge_index[0] >= offset) & (edge_index[0] < offset + n)
        bonds, orders = _local_bonds(edge_index[:, e_mask], edge_type[e_mask], offset)
        step, _spec = quotient_step(pos[sl], elements, bonds, orders)
        geo[sl] = step
        if prot_pos is not None and prot_batch is not None:
            pmask = prot_batch == g
            if int(pmask.sum()) > 0:
                prot[sl] = protein_step(
                    pos[sl], prot_pos[pmask], elements, prot_z[pmask],
                )
        offset += n
    return geo, prot


def protein_step(pos, prot, lig_z, prot_z):
    """贴上蛋白范德华半径 0.75 倍的原子，沿远离方向推开缺口。"""
    if prot is None or prot.numel() == 0 or pos.numel() == 0:
        return torch.zeros_like(pos)
    lig_r = torch.tensor([vdw_radius(z) for z in lig_z], dtype=pos.dtype, device=pos.device)
    prot_r = torch.tensor([vdw_radius(z) for z in prot_z], dtype=pos.dtype, device=pos.device)
    delta = pos.detach()[:, None, :] - prot.detach()[None, :, :]
    dist = delta.norm(dim=-1).clamp_min(1e-8)
    limit = _PROT_FRAC * (lig_r[:, None] + prot_r[None, :])
    gap = limit - dist
    gap = torch.where(gap > 0, gap, torch.zeros_like(gap))
    worst = gap.argmax(dim=1)
    take = gap.max(dim=1).values > 0
    gather = worst.view(-1, 1, 1).expand(-1, 1, 3)
    vec = delta.gather(1, gather).squeeze(1)
    vec = vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    mag = gap.max(dim=1).values.unsqueeze(-1)
    step = vec * mag
    step = torch.where(take.unsqueeze(-1), step, torch.zeros_like(step))
    return step


def protein_clash_count(pos, prot, lig_z, prot_z):
    step = protein_step(pos, prot, lig_z, prot_z)
    return int((step.norm(dim=-1) > 1e-8).sum())


def capped_protein_push(pos, prot, lig_z, prot_z, step_clip):
    raw = protein_step(pos, prot, lig_z, prot_z)
    norm = raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    clipped = raw * (float(step_clip) / norm).clamp(max=1.0)
    return pos + clipped
