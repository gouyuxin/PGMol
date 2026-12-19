"""ModePAFlow：热点占用、步长预算引导、集合级多样性。

不依赖 ProLIF。采样器在 guide_budget_frac / bond_budget_frac 为 None 时
不调用这里的缩放，原有引导强度保持不变。
"""
from __future__ import annotations

import math
from collections import Counter

import torch


def scale_to_budget(correction, reference, batch, frac, eps=1e-8):
    """把每个分子上的修正向量缩到不超过 frac * ||reference||。

    correction、reference：[N, 3]。batch：[N] 的分子下标。
    frac <= 0 时修正置零。reference 范数接近 0 时修正置零。
    """
    frac = float(frac)
    n_graph = int(batch.max().item()) + 1 if batch.numel() else 0
    if n_graph == 0:
        return correction
    c2 = torch.zeros(n_graph, device=correction.device, dtype=correction.dtype)
    r2 = torch.zeros(n_graph, device=correction.device, dtype=correction.dtype)
    c2.index_add_(0, batch, correction.detach().pow(2).sum(dim=-1))
    r2.index_add_(0, batch, reference.detach().pow(2).sum(dim=-1))
    c = c2.clamp_min(0).sqrt()
    r = r2.clamp_min(0).sqrt()
    cap = r * frac
    scale = torch.ones_like(c)
    if frac <= 0:
        scale = torch.zeros_like(c)
    else:
        shrink = c > cap
        scale = torch.where(shrink, cap / c.clamp_min(eps), scale)
        scale = torch.where(r < eps, torch.zeros_like(scale), scale)
    return correction * scale[batch].unsqueeze(-1)


def assign_hotspots(num_graphs, n_hotspots, cursor, device):
    """同一口袋的连续样本轮流指向不同热点。返回 [G] 下标和新 cursor。"""
    k = max(int(n_hotspots), 1)
    assign = (torch.arange(num_graphs, device=device) + int(cursor)) % k
    return assign, int(cursor) + int(num_graphs)


def hotspot_occupancy(pos, batch, hotspots, cutoff):
    """几何占用向量。pos [N,3]，hotspots [G,K,3]，返回 [G,K]，1 表示该热点 cutoff 内有原子。"""
    g, k, _ = hotspots.shape
    occ = torch.zeros(g, k, device=pos.device, dtype=torch.float32)
    cutoff = float(cutoff)
    for i in range(g):
        atoms = pos[batch == i]
        if atoms.numel() == 0:
            continue
        dist = torch.cdist(atoms.float(), hotspots[i].float())
        occ[i] = (dist.min(dim=0).values <= cutoff).float()
    return occ


def _hamming(a, b):
    if tuple(a.shape) != tuple(b.shape):
        return 0.0
    return float((a != b).float().mean().item())


def _pairwise_mean(rows):
    n = len(rows)
    if n < 2:
        return 0.0
    acc = 0.0
    n_pair = 0
    for i in range(n):
        for j in range(i + 1, n):
            acc += _hamming(rows[i], rows[j])
            n_pair += 1
    return acc / n_pair


def occupancy_diversity(occupancies):
    """平均成对汉明距离，以及不同占用模式数、模式分布熵。"""
    rows = []
    for row in occupancies:
        if row is None:
            continue
        if not torch.is_tensor(row):
            row = torch.as_tensor(row, dtype=torch.float32)
        rows.append(row.detach().float().cpu().view(-1))
    n = len(rows)
    if n == 0:
        return {'n': 0, 'mean_hamming': 0.0, 'n_modes': 0, 'mode_entropy': 0.0}
    hamming = _pairwise_mean(rows)
    keys = [tuple(int(x) for x in (r > 0.5).tolist()) for r in rows]
    counts = Counter(keys)
    entropy = 0.0
    for c in counts.values():
        p = c / n
        entropy -= p * math.log(p + 1e-12)
    return {
        'n': n,
        'mean_hamming': float(hamming),
        'n_modes': len(counts),
        'mode_entropy': float(entropy),
    }


def morgan_distance(mols):
    """平均成对 1-Tanimoto。RDKit 不可用或分子为空时返回 0。"""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, DataStructs
    except Exception:
        return 0.0
    fps = []
    for mol in mols:
        if mol is None:
            continue
        try:
            fp = AllChem.GetMorganFingerprintAsBitVect(Chem.RemoveHs(mol), 2, nBits=2048)
        except Exception:
            continue
        fps.append(fp)
    if len(fps) < 2:
        return 0.0
    acc = 0.0
    n_pair = 0
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            acc += 1.0 - float(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
            n_pair += 1
    return acc / n_pair


def pocket_mode_summary(mols, occupancies):
    """一个口袋的采样结果：骨架距离 + 热点占用多样性。"""
    paired_mols = []
    paired_occ = []
    for mol, occ in zip(mols or [], occupancies or []):
        if mol is None or occ is None:
            continue
        paired_mols.append(mol)
        paired_occ.append(occ)
    occ_stats = occupancy_diversity(paired_occ)
    return {
        'n': occ_stats['n'],
        'mean_hamming': occ_stats['mean_hamming'],
        'n_modes': occ_stats['n_modes'],
        'mode_entropy': occ_stats['mode_entropy'],
        'mean_scaffold_distance': morgan_distance(paired_mols),
    }


def set_diversity(occupancies):
    """一组占用向量的平均成对汉明距离。不足两条时为 0。"""
    return occupancy_diversity(occupancies)['mean_hamming']


def leave_one_out_advantages(utility, occupancies, diversity_weight=1.0):
    """SGRPO 式优势：组内归一化的（效用 + λ * 留一多样性贡献）。

    utility：长度 N 的标量列表。occupancies：与之对齐的占用向量。
    多样性贡献 = 全组多样性 − 去掉该样本后的多样性。
    """
    n = len(utility)
    if n == 0:
        return []
    full = set_diversity(occupancies)
    credit = []
    for i in range(n):
        held = [occupancies[j] for j in range(n) if j != i]
        credit.append(full - set_diversity(held))
    raw = [
        float(utility[i]) + float(diversity_weight) * float(credit[i])
        for i in range(n)
    ]
    mean = sum(raw) / n
    var = sum((x - mean) ** 2 for x in raw) / n
    std = math.sqrt(var) + 1e-8
    return [(x - mean) / std for x in raw]


def _self_check():
    pos = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    batch = torch.tensor([0, 0, 1])
    hotspots = torch.tensor([
        [[0.1, 0.0, 0.0], [4.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]],
    ])
    occ = hotspot_occupancy(pos, batch, hotspots, cutoff=0.5)
    assert occ.tolist() == [[1.0, 0.0], [1.0, 0.0]], occ.tolist()

    ref = torch.ones(4, 3)
    corr = torch.ones(4, 3) * 10
    b = torch.tensor([0, 0, 1, 1])
    scaled = scale_to_budget(corr, ref, b, frac=0.5)
    # ||ref|| per graph = sqrt(2*3)=sqrt(6); cap = 0.5*sqrt(6); ||corr|| was 10*sqrt(6)
    cap = 0.5 * (6 ** 0.5)
    got = scaled[b == 0].norm().item()
    assert abs(got - cap) < 1e-4, (got, cap)

    rows = [torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]
    stats = occupancy_diversity(rows)
    assert stats['n_modes'] == 2
    adv = leave_one_out_advantages([1.0, 0.0, 0.0], rows, diversity_weight=1.0)
    assert len(adv) == 3
    assert abs(sum(adv)) < 1e-5
    print('mode_paflow self-check ok', stats)


if __name__ == '__main__':
    _self_check()
