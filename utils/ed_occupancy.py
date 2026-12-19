"""
配体电子密度（ED）网格：加载、三线性插值、占有损失。

网格格式与 ESP 相同（origin / spacing / grid npz），由
`scripts/preprocess_pocket_ed.py` 用 ED2Mol Pocket2ED 离线写出。

约定：L = -mean_i rho(x_i)。越小表示原子越落在高密度区。
采样时 dx -= ed_grad_w * ∇L，把原子拉进电子云。
"""

from __future__ import annotations

import torch

from utils.esp_complementarity import (
    ESPGrid,
    ESPGridCache,
    trilinear_interpolate,
)

EDGrid = ESPGrid
EDGridCache = ESPGridCache


def occupancy_energy(pos, origin, spacing, grid):
    """单个分子：E = -mean(rho)。越小越好。"""
    rho = trilinear_interpolate(origin, spacing, grid, pos)
    return -rho.mean()


def batch_ed_occupancy(pos, batch_ligand, protein_filenames, ed_cache):
    """
    按图计算 E_g = -mean_{i in g} rho(x_i)。
    返回 (G,) 与 valid mask；缺失网格的图填 0。
    """
    device = pos.device
    num_graphs = int(batch_ligand.max().item()) + 1
    energies = torch.zeros(num_graphs, device=device, dtype=torch.float32)
    valid = torch.zeros(num_graphs, device=device, dtype=torch.bool)

    if isinstance(protein_filenames, str):
        protein_filenames = [protein_filenames]

    for g in range(num_graphs):
        if g >= len(protein_filenames):
            continue
        fn = protein_filenames[g]
        if isinstance(fn, (bytes, bytearray)):
            fn = fn.decode()
        packed = ed_cache.get_torch(fn, device)
        if packed is None:
            continue
        origin, spacing, grid, _, _ = packed
        mask = batch_ligand == g
        if mask.sum() == 0:
            continue
        energies[g] = occupancy_energy(pos[mask], origin, spacing, grid)
        valid[g] = True
    return energies, valid
