"""
口袋静电势网格加载、三线性插值、配体电荷与静电互补损失。

约定：E = sum_i q_i * phi(x_i)（kT/e * e），越小表示互补越好（异号接触）。
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# torch / scatter 延迟到训练侧函数再导入，便于预处理脚本在无 torch 环境运行

# 粗粒度元素部分电荷（无 Gasteiger 时的可微近似；采样/训练共用）
ELEMENT_PARTIAL_CHARGE = {
    1: 0.06,   # H
    6: 0.00,   # C
    7: -0.40,  # N
    8: -0.50,  # O
    9: -0.25,  # F
    15: 0.40,  # P
    16: -0.20, # S
    17: -0.20, # Cl
    35: -0.15, # Br
    53: -0.10, # I
}


def pocket_key_from_filename(protein_filename: str) -> str:
    """稳定文件名：把路径分隔符换成 __。"""
    s = protein_filename.replace('\\', '/').lstrip('./')
    s = re.sub(r'[^A-Za-z0-9._/-]+', '_', s)
    return s.replace('/', '__')


def charges_from_atomic_numbers(atomic_numbers: Union[Sequence[int], 'torch.Tensor']):
    import torch
    if torch.is_tensor(atomic_numbers):
        zs = atomic_numbers.detach().cpu().tolist()
        device = atomic_numbers.device
        dtype = torch.float32
    else:
        zs = list(atomic_numbers)
        device = torch.device('cpu')
        dtype = torch.float32
    vals = [float(ELEMENT_PARTIAL_CHARGE.get(int(z), 0.0)) for z in zs]
    return torch.tensor(vals, device=device, dtype=dtype)


def charges_from_ligand_type_indices(ligand_v, mode: str = 'add_aromatic'):
    """采样期：由原子类型索引得到部分电荷。ligand_v: (N,) long。"""
    import torch
    from utils.transforms import get_atomic_number_from_index
    if ligand_v.dim() > 1:
        ligand_v = ligand_v.argmax(dim=-1)
    zs = get_atomic_number_from_index(ligand_v.detach().cpu(), mode=mode)
    return charges_from_atomic_numbers(
        torch.tensor(zs, device=ligand_v.device, dtype=torch.long)
    )


def soft_charges_from_v_prob(v_prob, mode: str = 'add_aromatic'):
    """
    v_prob: (N, K) — 用类型概率对元素电荷做软加权（采样引导更稳）。
    """
    import torch
    from utils.transforms import (
        MAP_INDEX_TO_ATOM_TYPE_ONLY,
        MAP_INDEX_TO_ATOM_TYPE_AROMATIC,
        MAP_INDEX_TO_ATOM_TYPE_FULL,
    )
    k = v_prob.size(-1)
    table = []
    for i in range(k):
        if mode == 'basic':
            z = MAP_INDEX_TO_ATOM_TYPE_ONLY[i]
        elif mode == 'add_aromatic':
            z = MAP_INDEX_TO_ATOM_TYPE_AROMATIC[i][0]
        else:
            z = MAP_INDEX_TO_ATOM_TYPE_FULL[i][0]
        table.append(float(ELEMENT_PARTIAL_CHARGE.get(int(z), 0.0)))
    q_tab = torch.tensor(table, device=v_prob.device, dtype=v_prob.dtype)
    return (v_prob * q_tab).sum(dim=-1)


def reflect_through_plane(pos, center, normal):
    """关于平面 (center, normal) 反射。pos: (N,3)."""
    n = normal / (normal.norm() + 1e-8)
    d = ((pos - center) * n).sum(dim=-1, keepdim=True)
    return pos - 2.0 * d * n


def pocket_plane_from_coords(protein_pos):
    """PCA：中心 + 最薄轴法向。"""
    import torch
    center = protein_pos.mean(dim=0)
    x = protein_pos - center
    cov = (x.t() @ x) / max(protein_pos.size(0), 1)
    evals, evecs = torch.linalg.eigh(cov)
    normal = evecs[:, 0]
    normal = normal / (normal.norm() + 1e-8)
    return center, normal


def cavity_oriented_plane_from_coords(
    protein_pos,
    probe_offset=2.5,
    plane_radius=5.0,
    n_radial=8,
    n_angular=16,
    crowding_cutoff=4.0,
):
    """
    口袋 PCA 平面 + 密度不对称空腔定向（无配体）。

    与离线 apbs pocket-only 分析一致：
      1) PCA：中心 pc，法向取最薄轴 n，面内轴 u,v
      2) 在面内磁盘上取探针，沿 ±n 偏移 probe_offset
      3) 拥挤度 = 探针周围 crowding_cutoff 内蛋白原子均值
      4) 空腔侧 = 更空（拥挤度更低）的一侧；+n_cav 指向空腔

    返回 (pc, n_cav, info)；info 含 crowding_pos/neg（相对 n_cav）。
    """
    import math
    import torch

    if protein_pos is None or protein_pos.numel() == 0:
        raise ValueError('protein_pos is empty')

    dtype = protein_pos.dtype
    device = protein_pos.device
    pc = protein_pos.mean(dim=0)
    x = protein_pos - pc
    cov = (x.t() @ x) / max(protein_pos.size(0), 1)
    evals, evecs = torch.linalg.eigh(cov)
    n = evecs[:, 0]
    n = n / (n.norm() + 1e-8)
    u, v = evecs[:, 1], evecs[:, 2]

    rs = torch.linspace(0.0, float(plane_radius), int(n_radial), device=device, dtype=dtype)
    thetas = torch.linspace(
        0.0, 2.0 * math.pi, int(n_angular) + 1, device=device, dtype=dtype)[:-1]
    plane_pts = []
    for r in rs:
        for th in thetas:
            plane_pts.append(pc + r * torch.cos(th) * u + r * torch.sin(th) * v)
    plane_pts = torch.stack(plane_pts, dim=0)

    off = float(probe_offset)
    cut = float(crowding_cutoff)

    def _crowding(probes):
        # probes [P,3], protein [N,3] → 平均邻居数
        d = torch.cdist(probes, protein_pos)
        return (d < cut).float().sum(dim=-1).mean()

    crowd_p = _crowding(plane_pts + off * n)
    crowd_m = _crowding(plane_pts - off * n)
    if float(crowd_p) <= float(crowd_m):
        n_cav = n
        crowd_cav, crowd_opp = crowd_p, crowd_m
    else:
        n_cav = -n
        crowd_cav, crowd_opp = crowd_m, crowd_p

    info = {
        'crowding_cavity': crowd_cav,
        'crowding_opposite': crowd_opp,
        'probe_offset': off,
        'evals': evals,
    }
    return pc, n_cav, info


class ESPGrid:
    """单个口袋的 APBS 势场（原始 PDB 坐标，单位 kT/e）。"""

    def __init__(self, origin: np.ndarray, spacing: np.ndarray, grid: np.ndarray,
                 center: Optional[np.ndarray] = None, normal: Optional[np.ndarray] = None):
        self.origin = np.asarray(origin, dtype=np.float32)
        self.spacing = np.asarray(spacing, dtype=np.float32)
        self.grid = np.asarray(grid)  # (nx,ny,nz)
        self.center = None if center is None else np.asarray(center, dtype=np.float32)
        self.normal = None if normal is None else np.asarray(normal, dtype=np.float32)

    @property
    def shape(self):
        return self.grid.shape

    def save_npz(self, path: str):
        # 原子写入：先写 .partial 再 rename，避免训练读到写了一半的 zip
        path = str(path)
        tmp = path + '.partial'
        with open(tmp, 'wb') as f:
            np.savez_compressed(
                f,
                origin=self.origin,
                spacing=self.spacing,
                grid=self.grid.astype(np.float16),
                center=self.center if self.center is not None else np.zeros(3, np.float32),
                normal=self.normal if self.normal is not None else np.array([0, 0, 1], np.float32),
            )
        os.replace(tmp, path)

    @staticmethod
    def load_npz(path: str) -> 'ESPGrid':
        z = np.load(path)
        return ESPGrid(
            origin=z['origin'],
            spacing=z['spacing'],
            grid=z['grid'].astype(np.float32),
            center=z['center'] if 'center' in z.files else None,
            normal=z['normal'] if 'normal' in z.files else None,
        )


def read_apbs_dx(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取 APBS OpenDX：返回 origin, spacing(3,), grid(nx,ny,nz) F-order。"""
    with open(path) as f:
        lines = f.readlines()
    i = 0
    while not lines[i].startswith('object 1'):
        i += 1
    nx, ny, nz = [int(x) for x in lines[i].split()[-3:]]
    i += 1
    origin = np.array([float(x) for x in lines[i].split()[1:4]], dtype=np.float32)
    i += 1
    deltas = []
    for _ in range(3):
        deltas.append([float(x) for x in lines[i].split()[1:4]])
        i += 1
    spacing = np.array([deltas[0][0], deltas[1][1], deltas[2][2]], dtype=np.float32)
    while not lines[i].startswith('object 3'):
        i += 1
    i += 1
    data = []
    while i < len(lines):
        if lines[i] and lines[i][0].isalpha():
            break
        data.extend(float(x) for x in lines[i].split())
        i += 1
    grid = np.asarray(data, dtype=np.float32).reshape((nx, ny, nz), order='F')
    return origin, spacing, grid


def trilinear_interpolate(origin, spacing, grid, pts):
    """
    origin/spacing: (3,), grid: (nx,ny,nz), pts: (N,3) → phi (N,)
    越界点 clamp 到边界内。
    """
    nx, ny, nz = grid.shape
    g = (pts - origin) / spacing.clamp_min(1e-6)
    x0 = g[:, 0].floor().long().clamp(0, nx - 2)
    y0 = g[:, 1].floor().long().clamp(0, ny - 2)
    z0 = g[:, 2].floor().long().clamp(0, nz - 2)
    xd = (g[:, 0] - x0.float()).clamp(0, 1)
    yd = (g[:, 1] - y0.float()).clamp(0, 1)
    zd = (g[:, 2] - z0.float()).clamp(0, 1)

    c000 = grid[x0, y0, z0]
    c100 = grid[x0 + 1, y0, z0]
    c010 = grid[x0, y0 + 1, z0]
    c110 = grid[x0 + 1, y0 + 1, z0]
    c001 = grid[x0, y0, z0 + 1]
    c101 = grid[x0 + 1, y0, z0 + 1]
    c011 = grid[x0, y0 + 1, z0 + 1]
    c111 = grid[x0 + 1, y0 + 1, z0 + 1]

    c00 = c000 * (1 - xd) + c100 * xd
    c01 = c001 * (1 - xd) + c101 * xd
    c10 = c010 * (1 - xd) + c110 * xd
    c11 = c011 * (1 - xd) + c111 * xd
    c0 = c00 * (1 - yd) + c10 * yd
    c1 = c01 * (1 - yd) + c11 * yd
    return c0 * (1 - zd) + c1 * zd


def electrostatic_energy(pos, charge, origin, spacing, grid):
    """单个分子：E = sum q*phi，标量。"""
    phi = trilinear_interpolate(origin, spacing, grid, pos)
    return (charge * phi).sum()


class ESPGridCache:
    """按 protein_filename 缓存 ESP npz。

    注意：网格约 2–8MB/口袋，不可无上限地常驻 GPU，否则训练扫过大量口袋会 OOM。
    - CPU 侧用 LRU 限制份数
    - GPU 侧默认不缓存，每次 forward 临时拷贝
    """

    def __init__(
        self,
        esp_dir: str,
        device=None,
        max_cpu_cache: int = 256,
        max_gpu_cache: int = 0,
    ):
        from collections import OrderedDict
        self.esp_dir = esp_dir
        self.device = device
        self.max_cpu_cache = int(max_cpu_cache)
        self.max_gpu_cache = int(max_gpu_cache)
        self._cache: 'OrderedDict[str, ESPGrid]' = OrderedDict()
        self._torch_cache: 'OrderedDict[str, tuple]' = OrderedDict()

    def path_for(self, protein_filename: str) -> str:
        return os.path.join(self.esp_dir, pocket_key_from_filename(protein_filename) + '.npz')

    def has(self, protein_filename: str) -> bool:
        return os.path.isfile(self.path_for(protein_filename))

    def clear(self):
        self._cache.clear()
        self._torch_cache.clear()

    def get(self, protein_filename: str) -> Optional[ESPGrid]:
        key = protein_filename
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        path = self.path_for(key)
        if not os.path.isfile(path):
            return None
        try:
            grid = ESPGrid.load_npz(path)
        except Exception:
            # 常见于预处理尚未写完（BadZipFile）或损坏文件；当作缺失跳过
            return None
        self._cache[key] = grid
        self._cache.move_to_end(key)
        while self.max_cpu_cache > 0 and len(self._cache) > self.max_cpu_cache:
            self._cache.popitem(last=False)
        return grid

    def get_torch(self, protein_filename: str, device):
        """返回 origin, spacing, grid, center, normal（torch）。默认不常驻 GPU。"""
        import torch
        cache_key = f'{protein_filename}@{device}'
        if self.max_gpu_cache > 0 and cache_key in self._torch_cache:
            self._torch_cache.move_to_end(cache_key)
            return self._torch_cache[cache_key]
        g = self.get(protein_filename)
        if g is None:
            return None
        # 网格保持 float16 上 GPU 可再省一半；插值时再升到 float32
        grid_np = g.grid
        if grid_np.dtype != np.float16:
            grid_t = torch.as_tensor(grid_np, device=device, dtype=torch.float32)
        else:
            grid_t = torch.as_tensor(grid_np, device=device, dtype=torch.float16).float()
        out = (
            torch.as_tensor(g.origin, device=device, dtype=torch.float32),
            torch.as_tensor(g.spacing, device=device, dtype=torch.float32),
            grid_t,
            torch.as_tensor(
                g.center if g.center is not None else np.zeros(3, np.float32),
                device=device, dtype=torch.float32),
            torch.as_tensor(
                g.normal if g.normal is not None else np.array([0, 0, 1], np.float32),
                device=device, dtype=torch.float32),
        )
        if self.max_gpu_cache > 0:
            self._torch_cache[cache_key] = out
            self._torch_cache.move_to_end(cache_key)
            while len(self._torch_cache) > self.max_gpu_cache:
                self._torch_cache.popitem(last=False)
        return out


def batch_esp_energies(pos, charge, batch_ligand, protein_filenames, esp_cache):
    """
    按图计算 E_g = sum_{i in g} q_i phi(x_i)。
    返回 (G,)；缺失网格的图填 0 且不参与后续 mean（由 mask 处理）。
    """
    import torch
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
        packed = esp_cache.get_torch(fn, device)
        if packed is None:
            continue
        origin, spacing, grid, _, _ = packed
        mask = batch_ligand == g
        if mask.sum() == 0:
            continue
        energies[g] = electrostatic_energy(pos[mask], charge[mask], origin, spacing, grid)
        valid[g] = True
    return energies, valid


def esp_complementarity_loss(
    pred_pos_orig,
    gt_pos_orig,
    charge,
    batch_ligand,
    protein_filenames,
    esp_cache,
    protein_pos_orig=None,
    batch_protein=None,
    margin: float = 0.5,
    use_mirror_contrast: bool = True,
):
    """
    L_esp: mean(E(pred))
    L_esp_ctr: softplus(E(pred) - E(mirror_gt) + margin)  （希望 pred 优于镜像 GT）
    """
    import torch.nn.functional as F

    E_pred, valid = batch_esp_energies(
        pred_pos_orig, charge, batch_ligand, protein_filenames, esp_cache)

    if valid.any():
        loss_esp = E_pred[valid].mean()
    else:
        loss_esp = pred_pos_orig.new_zeros(())

    loss_ctr = pred_pos_orig.new_zeros(())
    if use_mirror_contrast and valid.any():
        device = gt_pos_orig.device
        mirror_pos = gt_pos_orig.clone()
        num_graphs = int(batch_ligand.max().item()) + 1
        for g in range(num_graphs):
            if g >= len(protein_filenames) or not bool(valid[g]):
                continue
            fn = protein_filenames[g]
            if isinstance(fn, (bytes, bytearray)):
                fn = fn.decode()
            packed = esp_cache.get_torch(fn, device)
            if packed is None:
                continue
            _, _, _, center, normal = packed
            if center.abs().sum() < 1e-8 and protein_pos_orig is not None and batch_protein is not None:
                center, normal = pocket_plane_from_coords(protein_pos_orig[batch_protein == g])
            m = batch_ligand == g
            mirror_pos[m] = reflect_through_plane(gt_pos_orig[m], center, normal)

        E_mirror, valid_m = batch_esp_energies(
            mirror_pos, charge, batch_ligand, protein_filenames, esp_cache)
        both = valid & valid_m
        if both.any():
            loss_ctr = F.softplus(E_pred[both] - E_mirror[both].detach() + margin).mean()

    return {
        'loss_esp': loss_esp,
        'loss_esp_ctr': loss_ctr,
        'esp_valid_frac': valid.float().mean() if valid.numel() else pred_pos_orig.new_zeros(()),
    }
