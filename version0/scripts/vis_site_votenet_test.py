#!/usr/bin/env python
"""
用预训练 SiteVoteNetESP 对测试集某一例预测结合位点并可视化。

示例（test #61）：
  python scripts/vis_site_votenet_test.py \\
    --ckpt logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt \\
    --idx 61 \\
    --out_dir results/site_vis_61
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import torch
from torch_geometric.transforms import Compose
from torch_scatter import scatter_mean

import utils.misc as misc
import utils.transforms as trans
from datasets import get_dataset
from models.common import add_batch_global_protein_residue_id
from models.site_votenet_esp import SiteVoteNetESP
from utils.esp_complementarity import (
    ESPGridCache,
    cavity_oriented_plane_from_coords,
)


def _as_filename(x):
    if x is None:
        return None
    if isinstance(x, (bytes, bytearray)):
        return x.decode()
    return str(x)


def _write_markers_pdb(path, protein_pos, ligand_pos, markers):
    """markers: list of (xyz[3], name, element) in Å."""
    lines = []
    serial = 1
    for p in protein_pos:
        lines.append(
            f'ATOM  {serial:5d}  CA  PRO A{1:4d}    '
            f'{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00 20.00           C  '
        )
        serial += 1
    for p in ligand_pos:
        lines.append(
            f'HETATM{serial:5d}  C   LIG A{2:4d}    '
            f'{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}  1.00 30.00           C  '
        )
        serial += 1
    resi = 100
    for xyz, name, elem in markers:
        nm = (name + '   ')[:3]
        el = (elem + '  ')[:2]
        lines.append(
            f'HETATM{serial:5d}  {nm} {name[:3].upper():3s} A{resi:4d}    '
            f'{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 50.00          {el:>2s}  '
        )
        serial += 1
        resi += 1
    lines.append('END')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--idx', type=int, default=61)
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--config', type=str, default='configs/training_site_votenet.yml')
    parser.add_argument('--esp_dir', type=str, default=None)
    parser.add_argument('--out_dir', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--top_k', type=int, default=3)
    args = parser.parse_args()

    ckpt_path = os.path.abspath(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    site_cfg = ckpt.get('config')
    if site_cfg is None:
        site_cfg = misc.load_config(args.config)

    data_cfg = misc.load_config(args.config).data
    # 优先用 ckpt 里的 data 配置
    if hasattr(site_cfg, 'data'):
        data_cfg = site_cfg.data

    esp_dir = args.esp_dir or getattr(data_cfg, 'esp_dir', None)
    out_dir = args.out_dir or os.path.join(
        ROOT, 'results', f'site_vis_{args.split}{args.idx}')
    os.makedirs(out_dir, exist_ok=True)

    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(
        getattr(getattr(data_cfg, 'transform', data_cfg), 'ligand_atom_mode', 'add_aromatic')
        if hasattr(data_cfg, 'transform') else 'add_aromatic'
    )
    # safer
    lig_mode = 'add_aromatic'
    if hasattr(data_cfg, 'transform') and hasattr(data_cfg.transform, 'ligand_atom_mode'):
        lig_mode = data_cfg.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(lig_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform = Compose([
        protein_featurizer, ligand_featurizer, bond_featurizer,
        trans.NormalizeVina(data_cfg.name),
    ])

    print('Loading dataset...')
    _, subsets = get_dataset(config=data_cfg, transform=transform)
    ds = subsets[args.split]
    data = ds[args.idx]
    # 单样本补齐 batch 字段，才能构造 protein_residue_id_global
    n_prot = data.protein_pos.size(0)
    n_lig = data.ligand_pos.size(0)
    data.protein_element_batch = torch.zeros(n_prot, dtype=torch.long)
    data.ligand_element_batch = torch.zeros(n_lig, dtype=torch.long)
    add_batch_global_protein_residue_id(data)
    if not hasattr(data, 'protein_residue_id_global'):
        # 兜底：用残基局部 id（单图时即全局）
        if hasattr(data, 'protein_atom_to_residue'):
            data.protein_residue_id_global = data.protein_atom_to_residue.long()
        else:
            raise RuntimeError('无法构造 protein_residue_id_global，请检查数据字段')

    device = torch.device(args.device)
    model = SiteVoteNetESP(
        site_cfg, protein_atom_feature_dim=protein_featurizer.feature_dim,
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    esp_cache = None
    if esp_dir and os.path.isdir(esp_dir):
        esp_cache = ESPGridCache(esp_dir)
        print(f'ESP cache: {esp_dir}')

    protein_pos = data.protein_pos.to(device)
    protein_v = data.protein_atom_feature.float().to(device)
    batch_protein = data.protein_element_batch.to(device)
    ligand_pos = data.ligand_pos.to(device)
    batch_ligand = data.ligand_element_batch.to(device)
    res_id = data.protein_residue_id_global.to(device)
    atom_name = getattr(data, 'protein_atom_name', None)
    pfn = _as_filename(getattr(data, 'protein_filename', None))
    lfn = _as_filename(getattr(data, 'ligand_filename', None))
    protein_filenames = [pfn] if pfn else None

    pocket_com = scatter_mean(protein_pos, batch_protein, dim=0)[0]
    gt_com = scatter_mean(ligand_pos, batch_ligand, dim=0)[0]

    with torch.no_grad():
        # 训练同款：单中心 mean-shift + cavity
        pred = model.forward_votes(
            protein_v, protein_pos, batch_protein, res_id, atom_name,
            protein_filenames=protein_filenames, esp_cache=esp_cache,
        )
        c0 = None
        if pred is not None:
            c0 = model.aggregate_site_centers(
                pred['vote_xyz'], pred['vote_conf'], pred['batch_residue'], 1,
                protein_pos=protein_pos, batch_protein=batch_protein,
                protein_filenames=protein_filenames, esp_cache=esp_cache,
            )[0]
            # mean-shift 前（未定侧）
            vf = pred['vote_xyz'].size(1)
            xyz = pred['vote_xyz'].reshape(-1, 3)
            conf = pred['vote_conf'].reshape(-1)
            import torch.nn.functional as F
            w = F.softplus(conf / max(model.vote_conf_temperature, 1e-6))
            c_raw = model._soft_meanshift(
                xyz, w, torch.zeros(xyz.size(0), dtype=torch.long, device=device), 1,
                bandwidth=model.site_meanshift_bandwidth,
                n_iters=model.site_meanshift_iters,
            )[0]
        else:
            c_raw = pocket_com
            c0 = pocket_com

        centers, scores = model.predict_sites_from_protein(
            protein_v, protein_pos, batch_protein, res_id, atom_name,
            protein_filenames=protein_filenames, esp_cache=esp_cache,
            top_k=args.top_k,
        )
        centers = centers[0]  # [K,3]
        scores = scores[0]
        best_k = int(scores.argmax().item())
        c_best = centers[best_k]

    # cavity plane diagnostics
    pc, n_cav, cav_info = cavity_oriented_plane_from_coords(protein_pos.cpu())
    pc = pc.to(device)
    n_cav = n_cav.to(device)

    def signed(x):
        return float(((x - pc) * n_cav).sum().item())

    err_c0 = float((c0 - gt_com).norm().item())
    err_best = float((c_best - gt_com).norm().item())
    err_raw = float((c_raw - gt_com).norm().item())
    err_pcom = float((pocket_com - gt_com).norm().item())

    summary = []
    summary.append(f'ckpt: {ckpt_path}')
    summary.append(f'split={args.split} idx={args.idx}')
    summary.append(f'protein: {pfn}')
    summary.append(f'ligand:  {lfn}')
    summary.append(f'pocket_com → GT COM: {err_pcom:.3f} Å')
    summary.append(f'mean-shift raw → GT: {err_raw:.3f} Å | signed(n_cav)={signed(c_raw):+.2f}')
    summary.append(f'aggregate(+cavity) → GT: {err_c0:.3f} Å | signed={signed(c0):+.2f}')
    summary.append(f'multi-peak best(k={best_k}) → GT: {err_best:.3f} Å | signed={signed(c_best):+.2f}')
    summary.append(f'GT COM signed(n_cav)={signed(gt_com):+.2f}')
    summary.append(f'cavity crowding_gap≈{cav_info.get("crowding_gap", "n/a")}')
    for k in range(centers.size(0)):
        summary.append(
            f'  peak[{k}] score={float(scores[k]):.4f} '
            f'err={float((centers[k]-gt_com).norm()):.3f} Å '
            f'signed={signed(centers[k]):+.2f}'
        )
    text = '\n'.join(summary)
    print(text)
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
        f.write(text + '\n')

    # ---- matplotlib ----
    P = protein_pos.detach().cpu().numpy()
    L = ligand_pos.detach().cpu().numpy()
    gt = gt_com.detach().cpu().numpy()
    pcom = pocket_com.detach().cpu().numpy()
    craw = c_raw.detach().cpu().numpy()
    csel = c0.detach().cpu().numpy()
    cbest = c_best.detach().cpu().numpy()
    peaks = centers.detach().cpu().numpy()
    pc_np = pc.detach().cpu().numpy()
    n_np = n_cav.detach().cpu().numpy()

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    # subsample protein for clarity
    step = max(1, len(P) // 800)
    ax.scatter(P[::step, 0], P[::step, 1], P[::step, 2],
               c='#9aa0a6', s=4, alpha=0.35, label='pocket')
    ax.scatter(L[:, 0], L[:, 1], L[:, 2], c='#1a73e8', s=28, alpha=0.9, label='ligand')
    ax.scatter(*gt, c='#174ea6', s=160, marker='*', label='GT COM')
    ax.scatter(*pcom, c='#80868b', s=80, marker='x', label='pocket COM')
    ax.scatter(*craw, c='#f9ab00', s=100, marker='o', label='vote mean-shift')
    ax.scatter(*csel, c='#e37400', s=160, marker='D', label='selected site (+cavity)')
    ax.scatter(*cbest, c='#d93025', s=120, marker='^', label=f'best peak k={best_k}')
    for k, pk in enumerate(peaks):
        if k == best_k:
            continue
        ax.scatter(*pk, c='#f28b82', s=60, marker='^', alpha=0.7)
    # cavity normal arrow
    arrow_len = 4.0
    ax.quiver(pc_np[0], pc_np[1], pc_np[2],
              n_np[0] * arrow_len, n_np[1] * arrow_len, n_np[2] * arrow_len,
              color='#34a853', linewidth=2, arrow_length_ratio=0.2, label='n_cav')

    ax.set_title(f'{args.split}[{args.idx}] site | err(sel)={err_c0:.2f}Å  err(best)={err_best:.2f}Å')
    ax.legend(loc='upper left', fontsize=8)
    # equal aspect
    all_pts = np.concatenate([P[::step], L, gt[None], csel[None]], axis=0)
    c = all_pts.mean(0)
    r = np.abs(all_pts - c).max() * 1.05
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    png_path = os.path.join(out_dir, f'site_{args.split}{args.idx}.png')
    fig.tight_layout()
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    print(f'Saved {png_path}')

    # multi-view
    fig2, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    views = [(0, 1, 'xy'), (0, 2, 'xz'), (1, 2, 'yz')]
    for ax2, (i, j, name) in zip(axes, views):
        ax2.scatter(P[::step, i], P[::step, j], c='#bdc1c6', s=3, alpha=0.4)
        ax2.scatter(L[:, i], L[:, j], c='#1a73e8', s=18, alpha=0.85, label='ligand')
        ax2.scatter(gt[i], gt[j], c='#174ea6', s=120, marker='*', label='GT COM')
        ax2.scatter(csel[i], csel[j], c='#e37400', s=100, marker='D', label='selected')
        ax2.scatter(cbest[i], cbest[j], c='#d93025', s=80, marker='^', label='best peak')
        ax2.set_aspect('equal', adjustable='datalim')
        ax2.set_title(name)
        ax2.legend(fontsize=7, loc='best')
    fig2.suptitle(f'{args.split}[{args.idx}]  {lfn or ""}')
    png2 = os.path.join(out_dir, f'site_{args.split}{args.idx}_orth.png')
    fig2.tight_layout()
    fig2.savefig(png2, dpi=160)
    plt.close(fig2)
    print(f'Saved {png2}')

    pdb_path = os.path.join(out_dir, f'site_{args.split}{args.idx}_markers.pdb')
    _write_markers_pdb(
        pdb_path,
        P, L,
        [
            (gt, 'GT', 'Au'),
            (pcom, 'PCM', 'Al'),
            (craw, 'RAW', 'S'),
            (csel, 'SEL', 'Fe'),
            (cbest, 'BST', 'Cu'),
        ] + [(peaks[k], f'P{k}', 'Zn') for k in range(len(peaks))],
    )
    print(f'Saved {pdb_path}')
    print(f'All outputs in: {out_dir}')


if __name__ == '__main__':
    main()
