#!/usr/bin/env python
"""
批量可视化测试集位点（默认 0..99）→ results/site_vis/{idx}/

  python scripts/vis_site_votenet_batch.py \\
    --ckpt logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt \\
    --out_root results/site_vis
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.transforms import Compose
from torch_scatter import scatter_mean
from tqdm.auto import tqdm

import utils.misc as misc
import utils.transforms as trans
from datasets import get_dataset
from models.common import add_batch_global_protein_residue_id
from models.site_votenet_esp import SiteVoteNetESP
from utils.esp_complementarity import ESPGridCache, cavity_oriented_plane_from_coords

from scripts.vis_site_votenet_test import _as_filename, _write_markers_pdb


def _prepare_data(data):
    n_prot = data.protein_pos.size(0)
    n_lig = data.ligand_pos.size(0)
    data.protein_element_batch = torch.zeros(n_prot, dtype=torch.long)
    data.ligand_element_batch = torch.zeros(n_lig, dtype=torch.long)
    add_batch_global_protein_residue_id(data)
    if not hasattr(data, 'protein_residue_id_global'):
        if hasattr(data, 'protein_atom_to_residue'):
            data.protein_residue_id_global = data.protein_atom_to_residue.long()
        else:
            raise RuntimeError('missing protein_residue_id_global')
    return data


def _run_one(model, data, device, esp_cache, out_dir, idx, split, ckpt_path, top_k):
    os.makedirs(out_dir, exist_ok=True)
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
        pred = model.forward_votes(
            protein_v, protein_pos, batch_protein, res_id, atom_name,
            protein_filenames=protein_filenames, esp_cache=esp_cache,
        )
        if pred is not None:
            c0 = model.aggregate_site_centers(
                pred['vote_xyz'], pred['vote_conf'], pred['batch_residue'], 1,
                protein_pos=protein_pos, batch_protein=batch_protein,
                protein_filenames=protein_filenames, esp_cache=esp_cache,
            )[0]
            xyz = pred['vote_xyz'].reshape(-1, 3)
            conf = pred['vote_conf'].reshape(-1)
            w = F.softplus(conf / max(model.vote_conf_temperature, 1e-6))
            c_raw = model._soft_meanshift(
                xyz, w, torch.zeros(xyz.size(0), dtype=torch.long, device=device), 1,
                bandwidth=model.site_meanshift_bandwidth,
                n_iters=model.site_meanshift_iters,
            )[0]
        else:
            c_raw = pocket_com
            c0 = pocket_com

        # 显式 multi，便于对比
        centers, scores = model.predict_sites_from_protein(
            protein_v, protein_pos, batch_protein, res_id, atom_name,
            protein_filenames=protein_filenames, esp_cache=esp_cache,
            top_k=top_k, mode='multi',
        )
        centers, scores = centers[0], scores[0]
        best_k = int(scores.argmax().item()) if scores.numel() else 0
        c_best = centers[best_k] if centers.numel() else c0

    pc, n_cav, cav_info = cavity_oriented_plane_from_coords(protein_pos.cpu())
    pc = pc.to(device)
    n_cav = n_cav.to(device)

    def signed(x):
        return float(((x - pc) * n_cav).sum().item())

    crowd_c = cav_info.get('crowding_cavity')
    crowd_o = cav_info.get('crowding_opposite')
    if torch.is_tensor(crowd_c) and torch.is_tensor(crowd_o):
        crowding_gap = float(abs(float(crowd_o) - float(crowd_c)))
    else:
        crowding_gap = float('nan')

    err_c0 = float((c0 - gt_com).norm().item())
    err_best = float((c_best - gt_com).norm().item())
    err_raw = float((c_raw - gt_com).norm().item())
    err_pcom = float((pocket_com - gt_com).norm().item())
    side_ok = (signed(c0) * signed(gt_com)) > 0

    summary = [
        f'ckpt: {ckpt_path}',
        f'split={split} idx={idx}',
        f'protein: {pfn}',
        f'ligand:  {lfn}',
        f'pocket_com → GT COM: {err_pcom:.3f} Å',
        f'mean-shift raw → GT: {err_raw:.3f} Å | signed(n_cav)={signed(c_raw):+.2f}',
        f'aggregate(+cavity)/single → GT: {err_c0:.3f} Å | signed={signed(c0):+.2f} | side_ok={side_ok}',
        f'multi-peak best(k={best_k}) → GT: {err_best:.3f} Å | signed={signed(c_best):+.2f}',
        f'GT COM signed(n_cav)={signed(gt_com):+.2f}',
        f'cavity crowding_gap≈{crowding_gap:.3f}',
    ]
    for k in range(centers.size(0)):
        summary.append(
            f'  peak[{k}] score={float(scores[k]):.4f} '
            f'err={float((centers[k] - gt_com).norm()):.3f} Å '
            f'signed={signed(centers[k]):+.2f}'
        )
    text = '\n'.join(summary)
    with open(os.path.join(out_dir, 'summary.txt'), 'w') as f:
        f.write(text + '\n')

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
    arrow_len = 4.0
    ax.quiver(pc_np[0], pc_np[1], pc_np[2],
              n_np[0] * arrow_len, n_np[1] * arrow_len, n_np[2] * arrow_len,
              color='#34a853', linewidth=2, arrow_length_ratio=0.2, label='n_cav')
    ax.set_title(f'{split}[{idx}] | err(sel)={err_c0:.2f}Å  err(best)={err_best:.2f}Å')
    ax.legend(loc='upper left', fontsize=8)
    all_pts = np.concatenate([P[::step], L, gt[None], csel[None]], axis=0)
    c = all_pts.mean(0)
    r = np.abs(all_pts - c).max() * 1.05
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'site_{split}{idx}.png'), dpi=140)
    plt.close(fig)

    fig2, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax2, (i, j, name) in zip(axes, [(0, 1, 'xy'), (0, 2, 'xz'), (1, 2, 'yz')]):
        ax2.scatter(P[::step, i], P[::step, j], c='#bdc1c6', s=3, alpha=0.4)
        ax2.scatter(L[:, i], L[:, j], c='#1a73e8', s=18, alpha=0.85, label='ligand')
        ax2.scatter(gt[i], gt[j], c='#174ea6', s=120, marker='*', label='GT COM')
        ax2.scatter(csel[i], csel[j], c='#e37400', s=100, marker='D', label='selected')
        ax2.scatter(cbest[i], cbest[j], c='#d93025', s=80, marker='^', label='best peak')
        ax2.set_aspect('equal', adjustable='datalim')
        ax2.set_title(name)
        ax2.legend(fontsize=7, loc='best')
    fig2.suptitle(f'{split}[{idx}]  {lfn or ""}')
    fig2.tight_layout()
    fig2.savefig(os.path.join(out_dir, f'site_{split}{idx}_orth.png'), dpi=140)
    plt.close(fig2)

    _write_markers_pdb(
        os.path.join(out_dir, f'site_{split}{idx}_markers.pdb'),
        P, L,
        [
            (gt, 'GT', 'Au'),
            (pcom, 'PCM', 'Al'),
            (craw, 'RAW', 'S'),
            (csel, 'SEL', 'Fe'),
            (cbest, 'BST', 'Cu'),
        ] + [(peaks[k], f'P{k}', 'Zn') for k in range(len(peaks))],
    )

    return {
        'idx': idx,
        'protein': pfn or '',
        'ligand': lfn or '',
        'err_single': err_c0,
        'err_multi': err_best,
        'err_raw': err_raw,
        'err_pocket_com': err_pcom,
        'signed_sel': signed(c0),
        'signed_gt': signed(gt_com),
        'side_ok': int(side_ok),
        'crowding_gap': crowding_gap,
        'best_k': best_k,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--ckpt', type=str,
        default='logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt',
    )
    parser.add_argument('--config', type=str, default='configs/training_site_votenet.yml')
    parser.add_argument('--esp_dir', type=str, default=None)
    parser.add_argument('--out_root', type=str, default='results/site_vis')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=99, help='inclusive')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--top_k', type=int, default=3)
    args = parser.parse_args()

    ckpt_path = os.path.abspath(args.ckpt)
    out_root = os.path.abspath(args.out_root)
    os.makedirs(out_root, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location='cpu')
    site_cfg = ckpt.get('config') or misc.load_config(args.config)
    data_cfg = site_cfg.data if hasattr(site_cfg, 'data') else misc.load_config(args.config).data
    esp_dir = args.esp_dir or getattr(data_cfg, 'esp_dir', None)

    lig_mode = 'add_aromatic'
    if hasattr(data_cfg, 'transform') and hasattr(data_cfg.transform, 'ligand_atom_mode'):
        lig_mode = data_cfg.transform.ligand_atom_mode
    protein_featurizer = trans.FeaturizeProteinAtom()
    transform = Compose([
        protein_featurizer,
        trans.FeaturizeLigandAtom(lig_mode),
        trans.FeaturizeLigandBond(),
        trans.NormalizeVina(data_cfg.name),
    ])

    print('Loading dataset...')
    _, subsets = get_dataset(config=data_cfg, transform=transform)
    ds = subsets[args.split]
    n = len(ds)
    end = min(args.end, n - 1)
    print(f'{args.split} size={n}, running idx [{args.start}, {end}] → {out_root}')

    device = torch.device(args.device)
    model = SiteVoteNetESP(
        site_cfg, protein_atom_feature_dim=protein_featurizer.feature_dim,
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    esp_cache = ESPGridCache(esp_dir) if esp_dir and os.path.isdir(esp_dir) else None
    if esp_cache:
        print(f'ESP cache: {esp_dir}')

    rows = []
    errors = []
    for idx in tqdm(range(args.start, end + 1), desc='site_vis'):
        sub = os.path.join(out_root, str(idx))
        try:
            data = _prepare_data(ds[idx])
            row = _run_one(
                model, data, device, esp_cache, sub, idx, args.split,
                ckpt_path, args.top_k,
            )
            rows.append(row)
        except Exception as e:
            errors.append((idx, str(e)))
            with open(os.path.join(sub if os.path.isdir(sub) else out_root,
                                   f'error_{idx}.txt'), 'w') as f:
                f.write(traceback.format_exc())
            tqdm.write(f'[FAIL] idx={idx}: {e}')

    csv_path = os.path.join(out_root, 'summary_all.csv')
    if rows:
        keys = list(rows[0].keys())
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        errs = np.array([r['err_single'] for r in rows], dtype=float)
        side = np.array([r['side_ok'] for r in rows], dtype=float)
        report = [
            f'n={len(rows)}  fail={len(errors)}',
            f'single err: mean={errs.mean():.3f} median={np.median(errs):.3f} '
            f'p90={np.percentile(errs, 90):.3f} max={errs.max():.3f}',
            f'side_ok rate: {side.mean() * 100:.1f}%',
            f'csv: {csv_path}',
        ]
        text = '\n'.join(report)
        print(text)
        with open(os.path.join(out_root, 'summary_all.txt'), 'w') as f:
            f.write(text + '\n')
            if errors:
                f.write('\nfailures:\n')
                for i, msg in errors:
                    f.write(f'  {i}: {msg}\n')
    else:
        print('No successful runs.')


if __name__ == '__main__':
    main()
