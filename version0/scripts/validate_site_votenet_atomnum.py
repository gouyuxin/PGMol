#!/usr/bin/env python
"""
验证 SiteVoteNetESPAtomNum：位点 RMSE + 原子数 MAE，并可选导出预测。

用法：
  python scripts/validate_site_votenet_atomnum.py \
    --config configs/training_site_votenet_atomnum.yml \
    --ckpt logs_paflow/.../checkpoints/best.pt
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose
from tqdm.auto import tqdm

import utils.misc as misc
import utils.transforms as trans
from datasets import get_dataset
from datasets.pl_data import FOLLOW_BATCH
from models.common import add_batch_global_protein_residue_id
from models.site_votenet_esp_atomnum import SiteVoteNetESPAtomNum


def _batch_protein_filenames(batch):
    fn = getattr(batch, 'protein_filename', None)
    if fn is None:
        return None
    if isinstance(fn, (list, tuple)):
        return [x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in fn]
    if isinstance(fn, (bytes, bytearray)):
        return [fn.decode()]
    if isinstance(fn, str):
        return [fn] * int(batch.num_graphs)
    try:
        return list(fn)
    except Exception:
        return None


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str,
                        default='./configs/training_site_votenet_atomnum.yml')
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'test'])
    parser.add_argument('--atom_num_std', type=float, default=0.0)
    parser.add_argument('--out_csv', type=str, default=None)
    args = parser.parse_args()

    config = misc.load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(config.data.transform.ligand_atom_mode)
    transform = Compose([
        protein_featurizer,
        ligand_featurizer,
        trans.FeaturizeLigandBond(),
        trans.NormalizeVina(config.data.name),
    ])

    esp_cache = None
    esp_dir = getattr(config.data, 'esp_dir', None)
    if esp_dir and os.path.isdir(esp_dir):
        from utils.esp_complementarity import ESPGridCache
        esp_cache = ESPGridCache(esp_dir)

    _, subsets = get_dataset(config=config.data, transform=transform)
    dataset = subsets[args.split]
    loader = DataLoader(
        dataset, batch_size=int(config.train.batch_size), shuffle=False,
        follow_batch=FOLLOW_BATCH,
        exclude_keys=['ligand_nbh_list', 'volume', 'area'],
    )

    model = SiteVoteNetESPAtomNum(
        config, protein_atom_feature_dim=protein_featurizer.feature_dim,
    ).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    if any(k.startswith('module.') for k in state):
        state = {k.replace('module.', '', 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()

    site_errs, atom_errs, rows = [], [], []
    for batch in tqdm(loader, desc='validate'):
        batch = batch.to(device)
        add_batch_global_protein_residue_id(batch)
        centers, scores, atom_nums = model.predict_sites_and_atom_num(
            protein_v=batch.protein_atom_feature.float(),
            protein_pos=batch.protein_pos,
            batch_protein=batch.protein_element_batch,
            protein_residue_id_global=getattr(batch, 'protein_residue_id_global', None),
            protein_atom_name=getattr(batch, 'protein_atom_name', None),
            protein_filenames=_batch_protein_filenames(batch),
            esp_cache=esp_cache,
            mode='single',
            atom_num_std=args.atom_num_std,
            round_atom_num=True,
        )
        G = batch.num_graphs
        gt_center = model.gt_site_center(
            batch.ligand_pos, batch.ligand_element_batch,
            batch.protein_pos, batch.protein_element_batch,
            protein_filenames=_batch_protein_filenames(batch),
            esp_cache=esp_cache, num_graphs=G,
        )
        gt_atom = model.ligand_atom_num_gt(batch.ligand_element_batch, G)
        pred_c = centers[:, 0]
        err = (pred_c - gt_center).pow(2).sum(dim=-1).sqrt()
        atom_err = (atom_nums.float() - gt_atom).abs()
        site_errs.append(err.cpu())
        atom_errs.append(atom_err.cpu())

        fns = _batch_protein_filenames(batch) or [f'g{i}' for i in range(G)]
        for i in range(G):
            rows.append({
                'protein': fns[i] if i < len(fns) else f'g{i}',
                'site_rmse': float(err[i]),
                'pred_atom_num': int(atom_nums[i]),
                'gt_atom_num': int(gt_atom[i]),
                'atom_abs_err': float(atom_err[i]),
                'score': float(scores[i, 0]),
            })

    site_errs = torch.cat(site_errs)
    atom_errs = torch.cat(atom_errs)
    print(f'N={len(site_errs)}')
    print(f'site_rmse: mean={site_errs.mean():.3f} Å  median={site_errs.median():.3f} Å')
    print(f'atom_mae : mean={atom_errs.mean():.2f}    median={atom_errs.median():.2f}')
    print(f'atom_acc±1: {(atom_errs <= 1).float().mean()*100:.1f}%')
    print(f'atom_acc±3: {(atom_errs <= 3).float().mean()*100:.1f}%')
    print(f'atom_acc±5: {(atom_errs <= 5).float().mean()*100:.1f}%')

    if args.out_csv:
        import csv
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)) or '.', exist_ok=True)
        with open(args.out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f'Wrote {args.out_csv}')


if __name__ == '__main__':
    main()
