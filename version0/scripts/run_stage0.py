#!/usr/bin/env python
"""阶段 0：保存完整轨迹，并从中间状态续算。

E0.1 检查坐标、原子类型、键类型、步号和先验类型是否齐全。
E0.2 三臂：轨迹续算并写回历史、成品重新加噪、从噪声完整重采样。
E0.3 窗口取第 10、20、30、40 步。
E0.4 写回历史状态或干净父代坐标。

开发集默认每个口袋 1 个分子、批大小 1。生成器权重不更新。

  python scripts/run_stage0.py --selftest
  python scripts/run_stage0.py \\
    --checkpoint <ckpt> --model_variant guide_bond4 \\
    --pocket_index 0 --num_mols 1 --device cuda:0 \\
    --out results/stage0
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from rdkit import Chem
from torch_geometric.data import Batch
from torch_geometric.transforms import Compose

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from datasets import get_dataset
from datasets.pl_data import FOLLOW_BATCH
from models.common import add_batch_global_protein_residue_id
from scripts.sample_flow_VP_guide_bond_lj_safe import (
    _prepare_batch_ligand,
    build_model_class,
)
from utils.esm_pocket import AttachESMPocket, peek_esm_dim
from utils.stage0_traj import (
    N_DENOISE,
    edit_mask_nearest,
    next_loop_index,
    rmsd,
    trajectory_ok,
)
import utils.reconstruct as reconstruct
import utils.transforms as trans


def _selftest():
    n = 6
    pos = torch.zeros(N_DENOISE, n, 3)
    for k in range(N_DENOISE):
        pos[k, :, 0] = float(k)
    v = torch.arange(n).view(1, n).expand(N_DENOISE, n).clone()
    edge = torch.zeros(N_DENOISE, n * (n - 1), dtype=torch.long)
    loop_i = list(range(N_DENOISE - 1, -1, -1))
    pack = {
        'pos': pos,
        'v': v,
        'edge': edge,
        'loop_i': loop_i,
        'net_t': [i * (1000 // N_DENOISE) for i in loop_i],
        'v_prior': torch.zeros(n, dtype=torch.long),
        'offset': torch.zeros(1, 3),
    }
    ok, reason = trajectory_ok(pack)
    if not ok:
        raise SystemExit('E0.1 selftest failed: ' + reason)
    bad = dict(pack)
    bad['edge'] = None
    ok_bad, _ = trajectory_ok(bad)
    if ok_bad:
        raise SystemExit('E0.1 selftest accepted a pack without edges')

    next_i, row, t = next_loop_index(20)
    if (next_i, row, t) != (29, 19, 580):
        raise SystemExit(f'window index mismatch: {(next_i, row, t)}')

    lig = torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.2, 0.0, 0.0], [8.0, 0.0, 0.0]])
    prot = torch.zeros(1, 3)
    edit = edit_mask_nearest(lig, prot, 0.5)
    if int(edit.sum().item()) != 2 or not bool(edit[0] and edit[2]):
        raise SystemExit(f'nearest mask mismatch: {edit.tolist()}')
    frozen = ~edit
    a = lig.clone()
    b = lig.clone()
    b[0, 0] = 3.0
    if abs(rmsd(a, b, frozen)) > 1e-6:
        raise SystemExit('frozen rmsd should ignore the edited atom')
    print('stage0 selftest ok')


def _load(checkpoint, variant, device):
    ckpt = torch.load(checkpoint, map_location=device)
    data_cfg = ckpt['config'].data
    esm_cache = getattr(data_cfg, 'esm_cache', None) or ''
    esm_dim = peek_esm_dim(esm_cache)
    protein_featurizer = trans.FeaturizeProteinAtom(esm_dim=esm_dim)
    ligand_atom_mode = data_cfg.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform_list = [protein_featurizer, ligand_featurizer, bond_featurizer]
    if esm_dim:
        transform_list.append(AttachESMPocket(esm_cache, pocket_root=data_cfg.path))
    transform = Compose(transform_list)
    _, subsets = get_dataset(config=data_cfg, transform=transform)
    model_cls = build_model_class(variant)
    model = model_cls(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ligand_edge_feature_dim=bond_featurizer.feature_dim,
    ).to(device)
    state = {k.replace('module.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state)
    model.eval()
    model.data_root = data_cfg.path
    return model, subsets['test'], ligand_atom_mode


def _sample_once(model, data, device, ligand_num_atoms, sample_kwargs):
    batch = Batch.from_data_list([data.clone()], follow_batch=FOLLOW_BATCH).to(device)
    add_batch_global_protein_residue_id(batch)
    if ligand_num_atoms is None:
        batch_ligand, ligand_num_atoms = _prepare_batch_ligand(
            'prior', 1, device, data, batch, 0,
        )
    else:
        n = int(ligand_num_atoms)
        batch_ligand = torch.zeros(n, dtype=torch.long, device=device)
        ligand_num_atoms = [n]
    with torch.no_grad():
        out = model.sample_guided_flow_VP(
            protein_pos=batch.protein_pos,
            protein_v=batch.protein_atom_feature.float(),
            batch_protein=batch.protein_element_batch,
            batch_ligand=batch_ligand,
            ligand_num_atoms=ligand_num_atoms,
            num_steps=1000,
            center_pos_mode='protein',
            noise=False,
            pos_grad_w=float(sample_kwargs.get('pos_grad_w', 1.0)),
            v_grad_w=0.0,
            edge_grad_w=0.0,
            clash_grad_w=0.0,
            burial_grad_w=0.0,
            mmff_grad_w=0.0,
            **{k: v for k, v in sample_kwargs.items() if k != 'pos_grad_w'},
        )
    pack = model._stage0_last
    return out, pack, batch


def _connected(pos, v, ligand_atom_mode):
    atomic = trans.get_atomic_number_from_index(v.cpu(), mode=ligand_atom_mode)
    aromatic = trans.is_aromatic_from_index(v.cpu(), mode=ligand_atom_mode)
    try:
        mol = reconstruct.reconstruct_from_generated(
            pos.detach().cpu().numpy(), atomic, aromatic=aromatic, basic_mode=True)
    except Exception:
        return False
    if mol is None:
        return False
    try:
        smiles = Chem.MolToSmiles(mol)
    except Exception:
        return False
    return '.' not in smiles


def _arm_metrics(parent_pos, child_pos, edit_mask, connected):
    frozen = ~edit_mask
    return {
        'frozen_rmsd': rmsd(child_pos, parent_pos, frozen),
        'edit_displacement': rmsd(child_pos, parent_pos, edit_mask),
        'connected': bool(connected),
    }


def run(args):
    model, test_set, ligand_atom_mode = _load(args.checkpoint, args.model_variant, args.device)
    data = test_set[args.pocket_index]
    windows = [int(x) for x in args.windows.split(',') if x.strip()]
    os.makedirs(args.out, exist_ok=True)
    records = []

    for mol_i in range(args.num_mols):
        parent_out, parent_pack, _batch = _sample_once(
            model, data, args.device, None, {'pos_grad_w': args.pos_grad_w})
        ok, reason = trajectory_ok(parent_pack)
        parent_pos = parent_pack['pos'][-1]
        edit_mask = edit_mask_nearest(
            parent_pos, data.protein_pos.cpu(), args.edit_frac)
        record = {
            'mol': mol_i,
            'e01_ok': ok,
            'e01_reason': reason,
            'n_atoms': int(parent_pos.size(0)),
            'n_edit': int(edit_mask.sum().item()),
            'arms': [],
        }
        if not ok:
            records.append(record)
            continue

        n_atoms = int(parent_pos.size(0))
        final_v = parent_pack['v'][-1]
        final_edge = parent_pack['edge'][-1]
        base_hist = {
            'history_pos': parent_pack['pos'],
            'history_v': parent_pack['v'],
            'history_edge': parent_pack['edge'],
            'freeze_atom_mask': ~edit_mask,
        }

        for window in windows:
            _next_i, row, _t = next_loop_index(window)
            common = dict(base_hist)
            specs = [
                ('resume_history', dict(
                    branch_after=window,
                    branch_pos=parent_pack['pos'][row],
                    branch_v=parent_pack['v'][row],
                    branch_edge=parent_pack['edge'][row],
                    branch_v_prior=parent_pack['v_prior'],
                    writeback_mode='history',
                    **common,
                )),
                ('resume_clean', dict(
                    branch_after=window,
                    branch_pos=parent_pack['pos'][row],
                    branch_v=parent_pack['v'][row],
                    branch_edge=parent_pack['edge'][row],
                    branch_v_prior=parent_pack['v_prior'],
                    writeback_mode='clean',
                    **common,
                )),
                ('renoise', dict(
                    branch_after=window,
                    renoise_pos=parent_pos,
                    renoise_v=final_v,
                    renoise_edge=final_edge,
                    writeback_mode='none',
                )),
            ]
            for name, kwargs in specs:
                _out, pack, _b = _sample_once(
                    model, data, args.device, n_atoms,
                    {'pos_grad_w': args.pos_grad_w, **kwargs},
                )
                child_pos = pack['pos'][-1]
                metrics = _arm_metrics(
                    parent_pos, child_pos, edit_mask,
                    _connected(child_pos, pack['v'][-1], ligand_atom_mode),
                )
                drifts = pack.get('freeze_drift') or []
                metrics['mean_prewrite_drift'] = (
                    float(sum(drifts) / len(drifts)) if drifts else 0.0)
                metrics['arm'] = name
                metrics['window'] = window
                record['arms'].append(metrics)

        if args.with_full:
            _out, pack, _b = _sample_once(
                model, data, args.device, n_atoms, {'pos_grad_w': args.pos_grad_w})
            record['arms'].append({
                'arm': 'full_resample',
                'window': None,
                'connected': _connected(pack['pos'][-1], pack['v'][-1], ligand_atom_mode),
            })

        parent_connected = _connected(parent_pos, final_v, ligand_atom_mode)
        record['parent_connected'] = parent_connected
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    out_path = os.path.join(args.out, f'pocket_{args.pocket_index}.json')
    with open(out_path, 'w') as f:
        json.dump({'pockets': records, 'windows': windows}, f, indent=2)
    print(f'saved {out_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='阶段 0 轨迹续算')
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--model_variant', type=str, default='guide_bond4')
    parser.add_argument('--pocket_index', type=int, default=0)
    parser.add_argument('--num_mols', type=int, default=1)
    parser.add_argument('--windows', type=str, default='10,20,30,40')
    parser.add_argument('--edit_frac', type=float, default=0.3)
    parser.add_argument('--pos_grad_w', type=float, default=1.0)
    parser.add_argument('--with_full', action='store_true')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--out', type=str, default='results/stage0')
    args = parser.parse_args()
    if args.selftest:
        _selftest()
        return
    if not args.checkpoint:
        parser.error('--checkpoint is required unless --selftest')
    run(args)


if __name__ == '__main__':
    main()
