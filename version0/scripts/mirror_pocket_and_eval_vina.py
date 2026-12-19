"""
将已生成分子按口袋平面做镜像，再跑 Vina score_only / minimize / dock，并与参考 vina pkl 对比。

镜像几何（与 models/pocket_side.py 一致）：
  c = protein_pos 均值
  n̂ = 口袋点云 PCA 最小方差轴
  x' = x - 2 ((x - c) · n̂) n̂

示例：
  python scripts/mirror_pocket_and_eval_vina.py \\
    --sample_path results/bond_4_20_61_87400_new \\
    --protein_root /home/gouyuxin/DMDiff/data/test_set \\
    --ref_vina results/bond_4_20_61_87400_new/vina61.pkl \\
    --out_dir results/bond_4_20_61_87400_new_mirror
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import shutil
import sys
from glob import glob

import numpy as np
import torch
from rdkit import Chem
from tqdm.auto import tqdm

# 保证 pdb2pqr30 / vina 依赖在 PATH 中（与 paflow env 一致）
_PAFLOW_BIN = '/home/gouyuxin/anaconda3/envs/paflow/bin'
if os.path.isdir(_PAFLOW_BIN) and _PAFLOW_BIN not in os.environ.get('PATH', ''):
    os.environ['PATH'] = _PAFLOW_BIN + os.pathsep + os.environ.get('PATH', '')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.pocket_side import compute_pocket_centers_and_normals
from utils import misc
from utils.evaluation.docking_vina import VinaDockingTask


def _mol_pos(mol):
    conf = mol.GetConformer()
    return np.asarray(conf.GetPositions(), dtype=np.float64)


def _set_mol_pos(mol, pos):
    mol = Chem.Mol(mol)
    conf = mol.GetConformer()
    for i, xyz in enumerate(pos):
        conf.SetAtomPosition(i, xyz.tolist())
    return mol


def mirror_coords_plane(pos, center, normal):
    """x' = x - 2 ((x-c)·n̂) n̂"""
    pos = np.asarray(pos, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64).reshape(1, 3)
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    n = n / (np.linalg.norm(n) + 1e-8)
    s = ((pos - c) * n.reshape(1, 3)).sum(axis=-1, keepdims=True)
    return pos - 2.0 * s * n.reshape(1, 3)


def pocket_center_and_normal(protein_pos, protein_atom_name=None):
    pos = protein_pos if torch.is_tensor(protein_pos) else torch.as_tensor(protein_pos)
    pos = pos.float()
    batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)
    c, n_hat = compute_pocket_centers_and_normals(
        pos, batch, protein_atom_name=protein_atom_name, axis_mode='pca')
    return c[0].detach().cpu().numpy(), n_hat[0].detach().cpu().numpy()


def mirror_mol(mol, center, normal):
    pos = _mol_pos(mol)
    pos_m = mirror_coords_plane(pos, center, normal)
    return _set_mol_pos(mol, pos_m), pos, pos_m


def _aff(vina_dict, key):
    try:
        return float(vina_dict[key][0]['affinity'])
    except Exception:
        return None


def run_vina_full(mol, ligand_filename, protein_root, exhaustiveness=16, do_dock=True):
    task = VinaDockingTask.from_generated_mol(
        mol, ligand_filename, protein_root=protein_root)
    score_only = task.run(mode='score_only', exhaustiveness=exhaustiveness)
    minimize = task.run(mode='minimize', exhaustiveness=exhaustiveness)
    out = {'score_only': score_only, 'minimize': minimize}
    if do_dock:
        out['dock'] = task.run(mode='dock', exhaustiveness=exhaustiveness)
    return out


def process_one_result(
    result_path, out_dir, protein_root, exhaustiveness, logger,
    skip_vina=False, do_dock=True,
):
    r = torch.load(result_path, map_location='cpu')
    data = r['data']
    pdb_idx = int(os.path.basename(result_path)[:-3].split('_')[-1])

    protein_atom_name = getattr(data, 'protein_atom_name', None)
    center, normal = pocket_center_and_normal(data.protein_pos, protein_atom_name)
    logger.info(
        f'PDB {pdb_idx}: pocket_center={center.tolist()}, '
        f'normal={normal.tolist()}'
    )

    gen_mols = r.get('gen_mols') or r.get('mols') or []
    mirrored_mols = []
    mirrored_valid = []  # only non-None, in order
    pred_pos_list = r.get('pred_ligand_pos', None)

    sdf_dir = os.path.join(out_dir, f'sdf_{pdb_idx}')
    os.makedirs(sdf_dir, exist_ok=True)

    for i, mol in enumerate(gen_mols):
        if mol is None:
            mirrored_mols.append(None)
            continue
        mol_m, pos0, pos1 = mirror_mol(mol, center, normal)
        smiles = Chem.MolToSmiles(mol_m)
        mol_m.SetProp('_Name', f'mirror_{i:03d}')
        mol_m.SetProp('SMILES', smiles)
        mol_m.SetProp('sample_idx', str(i))
        mol_m.SetProp('mirrored', 'pca_plane')
        w = Chem.SDWriter(os.path.join(sdf_dir, f'{i:03d}.sdf'))
        w.write(mol_m)
        w.close()
        mirrored_mols.append(mol_m)
        mirrored_valid.append({
            'idx': i,
            'mol': mol_m,
            'smiles': smiles,
            'pos_orig': pos0,
            'pos_mirror': pos1,
            'pred_pos': None if pred_pos_list is None else pred_pos_list[i],
        })

    # update positions in mirrored result for bookkeeping
    mirrored_pred_pos = []
    for i, mol in enumerate(mirrored_mols):
        if mol is None:
            mirrored_pred_pos.append(None)
        else:
            mirrored_pred_pos.append(_mol_pos(mol))

    mirrored_result = dict(r)
    mirrored_result['gen_mols'] = mirrored_mols
    mirrored_result['mols'] = mirrored_mols
    mirrored_result['pred_ligand_pos'] = mirrored_pred_pos
    mirrored_result['mirror_info'] = {
        'mode': 'pca_plane',
        'pocket_center': center,
        'pocket_normal': normal,
        'source_result': os.path.abspath(result_path),
    }
    out_pt = os.path.join(out_dir, f'mirrored_result_{pdb_idx}.pt')
    torch.save(mirrored_result, out_pt)
    logger.info(
        f'PDB {pdb_idx}: mirrored {len(mirrored_valid)} mols → {sdf_dir}, {out_pt}'
    )

    vina_rows = []
    if not skip_vina:
        ligand_filename = data.ligand_filename
        for item in tqdm(mirrored_valid, desc=f'vina PDB{pdb_idx}'):
            try:
                vina_res = run_vina_full(
                    item['mol'], ligand_filename, protein_root, exhaustiveness,
                    do_dock=do_dock)
                vina_rows.append({
                    'idx': item['idx'],
                    'mol': item['mol'],
                    'smiles': item['smiles'],
                    'ligand_filename': ligand_filename,
                    'pred_pos': item['pos_mirror'],
                    'vina': vina_res,
                })
            except Exception as e:
                logger.warning(
                    f'PDB {pdb_idx} sample {item["idx"]}: vina failed: {e}')
                vina_rows.append({
                    'idx': item['idx'],
                    'mol': item['mol'],
                    'smiles': item['smiles'],
                    'ligand_filename': ligand_filename,
                    'pred_pos': item['pos_mirror'],
                    'vina': None,
                    'error': str(e),
                })
    return {
        'pdb_idx': pdb_idx,
        'center': center,
        'normal': normal,
        'mirrored_valid': mirrored_valid,
        'vina_rows': vina_rows,
        'ligand_filename': data.ligand_filename,
    }


def load_ref_vina(ref_vina_path):
    with open(ref_vina_path, 'rb') as f:
        ref = pickle.load(f)
    # support list-of-dict (vina61.pkl) or nested evaluate results
    if isinstance(ref, list) and ref and isinstance(ref[0], list):
        # flatten first example only if 2D
        flat = []
        for ex in ref:
            flat.extend(ex)
        return flat
    return list(ref)


def compare_and_write(ref_vina, mirror_vina_rows, out_dir, logger):
    # align by order of successful entries (same as vina61.pkl vs non-None gen_mols)
    n = min(len(ref_vina), len(mirror_vina_rows))
    rows = []
    deltas_score, deltas_min, deltas_dock = [], [], []

    for i in range(n):
        ref = ref_vina[i]
        mir = mirror_vina_rows[i]
        ref_vina_d = ref.get('vina') if isinstance(ref, dict) else None
        mir_vina_d = mir.get('vina')

        ref_s = _aff(ref_vina_d, 'score_only') if ref_vina_d else None
        ref_m = _aff(ref_vina_d, 'minimize') if ref_vina_d else None
        ref_d = _aff(ref_vina_d, 'dock') if ref_vina_d else None
        mir_s = _aff(mir_vina_d, 'score_only') if mir_vina_d else None
        mir_m = _aff(mir_vina_d, 'minimize') if mir_vina_d else None
        mir_d = _aff(mir_vina_d, 'dock') if mir_vina_d else None

        d_s = (mir_s - ref_s) if (mir_s is not None and ref_s is not None) else None
        d_m = (mir_m - ref_m) if (mir_m is not None and ref_m is not None) else None
        d_d = (mir_d - ref_d) if (mir_d is not None and ref_d is not None) else None
        if d_s is not None:
            deltas_score.append(d_s)
        if d_m is not None:
            deltas_min.append(d_m)
        if d_d is not None:
            deltas_dock.append(d_d)

        rows.append({
            'pair_i': i,
            'sample_idx': mir.get('idx', i),
            'smiles_ref': ref.get('smiles', ''),
            'smiles_mirror': mir.get('smiles', ''),
            'score_only_ref': ref_s,
            'score_only_mirror': mir_s,
            'score_only_delta': d_s,
            'minimize_ref': ref_m,
            'minimize_mirror': mir_m,
            'minimize_delta': d_m,
            'dock_ref': ref_d,
            'dock_mirror': mir_d,
            'dock_delta': d_d,
        })

    csv_path = os.path.join(out_dir, 'compare_summary.csv')
    fieldnames = list(rows[0].keys()) if rows else [
        'pair_i', 'sample_idx', 'smiles_ref', 'smiles_mirror',
        'score_only_ref', 'score_only_mirror', 'score_only_delta',
        'minimize_ref', 'minimize_mirror', 'minimize_delta',
        'dock_ref', 'dock_mirror', 'dock_delta',
    ]
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    def _stats(xs, name):
        if not xs:
            logger.info(f'{name}: n=0')
            return
        arr = np.asarray(xs, dtype=np.float64)
        logger.info(
            f'{name}: n={len(arr)} mean={arr.mean():.3f} median={np.median(arr):.3f} '
            f'min={arr.min():.3f} max={arr.max():.3f}'
        )

    logger.info(f'Compared {n} pairs (ref={len(ref_vina)}, mirror={len(mirror_vina_rows)})')
    _stats(deltas_score, 'Δ score_only (mirror - ref; >0 means worse affinity)')
    _stats(deltas_min, 'Δ minimize (mirror - ref; >0 means worse affinity)')
    _stats(deltas_dock, 'Δ dock (mirror - ref; >0 means worse affinity)')
    logger.info(f'Wrote {csv_path}')

    for row in rows:
        logger.info(
            f"  [{row['pair_i']}] idx={row['sample_idx']} "
            f"score {row['score_only_ref']} → {row['score_only_mirror']} "
            f"(Δ={row['score_only_delta']}); "
            f"min {row['minimize_ref']} → {row['minimize_mirror']} "
            f"(Δ={row['minimize_delta']}); "
            f"dock {row['dock_ref']} → {row['dock_mirror']} "
            f"(Δ={row['dock_delta']})"
        )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description='Pocket-plane mirror generated mols and compare Vina affinities')
    parser.add_argument('--sample_path', type=str, required=True,
                        help='目录，含 result_*.pt')
    parser.add_argument(
        '--protein_root', type=str,
        default='/home/gouyuxin/DMDiff/data/test_set',
        help='含 {dir}/{PDBId_Chain_rec}.pdb 的目录（与 evaluate_* 默认一致）',
    )
    parser.add_argument('--ref_vina', type=str, default=None,
                        help='参考 vina pkl（如 vina61.pkl）；默认 sample_path/vina*.pkl')
    parser.add_argument('--out_dir', type=str, default=None)
    parser.add_argument('--exhaustiveness', type=int, default=16)
    parser.add_argument('--skip_vina', action='store_true',
                        help='只做镜像写出，不跑 Vina')
    parser.add_argument('--no_dock', action='store_true',
                        help='只跑 score_only+minimize，跳过 dock')
    args = parser.parse_args()

    sample_path = os.path.abspath(args.sample_path)
    out_dir = args.out_dir or (sample_path.rstrip('/') + '_mirror')
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    logger = misc.get_logger('mirror_pocket_vina', log_dir=out_dir)
    logger.info(f'sample_path={sample_path}')
    logger.info(f'out_dir={out_dir}')
    logger.info(f'protein_root={args.protein_root}')

    result_fns = sorted(
        glob(os.path.join(sample_path, 'result_*.pt')),
        key=lambda x: int(os.path.basename(x)[:-3].split('_')[-1]),
    )
    if not result_fns:
        raise FileNotFoundError(f'No result_*.pt under {sample_path}')
    logger.info(f'Found {len(result_fns)} result files')

    all_vina_rows = []
    for fn in result_fns:
        info = process_one_result(
            fn, out_dir, args.protein_root, args.exhaustiveness, logger,
            skip_vina=args.skip_vina, do_dock=not args.no_dock,
        )
        all_vina_rows.extend(info['vina_rows'])

    vina_pkl = os.path.join(out_dir, 'vina_mirror.pkl')
    with open(vina_pkl, 'wb') as f:
        pickle.dump(all_vina_rows, f)
    logger.info(f'Wrote {vina_pkl} ({len(all_vina_rows)} entries)')

    if args.skip_vina:
        logger.info('--skip_vina set; skip compare')
        return

    ref_vina_path = args.ref_vina
    if ref_vina_path is None:
        cands = sorted(glob(os.path.join(sample_path, 'vina*.pkl')))
        if not cands:
            logger.warning('No ref vina pkl found; skip compare')
            return
        ref_vina_path = cands[0]
    ref_vina_path = os.path.abspath(ref_vina_path)
    logger.info(f'ref_vina={ref_vina_path}')
    shutil.copyfile(ref_vina_path, os.path.join(out_dir, os.path.basename(ref_vina_path)))

    ref = load_ref_vina(ref_vina_path)
    compare_and_write(ref, all_vina_rows, out_dir, logger)


if __name__ == '__main__':
    main()
