#!/usr/bin/env python3
"""
预处理：CrossDocked pocket10 PDB → ED2Mol Fcalc + Pocket2ED → 配体电子密度 npz。

网格格式与 ESP 相同（origin/spacing/grid），采样时用 utils.ed_occupancy.EDGridCache 加载。

需要 CCTBX（iotbx）和 Pocket2ED 权重。推荐环境：
  conda create -n ed2mol-prep -c conda-forge python=3.10 cctbx-base rdkit numpy scipy pandas pytorch -y

示例：
  # test split（采样 0–99 用这个）
  python scripts/preprocess_pocket_ed.py \\
    --data_root /home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0_pocket10_bond \\
    --from_index --split /home/gouyuxin/DMDiff/data/crossdocked/crossdocked_pocket10_pose_split_bond.pt \\
    --split_parts test \\
    --out_dir /home/gouyuxin/DMDiff/data/crossdocked/ed_grids_pocket10 \\
    --pocket2ed /home/gouyuxin/ED2Mol/weights/Pocket2ED.pt

  # 单个口袋
  python scripts/preprocess_pocket_ed.py \\
    --pocket_pdb /path/to/xxx_pocket10.pdb \\
    --out_dir /home/gouyuxin/DMDiff/data/crossdocked/ed_grids_pocket10
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import label as nd_label
from tqdm.auto import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.esp_complementarity import ESPGrid, pocket_key_from_filename

ED2MOL_ROOT_DEFAULT = '/home/gouyuxin/ED2Mol'
GRID_SIZE = 12.0
SPACING = 0.5
N_GRID = int(GRID_SIZE * 2 / SPACING)  # 48


def _ensure_ed2mol(ed2mol_root: str):
    root = os.path.abspath(ed2mol_root)
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def voxel_centers(centroid: np.ndarray) -> np.ndarray:
    """与 ED2Mol Voxelize 一致：meshgrid xy + 半格偏移。返回 (48^3, 3)。"""
    xv = np.arange(0, GRID_SIZE * 2, SPACING)
    yv = np.arange(0, GRID_SIZE * 2, SPACING)
    zv = np.arange(0, GRID_SIZE * 2, SPACING)
    grid_x, grid_y, grid_z = np.meshgrid(xv, yv, zv)
    grid_x = grid_x + centroid[0] - GRID_SIZE
    grid_y = grid_y + centroid[1] - GRID_SIZE
    grid_z = grid_z + centroid[2] - GRID_SIZE
    points = np.stack([grid_x.reshape(-1), grid_y.reshape(-1), grid_z.reshape(-1)], axis=1)
    return points + SPACING / 2.0


def yxz_to_xyz(vol: np.ndarray) -> np.ndarray:
    """ED2Mol reshape(48,48,48) 的轴是 (y, x, z)；转成 ESP 插值用的 (x, y, z)。"""
    return np.transpose(vol, (1, 0, 2))


def segment_keep_largest(vol: np.ndarray) -> np.ndarray:
    labeled, nfeat = nd_label(vol > 0)
    if nfeat <= 0:
        return vol
    sizes = [(int((labeled == i).sum()), i) for i in range(1, nfeat + 1)]
    _, keep = max(sizes)
    out = np.zeros_like(vol)
    out[labeled == keep] = vol[labeled == keep]
    return out


def load_pocket2ed(weight_path: str, device: torch.device):
    from models.ED_Generator import ED_generator
    model = ED_generator().to(device)
    state = torch.load(weight_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def predict_ligand_ed(poc_ed_flat: np.ndarray, model, device: torch.device) -> np.ndarray:
    """
    poc_ed_flat: (48^3,) 或 (48^3, 1)，ED2Mol flatten 顺序。
    返回 yxz 布局的 (48,48,48) 配体密度（已阈值、口袋掩膜、最大连通域）。
    """
    poc = np.asarray(poc_ed_flat, dtype=np.float32).reshape(-1)
    poc_t = torch.tensor(poc, device=device).reshape(1, 1, N_GRID, N_GRID, N_GRID)
    with torch.no_grad():
        lig = model.forward(poc_t.float())[2].detach()
    lig = lig.reshape(N_GRID, N_GRID, N_GRID)
    lig[lig < 0.1] = 0
    poc_vol = poc_t.reshape(N_GRID, N_GRID, N_GRID)
    pocket_free = torch.where(poc_vol > 0, torch.zeros_like(lig), torch.ones_like(lig))
    lig = lig * pocket_free
    lig_np = lig.cpu().numpy()
    return segment_keep_largest(lig_np)


def process_one(pocket_pdb: str, out_path: Path, model, device, tmp_parent: str) -> dict:
    from utils.EDExtract import FcalcPdb

    coords = []
    with open(pocket_pdb) as f:
        for line in f:
            if line.startswith(('ATOM', 'HETATM')):
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not coords:
        raise ValueError(f'无原子: {pocket_pdb}')
    coords = np.asarray(coords, dtype=np.float32)
    center = coords.mean(axis=0)

    tmp = tempfile.mkdtemp(prefix='ed_fcalc_', dir=tmp_parent)
    try:
        voxpoints, poc_ed = FcalcPdb(
            pocket_pdb, float(center[0]), float(center[1]), float(center[2]), tmp)
        lig_yxz = predict_ligand_ed(poc_ed, model, device)
        grid_xyz = yxz_to_xyz(lig_yxz)
        origin = (center - GRID_SIZE + SPACING / 2.0).astype(np.float32)
        spacing = np.array([SPACING, SPACING, SPACING], dtype=np.float32)
        x = coords - center
        cov = (x.T @ x) / max(len(coords), 1)
        _, evecs = np.linalg.eigh(cov)
        normal = evecs[:, 0].astype(np.float32)
        normal = normal / (np.linalg.norm(normal) + 1e-8)
        ed = ESPGrid(
            origin=origin, spacing=spacing, grid=grid_xyz.astype(np.float32),
            center=center.astype(np.float32), normal=normal,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ed.save_npz(str(out_path))
        return {
            'pocket_pdb': pocket_pdb,
            'out': str(out_path),
            'grid_shape': list(grid_xyz.shape),
            'rho_max': float(grid_xyz.max()),
            'rho_mean': float(grid_xyz.mean()),
            'n_pos': int((grid_xyz > 0).sum()),
            'center': center.tolist(),
            'n_vox': int(len(voxpoints)),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _load_split_indices(split_path: str, parts: str) -> set:
    split = torch.load(split_path, map_location='cpu')
    keep = set()
    for name in parts.split(','):
        name = name.strip()
        if name and name in split:
            keep.update(int(i) for i in split[name])
    return keep


def collect_pocket_jobs(args) -> list:
    jobs = []
    if args.pocket_pdb:
        pdb = os.path.abspath(args.pocket_pdb)
        rel = os.path.relpath(pdb, args.data_root) if args.data_root and pdb.startswith(
            os.path.abspath(args.data_root)) else os.path.basename(pdb)
        jobs.append((rel, pdb))

    if args.pocket_list:
        root = args.data_root or ''
        with open(args.pocket_list) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if os.path.isabs(line):
                    abs_pdb = line
                    rel = os.path.relpath(line, root) if root and line.startswith(root) else os.path.basename(line)
                else:
                    if not root:
                        raise ValueError('--pocket_list 相对路径需要 --data_root')
                    abs_pdb = os.path.join(root, line)
                    rel = line
                if abs_pdb.endswith('.sdf'):
                    cand = abs_pdb.replace('.sdf', '_pocket10.pdb')
                    if os.path.isfile(cand):
                        abs_pdb = cand
                        rel = rel.replace('.sdf', '_pocket10.pdb')
                jobs.append((rel, abs_pdb))

    if args.data_root and args.from_index:
        root = args.data_root.rstrip('/')
        index_path = os.path.join(root, 'index.pkl')
        with open(index_path, 'rb') as f:
            index = pickle.load(f)
        keep_idx = None
        if args.split:
            keep_idx = _load_split_indices(args.split, args.split_parts)
            print(f'使用 split={args.split} parts={args.split_parts} -> {len(keep_idx)} pairs')
        for i, (pocket_fn, ligand_fn, *_) in enumerate(index):
            if keep_idx is not None and i not in keep_idx:
                continue
            if pocket_fn is None:
                continue
            jobs.append((pocket_fn, os.path.join(root, pocket_fn)))

    seen = set()
    uniq = []
    for rel, abs_pdb in jobs:
        if abs_pdb in seen:
            continue
        seen.add(abs_pdb)
        uniq.append((rel, abs_pdb))
    return uniq


def main():
    parser = argparse.ArgumentParser(description='预处理口袋配体电子密度网格（Pocket2ED）')
    parser.add_argument('--pocket_pdb', type=str, default=None)
    parser.add_argument('--pocket_list', type=str, default=None)
    parser.add_argument('--data_root', type=str, default=None)
    parser.add_argument('--from_index', action='store_true')
    parser.add_argument('--split', type=str, default=None)
    parser.add_argument('--split_parts', type=str, default='test')
    parser.add_argument(
        '--out_dir', type=str,
        default='/home/gouyuxin/DMDiff/data/crossdocked/ed_grids_pocket10',
    )
    parser.add_argument(
        '--ed2mol_root', type=str, default=ED2MOL_ROOT_DEFAULT,
        help='ED2Mol 代码根目录（Fcalc / ED_generator）',
    )
    parser.add_argument(
        '--pocket2ed', type=str, default=None,
        help='Pocket2ED.pt；默认 <ed2mol_root>/weights/Pocket2ED.pt',
    )
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--skip_existing', action='store_true', default=True)
    parser.add_argument('--no_skip_existing', action='store_false', dest='skip_existing')
    args = parser.parse_args()

    if not args.pocket_pdb and not args.pocket_list and not (args.data_root and args.from_index):
        parser.error('请指定 --pocket_pdb / --pocket_list / (--data_root --from_index) 之一')

    ed2mol_root = _ensure_ed2mol(args.ed2mol_root)
    try:
        import iotbx.pdb  # noqa: F401
    except ImportError:
        raise SystemExit(
            '当前 Python 没有 CCTBX (iotbx)。请用带 cctbx-base 的环境跑本脚本，例如：\n'
            '  conda create -n ed2mol-prep -c conda-forge python=3.10 '
            'cctbx-base rdkit numpy scipy pandas pytorch -y\n'
            '  conda activate ed2mol-prep\n'
            f'  python {os.path.abspath(__file__)} ...'
        )

    weight = args.pocket2ed or os.path.join(ed2mol_root, 'weights', 'Pocket2ED.pt')
    if not os.path.isfile(weight):
        raise SystemExit(
            f'找不到 Pocket2ED 权重: {weight}\n'
            '下载：wget -O /tmp/weights.zip '
            'https://github.com/pineappleK/ED2Mol/releases/download/v1.1/weights.zip\n'
            f'unzip -d {ed2mol_root} /tmp/weights.zip'
        )

    jobs = collect_pocket_jobs(args)
    if args.limit is not None:
        jobs = jobs[: args.limit]
    print(f'待处理口袋数: {len(jobs)} -> {args.out_dir}')
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        device = torch.device('cpu')
        print('[warn] CUDA 不可用，Pocket2ED 用 CPU')
    model = load_pocket2ed(weight, device)
    print(f'Pocket2ED loaded: {weight} device={device}')

    tmp_parent = os.path.join(args.out_dir, '_tmp_fcalc')
    os.makedirs(tmp_parent, exist_ok=True)

    ok, fail, skip = 0, 0, 0
    fail_list = []
    pbar = tqdm(jobs, desc='Pocket2ED')
    for rel, abs_pdb in pbar:
        out_path = Path(args.out_dir) / (pocket_key_from_filename(rel) + '.npz')
        if not os.path.isfile(abs_pdb):
            fail += 1
            fail_list.append((rel, 'missing pdb'))
            continue
        if args.skip_existing and out_path.exists():
            skip += 1
            pbar.set_postfix(ok=ok, skip=skip, fail=fail)
            continue
        try:
            meta = process_one(abs_pdb, out_path, model, device, tmp_parent)
            ok += 1
            if ok <= 3:
                print(f'[ok] {rel} n_pos={meta["n_pos"]} rho_max={meta["rho_max"]:.3f}')
        except Exception as e:
            fail += 1
            fail_list.append((rel, str(e)[:300]))
        pbar.set_postfix(ok=ok, skip=skip, fail=fail)

    shutil.rmtree(tmp_parent, ignore_errors=True)
    print(f'Done. ok={ok} skip={skip} fail={fail}')
    if fail_list:
        log = Path(args.out_dir) / 'preprocess_failures.txt'
        with open(log, 'w') as f:
            for rel, msg in fail_list:
                f.write(f'{rel}\t{msg}\n')
        print(f'失败列表: {log}')


if __name__ == '__main__':
    main()
