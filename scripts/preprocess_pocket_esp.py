#!/usr/bin/env python3
"""
预处理：对 CrossDocked pocket PDB 跑 pdb2pqr + APBS，保存静电势网格 npz（口袋-only，无配体）。

示例：
  # 单个口袋
  python scripts/preprocess_pocket_esp.py \\
    --pocket_pdb /path/to/xxx_pocket10.pdb \\
    --out_dir data/esp_grids

  # 从 index.pkl 批量（可 --limit 试跑）
  python scripts/preprocess_pocket_esp.py \\
    --data_root /home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0_pocket10_bond \\
    --out_dir /home/gouyuxin/DMDiff/data/crossdocked/esp_grids_pocket10 \\
    --limit 10

  # 从 testset 路径列表
  python scripts/preprocess_pocket_esp.py \\
    --pocket_list /home/gouyuxin/PAFlow_bond1/data/testset_100_pocket_paths.txt \\
    --data_root /home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0_pocket10_bond \\
    --out_dir /home/gouyuxin/DMDiff/data/crossdocked/esp_grids_pocket10
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.esp_complementarity import (
    ESPGrid,
    pocket_key_from_filename,
    read_apbs_dx,
)


def find_exe(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise FileNotFoundError(
            f'找不到可执行文件 `{name}`。请先安装：conda install -c conda-forge apbs pdb2pqr'
        )
    return path


def read_pdb_coords(pdb_path: str) -> np.ndarray:
    coords = []
    with open(pdb_path) as f:
        for line in f:
            if line.startswith(('ATOM', 'HETATM')):
                coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not coords:
        raise ValueError(f'无原子: {pdb_path}')
    return np.asarray(coords, dtype=np.float32)


def pocket_plane_np(coords: np.ndarray):
    center = coords.mean(axis=0)
    x = coords - center
    cov = (x.T @ x) / max(len(coords), 1)
    evals, evecs = np.linalg.eigh(cov)
    normal = evecs[:, 0]
    normal = normal / (np.linalg.norm(normal) + 1e-8)
    return center.astype(np.float32), normal.astype(np.float32), evals


def run_apbs_for_pocket(pocket_pdb: str, work_dir: str, ff: str = 'AMBER') -> Path:
    pdb2pqr = find_exe('pdb2pqr')
    apbs = find_exe('apbs')
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    pqr = work / 'pocket.pqr'
    apbs_in = work / 'apbs.in'
    dx = work / 'pocket.pqr.dx'

    cmd = [
        pdb2pqr,
        f'--ff={ff}',
        '--keep-chain',
        '--drop-water',
        f'--apbs-input={apbs_in}',
        pocket_pdb,
        str(pqr),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not pqr.exists():
        raise RuntimeError(f'pdb2pqr 失败:\n{r.stdout}\n{r.stderr}')

    # 确保 write pot 路径正确
    text = apbs_in.read_text()
    if 'write pot dx' not in text:
        raise RuntimeError(f'apbs.in 缺少 write pot: {apbs_in}')

    r2 = subprocess.run([apbs, str(apbs_in)], cwd=str(work), capture_output=True, text=True)
    if r2.returncode != 0 or not dx.exists():
        raise RuntimeError(f'APBS 失败:\n{r2.stdout}\n{r2.stderr}')
    return dx


def process_one(pocket_pdb: str, out_path: Path, ff: str = 'AMBER', keep_temp: bool = False) -> dict:
    coords = read_pdb_coords(pocket_pdb)
    center, normal, evals = pocket_plane_np(coords)

    tmp = tempfile.mkdtemp(prefix='apbs_esp_')
    try:
        dx = run_apbs_for_pocket(pocket_pdb, tmp, ff=ff)
        origin, spacing, grid = read_apbs_dx(str(dx))
        esp = ESPGrid(origin=origin, spacing=spacing, grid=grid, center=center, normal=normal)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        esp.save_npz(str(out_path))
        meta = {
            'pocket_pdb': pocket_pdb,
            'out': str(out_path),
            'grid_shape': list(grid.shape),
            'phi_min': float(grid.min()),
            'phi_max': float(grid.max()),
            'phi_mean': float(grid.mean()),
            'pca_evals': evals.tolist(),
            'center': center.tolist(),
            'normal': normal.tolist(),
        }
        return meta
    finally:
        if not keep_temp:
            shutil.rmtree(tmp, ignore_errors=True)


def _load_split_indices(split_path: str, parts: str) -> set:
    """加载 split 索引；base 环境无 torch 时自动用 paflow 的 python 导出纯 pickle。"""
    parts_key = parts.replace(',', '_').replace(' ', '')
    cache = f'{split_path}.{parts_key}.idx.pkl'
    if os.path.isfile(cache):
        with open(cache, 'rb') as f:
            idx = pickle.load(f)
        return set(int(i) for i in idx)

    def _extract_with_torch():
        import torch
        split = torch.load(split_path, map_location='cpu')
        keep = set()
        for name in parts.split(','):
            name = name.strip()
            if name and name in split:
                keep.update(int(i) for i in split[name])
        return keep

    try:
        keep = _extract_with_torch()
    except ImportError:
        # APBS 常在 base；torch 在 paflow —— 用 paflow python 写缓存
        candidates = [
            os.environ.get('PAFLOW_PYTHON', ''),
            '/home/gouyuxin/anaconda3/envs/paflow/bin/python',
            shutil.which('python'),
        ]
        py = next((c for c in candidates if c and os.path.isfile(c)), None)
        if py is None:
            raise SystemExit(
                '加载 --split 需要 torch，但当前环境没有。\n'
                '可选：\n'
                '  1) 不带 --split 跑（全量 index，更慢）\n'
                '  2) 先用 paflow 导出缓存后再用 base 跑预处理：\n'
                '     /home/gouyuxin/anaconda3/envs/paflow/bin/python -c "...见脚本帮助..."\n'
                '  3) export PAFLOW_PYTHON=/path/to/paflow/bin/python'
            )
        code = (
            'import pickle, torch, sys\n'
            f'split=torch.load({split_path!r}, map_location="cpu")\n'
            f'parts={parts!r}.split(",")\n'
            'keep=set()\n'
            'for name in parts:\n'
            '    name=name.strip()\n'
            '    if name and name in split:\n'
            '        keep.update(int(i) for i in split[name])\n'
            f'pickle.dump(sorted(keep), open({cache!r}, "wb"))\n'
            'print(len(keep))\n'
        )
        print(f'[info] 当前无 torch，调用 {py} 导出 split 索引缓存...')
        r = subprocess.run([py, '-c', code], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f'导出 split 失败:\n{r.stdout}\n{r.stderr}')
        with open(cache, 'rb') as f:
            keep = set(int(i) for i in pickle.load(f))
        print(f'[info] 已写缓存 {cache} ({r.stdout.strip()} indices)')
        return keep

    with open(cache, 'wb') as f:
        pickle.dump(sorted(keep), f)
    return keep


def collect_pocket_jobs(args) -> list:
    jobs = []  # (rel_or_abs_key, abs_pdb_path)
    if args.pocket_pdb:
        pdb = os.path.abspath(args.pocket_pdb)
        key = os.path.basename(pdb)
        jobs.append((key, pdb))

    if args.pocket_list:
        root = args.data_root or ''
        with open(args.pocket_list) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                # 行可能是相对 data_root 的路径，或绝对路径
                if os.path.isabs(line):
                    abs_pdb = line
                    rel = os.path.relpath(line, root) if root and line.startswith(root) else os.path.basename(line)
                else:
                    if not root:
                        raise ValueError('--pocket_list 相对路径需要同时提供 --data_root')
                    abs_pdb = os.path.join(root, line)
                    rel = line
                if abs_pdb.endswith('.sdf'):
                    # 若列表给的是 ligand，尝试替换为 pocket10.pdb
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
        # 可选：只跑 split 中的口袋（train~9万唯一）
        keep_idx = None
        if args.split:
            keep_idx = _load_split_indices(args.split, args.split_parts)
            print(f'使用 split={args.split} parts={args.split_parts} -> {len(keep_idx)} pairs')
        for i, (pocket_fn, ligand_fn, *_) in enumerate(index):
            if keep_idx is not None and i not in keep_idx:
                continue
            if pocket_fn is None:
                continue
            abs_pdb = os.path.join(root, pocket_fn)
            jobs.append((pocket_fn, abs_pdb))

    # 去重（按 abs path）
    seen = set()
    uniq = []
    for rel, abs_pdb in jobs:
        if abs_pdb in seen:
            continue
        seen.add(abs_pdb)
        uniq.append((rel, abs_pdb))
    return uniq


def _worker(payload):
    """多进程 worker：返回 (status, rel, detail)。"""
    rel, abs_pdb, out_str, ff, keep_temp, skip_existing = payload
    out_path = Path(out_str)
    if not os.path.isfile(abs_pdb):
        return ('missing', rel, 'missing')
    if skip_existing and out_path.exists():
        return ('skip', rel, None)
    try:
        meta = process_one(abs_pdb, out_path, ff=ff, keep_temp=keep_temp)
        return ('ok', rel, meta)
    except Exception as e:
        return ('fail', rel, str(e)[:200])


def main():
    parser = argparse.ArgumentParser(description='预处理口袋 APBS 静电势网格')
    parser.add_argument('--pocket_pdb', type=str, default=None, help='单个 pocket PDB')
    parser.add_argument('--pocket_list', type=str, default=None, help='口袋路径列表（每行一个）')
    parser.add_argument('--data_root', type=str, default=None, help='CrossDocked 根目录')
    parser.add_argument('--from_index', action='store_true', help='从 data_root/index.pkl 批量')
    parser.add_argument(
        '--split', type=str, default=None,
        help='pose split .pt；配合 --from_index 只处理指定 split 中的口袋',
    )
    parser.add_argument(
        '--split_parts', type=str, default='train,val,test',
        help='逗号分隔，默认 train,val,test',
    )
    parser.add_argument('--out_dir', type=str, required=True, help='输出 npz 目录')
    parser.add_argument('--ff', type=str, default='AMBER', help='pdb2pqr forcefield')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--num_workers', type=int, default=1,
                        help='并行进程数；机器核多可开 16~32（APBS 吃内存，别开满）')
    parser.add_argument('--skip_existing', action='store_true', default=True)
    parser.add_argument('--no_skip_existing', action='store_false', dest='skip_existing')
    parser.add_argument('--keep_temp', action='store_true')
    args = parser.parse_args()

    if not args.pocket_pdb and not args.pocket_list and not (args.data_root and args.from_index):
        parser.error('请指定 --pocket_pdb / --pocket_list / (--data_root --from_index) 之一')

    find_exe('pdb2pqr')
    find_exe('apbs')

    jobs = collect_pocket_jobs(args)
    if args.limit is not None:
        jobs = jobs[: args.limit]
    print(f'待处理口袋数: {len(jobs)} -> {args.out_dir}  workers={args.num_workers}')

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    payloads = []
    for rel, abs_pdb in jobs:
        out_path = Path(args.out_dir) / (pocket_key_from_filename(rel) + '.npz')
        payloads.append((rel, abs_pdb, str(out_path), args.ff, args.keep_temp, args.skip_existing))

    ok, fail, skip = 0, 0, 0
    fail_list = []
    n_workers = max(1, int(args.num_workers))

    if n_workers == 1:
        iterator = (_worker(p) for p in payloads)
        pbar = tqdm(iterator, total=len(payloads), desc='APBS')
        for status, rel, detail in pbar:
            if status == 'ok':
                ok += 1
                if ok <= 3 and isinstance(detail, dict):
                    print(f'[ok] {rel} shape={detail["grid_shape"]} '
                          f'phi=[{detail["phi_min"]:.2f},{detail["phi_max"]:.2f}]')
            elif status == 'skip':
                skip += 1
            else:
                fail += 1
                fail_list.append((rel, detail if isinstance(detail, str) else status))
            pbar.set_postfix(ok=ok, skip=skip, fail=fail)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_worker, p) for p in payloads]
            pbar = tqdm(as_completed(futs), total=len(futs), desc=f'APBS x{n_workers}')
            for fut in pbar:
                status, rel, detail = fut.result()
                if status == 'ok':
                    ok += 1
                    if ok <= 3 and isinstance(detail, dict):
                        print(f'[ok] {rel} shape={detail["grid_shape"]} '
                              f'phi=[{detail["phi_min"]:.2f},{detail["phi_max"]:.2f}]')
                elif status == 'skip':
                    skip += 1
                else:
                    fail += 1
                    fail_list.append((rel, detail if isinstance(detail, str) else status))
                pbar.set_postfix(ok=ok, skip=skip, fail=fail)

    print(f'Done. ok={ok} skip={skip} fail={fail}')
    if fail_list:
        log = Path(args.out_dir) / 'preprocess_failures.txt'
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, 'w') as f:
            for rel, msg in fail_list:
                f.write(f'{rel}\t{msg}\n')
        print(f'失败列表: {log}')


if __name__ == '__main__':
    main()
