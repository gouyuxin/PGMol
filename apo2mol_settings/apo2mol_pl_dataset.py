"""Apo2Mol → PAFlow 双口袋数据集。

LMDB 中同时保存 apo / holo 口袋坐标；通过 pocket_mode 选择采样条件：
  - holo: 设置 2（及训练）
  - apo:  设置 1（仅评估/采样）
"""

from __future__ import annotations

import os
import pickle
import sys

import lmdb
import torch
from torch.utils.data import Dataset, Subset
from tqdm.auto import tqdm

# 保证可从 apo2mol_settings 或 PAFlow 根目录导入
_PAFLOW_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PAFLOW_ROOT not in sys.path:
    sys.path.insert(0, _PAFLOW_ROOT)

from datasets.pl_data import ProteinLigandData, torchify_dict  # noqa: E402
from utils.data import PDBProtein, parse_sdf_file  # noqa: E402


def _process_one(args):
    i, holo_fn, apo_fn, ligand_fn, raw_path = args
    if holo_fn is None or apo_fn is None or ligand_fn is None:
        return i, None, 'missing_path'
    try:
        holo_dict = PDBProtein(os.path.join(raw_path, holo_fn)).to_dict_atom()
        apo_dict = PDBProtein(os.path.join(raw_path, apo_fn)).to_dict_atom()
        ligand_dict = parse_sdf_file(os.path.join(raw_path, ligand_fn))

        if len(ligand_dict['element']) < 2:
            # 单原子配体没有 pairwise 边，bond diffusion 的 add_noise 会在空 tensor 上崩
            return i, None, 'too_few_ligand_atoms'
        if len(holo_dict['element']) == 0 or len(apo_dict['element']) == 0:
            return i, None, 'empty_pocket'
        if len(holo_dict['element']) != len(apo_dict['element']):
            return i, None, 'atom_count_mismatch'
        if not (holo_dict['element'] == apo_dict['element']).all():
            return i, None, 'element_mismatch'

        data = ProteinLigandData.from_protein_ligand_dicts(
            protein_dict=torchify_dict(holo_dict),
            ligand_dict=torchify_dict(ligand_dict),
        )
        if 0 in data.ligand_bond_type:
            return i, None, 'bad_bond_type'

        data.protein_pos_holo = torch.as_tensor(holo_dict['pos'], dtype=torch.float32)
        data.protein_pos_apo = torch.as_tensor(apo_dict['pos'], dtype=torch.float32)
        data.protein_pos = data.protein_pos_holo.clone()

        data.protein_filename = holo_fn
        data.holo_filename = holo_fn
        data.apo_filename = apo_fn
        data.ligand_filename = ligand_fn
        # NormalizeVina 需要 affinity；Apo2Mol 无对接标签，用占位值
        data.affinity = -7.0

        return i, pickle.dumps(data.to_dict()), None
    except Exception as e:
        return i, None, f'{type(e).__name__}:{e}'


class Apo2MolPAFlowDataset(Dataset):
    """按原始 Apo2Mol index 顺序写入；成功样本使用紧凑 key 0..N-1。"""

    def __init__(
        self,
        raw_path,
        index_path,
        processed_path=None,
        pocket_mode='holo',
        transform=None,
        version='paflow_v1',
        num_workers=8,
        affinity_lmdb=None,
    ):
        super().__init__()
        assert pocket_mode in ('holo', 'apo'), f'pocket_mode must be holo|apo, got {pocket_mode}'
        self.raw_path = raw_path.rstrip('/')
        self.index_path = index_path
        self.pocket_mode = pocket_mode
        self.transform = transform
        self.version = version
        self.num_workers = num_workers
        self.affinity_lmdb = affinity_lmdb if affinity_lmdb and os.path.exists(affinity_lmdb) else None

        if processed_path is None:
            processed_path = os.path.join(
                os.path.dirname(self.raw_path),
                os.path.basename(self.raw_path) + f'_apo2mol_{version}.lmdb',
            )
        self.processed_path = processed_path
        self.map_path = self.processed_path + '.orig_to_new.pkl'

        self.db = None
        self.keys = None
        self.orig_to_new = None
        self._aff_db = None

        if not os.path.exists(self.processed_path):
            print(f'{self.processed_path} does not exist, begin processing data')
            self._process()
        self._load_maps()

    def _load_maps(self):
        with open(self.map_path, 'rb') as f:
            self.orig_to_new = pickle.load(f)

    def _connect_db(self):
        assert self.db is None
        self.db = lmdb.open(
            self.processed_path,
            map_size=64 * (1024 ** 3),
            create=False,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with self.db.begin() as txn:
            raw_keys = list(txn.cursor().iternext(values=False))
        # 按数值排序，避免 "10" 排在 "2" 前
        self.keys = sorted(raw_keys, key=lambda k: int(k))

    def _close_db(self):
        if self.db is not None:
            self.db.close()
        self.db = None
        self.keys = None

    def _process(self):
        import multiprocessing as mp

        os.makedirs(os.path.dirname(self.processed_path) or '.', exist_ok=True)
        with open(self.index_path, 'rb') as f:
            index = pickle.load(f)

        tasks = []
        for i, item in enumerate(index):
            holo_fn, apo_fn, ligand_fn = item[0], item[1], item[2]
            tasks.append((i, holo_fn, apo_fn, ligand_fn, self.raw_path))

        db = lmdb.open(
            self.processed_path,
            map_size=64 * (1024 ** 3),
            create=True,
            subdir=False,
            readonly=False,
        )

        orig_to_new = {}
        skip_counts = {}
        new_id = 0
        n_workers = max(1, int(self.num_workers))

        with db.begin(write=True, buffers=True) as txn:
            if n_workers == 1:
                iterator = (_process_one(t) for t in tasks)
                iterator = tqdm(iterator, total=len(tasks), desc='process apo2mol')
                for orig_i, payload, err in iterator:
                    if payload is None:
                        skip_counts[err or 'unknown'] = skip_counts.get(err or 'unknown', 0) + 1
                        continue
                    txn.put(str(new_id).encode(), payload)
                    orig_to_new[orig_i] = new_id
                    new_id += 1
            else:
                with mp.Pool(processes=n_workers) as pool:
                    for orig_i, payload, err in tqdm(
                        pool.imap_unordered(_process_one, tasks, chunksize=16),
                        total=len(tasks),
                        desc=f'process apo2mol (workers={n_workers})',
                    ):
                        if payload is None:
                            skip_counts[err or 'unknown'] = skip_counts.get(err or 'unknown', 0) + 1
                            continue
                        txn.put(str(new_id).encode(), payload)
                        orig_to_new[orig_i] = new_id
                        new_id += 1

        db.close()
        with open(self.map_path, 'wb') as f:
            pickle.dump(orig_to_new, f)

        meta = {
            'n_index': len(index),
            'n_kept': len(orig_to_new),
            'n_skipped': len(index) - len(orig_to_new),
            'skip_counts': skip_counts,
            'processed_path': self.processed_path,
        }
        with open(self.processed_path + '.meta.pkl', 'wb') as f:
            pickle.dump(meta, f)
        print(f'[Apo2MolPAFlow] kept={meta["n_kept"]} skipped={meta["n_skipped"]} detail={skip_counts}')

    def __len__(self):
        if self.db is None:
            self._connect_db()
        return len(self.keys)

    def __getitem__(self, idx):
        data = self.get_ori_data(idx)
        if self.transform is not None:
            data = self.transform(data)
        return data

    def get_ori_data(self, idx):
        if self.db is None:
            self._connect_db()
        # Subset 传入的是紧凑 LMDB id（0..N-1），直接按 key 读取
        key = str(int(idx)).encode()
        payload = self.db.begin().get(key)
        if payload is None:
            raise KeyError(f'LMDB missing key={idx} in {self.processed_path}')
        data = pickle.loads(payload)
        data = ProteinLigandData(**data)
        data.id = int(idx)

        if self.pocket_mode == 'apo':
            data.protein_pos = data.protein_pos_apo.clone()
            # ESP / site 按 protein_filename 查网格；apo 条件必须用 apo 路径
            data.protein_filename = data.apo_filename
        else:
            data.protein_pos = data.protein_pos_holo.clone()
            data.protein_filename = data.holo_filename

        # 旧 LMDB 可能缺 residue 索引（VoteNet 需要）
        if not hasattr(data, 'protein_atom_to_residue') or data.protein_atom_to_residue is None:
            data.protein_atom_to_residue = self._atom_to_residue_for(data.protein_filename)

        # 覆盖占位 affinity=-7.0：Vina sidecar 就绪后写入真实分数
        aff = self._lookup_affinity(key)
        if aff is not None:
            data.affinity = float(aff)

        assert data.protein_pos.size(0) > 0
        return data

    def _lookup_affinity(self, key: bytes):
        if self.affinity_lmdb is None:
            return None
        if self._aff_db is None:
            self._aff_db = lmdb.open(
                self.affinity_lmdb,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                subdir=False,
            )
        with self._aff_db.begin() as txn:
            raw = txn.get(key)
        if raw is None:
            return None
        rec = pickle.loads(raw)
        if rec.get('error') or rec.get('affinity') is None:
            return None
        return float(rec['affinity'])

    def _atom_to_residue_for(self, protein_filename: str):
        """从口袋 PDB 现场解析 atom→residue；按文件名缓存。"""
        import torch
        from utils.data import PDBProtein

        cache = getattr(self, '_atom_to_residue_cache', None)
        if cache is None:
            cache = {}
            self._atom_to_residue_cache = cache
        key = str(protein_filename)
        if key in cache:
            return cache[key].clone()

        pdb_path = os.path.join(self.raw_path, key)
        prot = PDBProtein(pdb_path)
        atom_to_residue = torch.as_tensor(prot.atom_to_residue, dtype=torch.long)
        cache[key] = atom_to_residue
        return atom_to_residue.clone()


def remap_split(split_path, orig_to_new_path, out_path):
    """将 Apo2Mol 原始 split 索引映射到紧凑 LMDB 索引。"""
    split = torch.load(split_path, map_location='cpu')
    with open(orig_to_new_path, 'rb') as f:
        orig_to_new = pickle.load(f)

    remapped = {}
    for name, indices in split.items():
        kept = []
        for oi in indices:
            oi = int(oi)
            if oi in orig_to_new:
                kept.append(orig_to_new[oi])
        remapped[name] = kept
        print(f'[split] {name}: {len(indices)} -> {len(kept)}')

    # PAFlow 训练脚本用 subsets['test'] 做 validation
    if 'valid' in remapped and 'test' in remapped:
        remapped['test_official'] = list(remapped['test'])
        remapped['valid'] = list(remapped['valid'])

    torch.save(remapped, out_path)
    print(f'[split] wrote {out_path}')
    return remapped


def _keep_ids_min_ligand_atoms(dataset, min_atoms=2):
    """LMDB id 中配体原子数 >= min_atoms 的集合。结果缓存到 processed_path 旁。"""
    cache_path = dataset.processed_path + f'.keep_ge{min_atoms}atoms.pkl'
    if os.path.isfile(cache_path):
        with open(cache_path, 'rb') as f:
            keep = pickle.load(f)
        return set(map(int, keep))

    keep = []
    n_drop = 0
    for i in range(len(dataset)):
        n = int(dataset.get_ori_data(i).ligand_element.size(0))
        if n >= min_atoms:
            keep.append(i)
        else:
            n_drop += 1
    with open(cache_path, 'wb') as f:
        pickle.dump(keep, f)
    print(f'[apo2mol] keep {len(keep)} / {len(dataset)} ligands (>= {min_atoms} atoms), drop {n_drop} -> {cache_path}')
    return set(keep)


def _keep_ids_with_valid_affinity(dataset):
    """affinity sidecar 中打分成功的 LMDB id 集合。"""
    if dataset.affinity_lmdb is None:
        return None

    aff_path = dataset.affinity_lmdb
    try:
        stamp = f'{os.path.getmtime(aff_path):.0f}_{os.path.getsize(aff_path)}'
    except OSError:
        stamp = 'nostat'
    cache_path = aff_path + f'.valid_ids_{stamp}.pkl'
    if os.path.isfile(cache_path):
        with open(cache_path, 'rb') as f:
            keep = pickle.load(f)
        return set(map(int, keep))

    env = lmdb.open(
        aff_path,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        subdir=False,
    )
    keep = []
    n_bad = 0
    with env.begin() as txn:
        for k, v in txn.cursor():
            try:
                rec = pickle.loads(v)
            except Exception:
                n_bad += 1
                continue
            if rec.get('error') or rec.get('affinity') is None:
                n_bad += 1
                continue
            keep.append(int(k.decode() if isinstance(k, bytes) else k))
    env.close()

    with open(cache_path, 'wb') as f:
        pickle.dump(keep, f)
    print(
        f'[apo2mol] affinity valid={len(keep)} bad/missing={n_bad} '
        f'from {aff_path} -> {cache_path}'
    )
    return set(keep)


def _filter_split_indices(indices, keep_ids):
    return [int(i) for i in indices if int(i) in keep_ids]


def build_apo2mol_subsets(config, transform=None):
    """供 get_dataset / 采样脚本调用。"""
    pocket_mode = getattr(config, 'pocket_mode', 'holo')
    processed_path = getattr(config, 'processed_path', None)
    index_path = getattr(config, 'index', None)
    if index_path is None:
        raise ValueError('data.index is required for apo2mol_pl')

    dataset = Apo2MolPAFlowDataset(
        raw_path=config.path,
        index_path=index_path,
        processed_path=processed_path,
        pocket_mode=pocket_mode,
        transform=transform,
        version=getattr(config, 'version', 'paflow_v1'),
        num_workers=int(getattr(config, 'num_workers', 8)),
        affinity_lmdb=getattr(config, 'affinity_lmdb', None),
    )

    if 'split' not in config:
        return dataset

    split = torch.load(config.split, map_location='cpu')
    use_valid_as_test = bool(getattr(config, 'use_valid_as_test', False))
    # 单原子配体没有 pairwise 边，bond diffusion 会在空 f_edge_attr 上崩
    keep_ids = _keep_ids_min_ligand_atoms(dataset, min_atoms=2)

    # 默认跳过 Vina 失败 / 缺失样本；设 skip_missing_affinity: false 可保留占位 -7.0
    skip_missing_affinity = bool(getattr(config, 'skip_missing_affinity', True))
    if skip_missing_affinity and dataset.affinity_lmdb is not None:
        aff_ids = _keep_ids_with_valid_affinity(dataset)
        if aff_ids is not None:
            before = len(keep_ids)
            keep_ids = keep_ids & aff_ids
            print(
                f'[apo2mol] skip_missing_affinity=True: {before} -> {len(keep_ids)} '
                f'(drop {before - len(keep_ids)} without valid Vina)'
            )

    subsets = {}
    if 'train' in split:
        train_ids = _filter_split_indices(split['train'], keep_ids)
        subsets['train'] = Subset(dataset, indices=train_ids)
        if len(train_ids) != len(split['train']):
            print(f"[apo2mol] train {len(split['train'])} -> {len(train_ids)} (filtered)")
    if 'valid' in split:
        subsets['valid'] = Subset(dataset, indices=_filter_split_indices(split['valid'], keep_ids))

    if use_valid_as_test and 'valid' in split:
        # 训练时：用 valid 充当 PAFlow 的 val（代码读 subsets['test']）
        subsets['test'] = Subset(dataset, indices=_filter_split_indices(split['valid'], keep_ids))
    else:
        test_key = 'test_official' if 'test_official' in split else 'test'
        subsets['test'] = Subset(dataset, indices=_filter_split_indices(split[test_key], keep_ids))

    return dataset, subsets
