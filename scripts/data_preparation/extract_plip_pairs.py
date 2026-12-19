"""
对 CrossDocked pocket10 数据集批量跑 PLIP，写出原子对正样本。

下标与 PocketLigandPairDataset 一致（parse_sdf_file / PDBProtein）。

用法：
  python scripts/data_preparation/extract_plip_pairs.py \
    --data_dir /home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0_pocket10_bond \
    --save_path /home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0_pocket10_bond_plip_pairs.pkl \
    --num_workers 16

调试前几个样本：
  python scripts/data_preparation/extract_plip_pairs.py \
    --data_dir ... --save_path /tmp/plip_debug.pkl --max_items 8 --num_workers 1
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from functools import partial
from multiprocessing import get_context

from tqdm.auto import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from plip_processor import process_pair  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0_pocket10_bond",
    )
    parser.add_argument(
        "--index_path",
        type=str,
        default="",
        help="默认 {data_dir}/index.pkl",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="",
        help="默认 {data_dir 的上一级}/{basename}_plip_pairs.pkl",
    )
    parser.add_argument("--tmp_dir", type=str, default="")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--max_items", type=int, default=-1)
    parser.add_argument("--match_thr", type=float, default=0.5)
    parser.add_argument("--join_backend", type=str, default="rdkit", choices=["rdkit", "obabel"])
    parser.add_argument(
        "--ring_pair_mode",
        type=str,
        default="cartesian",
        choices=["cartesian", "closest"],
        help="盐桥/π-π/π-cation：基团内全笛卡尔积，或只保留最近原子对",
    )
    parser.add_argument("--keep_failed", action="store_true")
    return parser.parse_args()


def _worker(item, data_dir, proc_kw):
    idx, pocket_rel, ligand_rel = item
    rec = process_pair(
        os.path.join(data_dir, ligand_rel),
        os.path.join(data_dir, pocket_rel),
        **proc_kw,
    )
    rec["index"] = idx
    rec["pocket_fn"] = pocket_rel
    rec["ligand_fn"] = ligand_rel
    return rec


def main():
    args = parse_args()
    data_dir = args.data_dir.rstrip("/")
    index_path = args.index_path or os.path.join(data_dir, "index.pkl")
    save_path = args.save_path or (
        os.path.join(os.path.dirname(data_dir), os.path.basename(data_dir) + "_plip_pairs.pkl")
    )
    tmp_dir = args.tmp_dir or os.path.join(os.path.dirname(save_path), "tmp_plip")
    os.makedirs(tmp_dir, exist_ok=True)

    with open(index_path, "rb") as f:
        index = pickle.load(f)

    tasks = []
    for i, row in enumerate(index):
        if row is None or row[0] is None:
            continue
        pocket_fn, ligand_fn = row[0], row[1]
        tasks.append((i, pocket_fn, ligand_fn))
        if args.max_items > 0 and len(tasks) >= args.max_items:
            break

    proc_kw = dict(
        tmp_dir=tmp_dir,
        match_thr=args.match_thr,
        join_backend=args.join_backend,
        ring_pair_mode=args.ring_pair_mode,
        skip_hydrogens=True,
    )
    worker = partial(_worker, data_dir=data_dir, proc_kw=proc_kw)

    results = []
    n_ok, n_fail, n_pairs = 0, 0, 0
    ctx = get_context("spawn")
    if args.num_workers <= 1:
        iterator = map(worker, tasks)
    else:
        pool = ctx.Pool(args.num_workers)
        iterator = pool.imap_unordered(worker, tasks, chunksize=4)

    try:
        for rec in tqdm(iterator, total=len(tasks), desc="PLIP"):
            if rec.get("ok"):
                n_ok += 1
                n_pairs += int(rec["plip_ligand_index"].shape[0])
            else:
                n_fail += 1
            if rec.get("ok") or args.keep_failed:
                results.append(rec)
    finally:
        if args.num_workers > 1:
            pool.close()
            pool.join()

    table = {}
    for rec in results:
        table[rec["ligand_fn"]] = rec

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump(
            {
                "pairs": table,
                "interaction_types": (
                    "hbond",
                    "hydrophobic",
                    "saltbridge",
                    "pistack",
                    "pication",
                    "halogen",
                ),
                "match_thr": args.match_thr,
                "join_backend": args.join_backend,
                "ring_pair_mode": args.ring_pair_mode,
                "n_ok": n_ok,
                "n_fail": n_fail,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print(
        f"Done. ok={n_ok} fail={n_fail} mapped_pairs={n_pairs} "
        f"avg={n_pairs / max(n_ok, 1):.2f} -> {save_path}"
    )


if __name__ == "__main__":
    main()
