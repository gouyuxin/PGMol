"""把 MolGenBench 的口袋/参考配体写成 PAFlow bond LMDB。

字段对齐 crossdocked_v1.1_rmsd1.0_pocket10_bond_processed_final.lmdb
（含 protein_atom_to_residue，guide_bond4 残基图要用）。

默认只扫本地 TestSamples。完整靶点解压后把 --src 指到含
<UniProt>/<UniProt>_pocket10.pdb 和 <UniProt>_lig.sdf 的目录再跑一次。

产出（相对 PAFlow_bond9/data）：
  molgenbench/index.pkl
  molgenbench_processed_final.lmdb
  molgenbench_split.pt          # test = 全部靶点
"""

import argparse
import importlib.util
import os
import pickle
import shutil
import sys

import lmdb
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from datasets.pl_data import ProteinLigandData, torchify_dict  # noqa: E402


def _load_dmdiff_parser():
    path = "/home/gouyuxin/DMDiff/utils/data_new.py"
    spec = importlib.util.spec_from_file_location("dmdiff_data_new", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PDBProtein, mod.parse_sdf_file


def find_pairs(src):
    pairs = []
    for dirpath, _, filenames in os.walk(src):
        pockets = [fn for fn in filenames if fn.endswith("_pocket10.pdb")]
        for pocket_fn in pockets:
            uid = pocket_fn[: -len("_pocket10.pdb")]
            lig_fn = f"{uid}_lig.sdf"
            if lig_fn not in filenames:
                continue
            pairs.append((uid, os.path.join(dirpath, pocket_fn), os.path.join(dirpath, lig_fn)))
    pairs.sort(key=lambda x: x[0])
    return pairs


def stage_raw(pairs, raw_dir):
    if os.path.isdir(raw_dir):
        shutil.rmtree(raw_dir)
    os.makedirs(raw_dir, exist_ok=True)
    index = []
    for uid, pocket_src, lig_src in pairs:
        pocket_rel = os.path.join(uid, f"{uid}_pocket10.pdb")
        lig_rel = os.path.join(uid, f"{uid}_lig.sdf")
        os.makedirs(os.path.join(raw_dir, uid), exist_ok=True)
        shutil.copy2(pocket_src, os.path.join(raw_dir, pocket_rel))
        shutil.copy2(lig_src, os.path.join(raw_dir, lig_rel))
        index.append((pocket_rel, lig_rel))
    with open(os.path.join(raw_dir, "index.pkl"), "wb") as f:
        pickle.dump(index, f)
    return index


def build_lmdb(raw_dir, index, lmdb_path, PDBProtein, parse_sdf_file):
    for suffix in ("", "-lock"):
        path = lmdb_path + suffix
        if os.path.exists(path):
            os.remove(path)
    db = lmdb.open(
        lmdb_path,
        map_size=10 * (1024 * 1024 * 1024),
        create=True,
        subdir=False,
        readonly=False,
    )
    skipped = []
    kept = []
    with db.begin(write=True) as txn:
        for i, (pocket_fn, ligand_fn) in enumerate(index):
            try:
                pocket_dict = PDBProtein(os.path.join(raw_dir, pocket_fn)).to_dict_atom()
                ligand_dict = parse_sdf_file(os.path.join(raw_dir, ligand_fn))
                data = ProteinLigandData.from_protein_ligand_dicts(
                    protein_dict=torchify_dict(pocket_dict),
                    ligand_dict=torchify_dict(ligand_dict),
                )
                data.protein_filename = pocket_fn
                data.ligand_filename = ligand_fn
                txn.put(key=str(i).encode(), value=pickle.dumps(data.to_dict()))
                kept.append(i)
                print(
                    f"[{i}] {pocket_fn}  protein_atoms={data.protein_element.size(0)}  "
                    f"ligand_atoms={data.ligand_element.size(0)}  "
                    f"residues={int(data.protein_atom_to_residue.max()) + 1}"
                )
            except Exception as exc:
                skipped.append((pocket_fn, ligand_fn, repr(exc)))
                print(f"[skip {i}] {ligand_fn}: {exc}")
    db.close()
    return kept, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="/home/gouyuxin/MolGenBench/TestSamples")
    parser.add_argument("--raw_dir", default=os.path.join(ROOT, "data", "molgenbench"))
    parser.add_argument(
        "--lmdb",
        default=os.path.join(ROOT, "data", "molgenbench_processed_final.lmdb"),
    )
    parser.add_argument(
        "--split",
        default=os.path.join(ROOT, "data", "molgenbench_split.pt"),
    )
    args = parser.parse_args()

    pairs = find_pairs(args.src)
    if not pairs:
        raise SystemExit(f"no <UniProt>_pocket10.pdb + <UniProt>_lig.sdf under {args.src}")
    print(f"found {len(pairs)} pockets under {args.src}")
    index = stage_raw(pairs, args.raw_dir)
    PDBProtein, parse_sdf_file = _load_dmdiff_parser()
    kept, skipped = build_lmdb(args.raw_dir, index, args.lmdb, PDBProtein, parse_sdf_file)
    split = {"train": [], "val": [], "test": kept}
    torch.save(split, args.split)
    print(f"lmdb: {args.lmdb}")
    print(f"split test={kept} skipped={len(skipped)}")
    if skipped:
        for item in skipped:
            print("SKIP", item)


if __name__ == "__main__":
    main()
