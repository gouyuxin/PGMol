"""Batch QED / SA / Vina Score+Min+Dock for one sampling directory."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob

import numpy as np
import torch
from rdkit import Chem, RDLogger
from tqdm.auto import tqdm

BOND10 = "/home/gouyuxin/PAFlow_bond10"
sys.path.insert(0, BOND10)

from utils.evaluation import scoring_func  # noqa: E402
from utils.evaluation.docking_vina import PrepProt, VinaDockingTask  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def protein_fn_from_ligand(ligand_filename):
    return os.path.join(
        os.path.dirname(ligand_filename),
        os.path.basename(ligand_filename)[:10] + ".pdb",
    )


def prepare_receptor(protein_path):
    prot = PrepProt(protein_path)
    protein_pqr = protein_path[:-4] + ".pqr"
    protein_pdbqt = protein_path[:-4] + ".pdbqt"
    if not os.path.exists(protein_pqr):
        prot.addH(protein_pqr)
    if not os.path.exists(protein_pdbqt):
        prot.get_pdbqt(protein_pdbqt)
    if not os.path.exists(protein_pdbqt):
        raise FileNotFoundError("Failed to prepare receptor pdbqt: %s" % protein_pdbqt)


def eval_one(payload):
    idx, molblock, protein_fn, protein_root, exhaustiveness, tmp_dir = payload
    from rdkit import Chem as _Chem
    from rdkit import RDLogger as _RDLogger

    _RDLogger.DisableLog("rdApp.*")
    mol = _Chem.MolFromMolBlock(molblock, sanitize=True)
    if mol is None:
        return idx, None, "MolFromMolBlock failed"
    try:
        smiles = _Chem.MolToSmiles(mol)
    except Exception as exc:
        return idx, None, "MolToSmiles: %s" % exc
    if "." in smiles:
        return idx, None, "fragment: %s" % smiles
    try:
        chem_results = scoring_func.get_chem(mol)
        vina_task = VinaDockingTask.from_generated_mol(
            mol, protein_fn, protein_root=protein_root, tmp_dir=tmp_dir
        )
        score_only = vina_task.run(mode="score_only", exhaustiveness=exhaustiveness, cpu=1)
        minimize = vina_task.run(mode="minimize", exhaustiveness=exhaustiveness, cpu=1)
        dock = vina_task.run(mode="dock", exhaustiveness=exhaustiveness, cpu=1)
        rec = {
            "mol": mol,
            "smiles": smiles,
            "ligand_filename": protein_fn,
            "chem_results": chem_results,
            "vina": {
                "score_only": score_only,
                "minimize": minimize,
                "dock": dock,
            },
        }
        return idx, rec, None
    except Exception:
        return idx, None, traceback.format_exc(limit=2)


def stats(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(np.mean(arr)), float(np.median(arr))


def pocket_indices(sample_path):
    pts = glob(os.path.join(sample_path, "result_*.pt"))
    return sorted(int(os.path.basename(p)[7:-3]) for p in pts)


def eval_pocket(sample_path, protein_root, pdb_idx, n_workers, exhaustiveness, tmp_dir):
    pt_path = os.path.join(sample_path, "result_%d.pt" % pdb_idx)
    r = torch.load(pt_path, map_location="cpu")
    ligand_filename = r["data"].ligand_filename
    protein_fn = protein_fn_from_ligand(ligand_filename)
    protein_path = os.path.join(protein_root, protein_fn)
    if not os.path.isfile(protein_path):
        raise FileNotFoundError(protein_path)
    prepare_receptor(protein_path)

    mols = r.get("gen_mols") or []
    pocket_tmp = os.path.join(tmp_dir, "p%d" % pdb_idx)
    os.makedirs(pocket_tmp, exist_ok=True)
    payloads = []
    for i, mol in enumerate(mols):
        if mol is None:
            continue
        payloads.append(
            (i, Chem.MolToMolBlock(mol), protein_fn, protein_root, exhaustiveness, pocket_tmp)
        )
    results = [None] * len(mols)
    n_fail = 0
    workers = max(1, min(n_workers, len(payloads) or 1))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(eval_one, p) for p in payloads]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="p%d" % pdb_idx):
            idx, rec, err = fut.result()
            if rec is None:
                n_fail += 1
                print("[fail p%d i%d] %s" % (pdb_idx, idx, (err or "unknown").splitlines()[-1]), flush=True)
                continue
            rec["ligand_filename"] = ligand_filename
            results[idx] = rec
    kept = [x for x in results if x is not None]
    out_pkl = os.path.join(sample_path, "vina%d.pkl" % pdb_idx)
    with open(out_pkl, "wb") as f:
        pickle.dump(kept, f)

    qed = [x["chem_results"]["qed"] for x in kept]
    sa = [x["chem_results"]["sa"] for x in kept]
    v_score = [x["vina"]["score_only"][0]["affinity"] for x in kept]
    v_min = [x["vina"]["minimize"][0]["affinity"] for x in kept]
    v_dock = [x["vina"]["dock"][0]["affinity"] for x in kept]
    eval_dir = os.path.join(sample_path, "eval_results")
    os.makedirs(eval_dir, exist_ok=True)
    txt = os.path.join(eval_dir, "pocket_%d_qed_sa_vina.txt" % pdb_idx)
    lines = [
        "n_eval=%d n_fail=%d / %d" % (len(kept), n_fail, len(payloads)),
        "QED:        mean=%.4f median=%.4f" % stats(qed),
        "SA:         mean=%.4f median=%.4f" % stats(sa),
        "Vina Score: mean=%.4f median=%.4f" % stats(v_score),
        "Vina Min:   mean=%.4f median=%.4f" % stats(v_min),
        "Vina Dock:  mean=%.4f median=%.4f" % stats(v_dock),
        "saved %s" % out_pkl,
    ]
    with open(txt, "w") as f:
        f.write("\n".join(lines) + "\n")
    for line in lines:
        print(line, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_path", required=True)
    parser.add_argument(
        "--protein_root",
        default="/home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0",
    )
    parser.add_argument("--n_workers", type=int, default=32)
    parser.add_argument("--exhaustiveness", type=int, default=16)
    parser.add_argument("--pockets", type=str, default="")
    args = parser.parse_args()
    sample_path = os.path.abspath(args.sample_path)
    if args.pockets.strip():
        pockets = [int(x) for x in args.pockets.split(",") if x.strip() != ""]
    else:
        pockets = pocket_indices(sample_path)
    tmp_dir = os.path.join(sample_path, "tmp_eval")
    os.makedirs(tmp_dir, exist_ok=True)
    print("sample %s pockets %s workers %d" % (sample_path, pockets, args.n_workers), flush=True)
    for pdb_idx in pockets:
        pkl = os.path.join(sample_path, "vina%d.pkl" % pdb_idx)
        if os.path.isfile(pkl) and os.path.getsize(pkl) > 0:
            print("skip existing vina%d.pkl" % pdb_idx, flush=True)
            continue
        eval_pocket(
            sample_path,
            args.protein_root,
            pdb_idx,
            args.n_workers,
            args.exhaustiveness,
            tmp_dir,
        )


if __name__ == "__main__":
    main()
