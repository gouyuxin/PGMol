"""MolPilot scRMSD: spyrmsd.symmrmsd of generated pose vs Vina dock pose."""
from __future__ import annotations

import argparse
import os
import pickle
from glob import glob

import numpy as np
from openbabel import openbabel as ob
from openbabel import pybel
from rdkit import Chem, RDLogger
from spyrmsd import molecule
from spyrmsd import rmsd as spy_rmsd

RDLogger.DisableLog("rdApp.*")
ob.obErrorLog.SetOutputLevel(0)
ob.obErrorLog.StopLogging()


def symmetry_rmsd(mol, ref):
    mol = molecule.Molecule.from_rdkit(mol)
    ref = molecule.Molecule.from_rdkit(ref)
    return spy_rmsd.symmrmsd(
        ref.coordinates,
        mol.coordinates,
        ref.atomicnums,
        mol.atomicnums,
        ref.adjacency_matrix,
        mol.adjacency_matrix,
    )


def dock_mol(gen, pose):
    gen = Chem.Mol(Chem.RemoveHs(gen))
    pyb = pybel.readstring("pdbqt", pose)
    xyz = np.array([a.coords for a in pyb.atoms], dtype=float)
    z = np.array([a.atomicnum for a in pyb.atoms], dtype=int)
    heavy = xyz[z > 1]
    if heavy.shape[0] != gen.GetNumAtoms():
        return None
    conf = gen.GetConformer()
    for i, p in enumerate(heavy):
        conf.SetAtomPosition(i, p.tolist())
    return gen


def scrmsd_one(gen, pose):
    try:
        docked = dock_mol(gen, pose)
        if docked is None:
            return np.nan
        gen0 = Chem.RemoveHs(Chem.Mol(gen))
        return float(symmetry_rmsd(gen0, docked))
    except Exception:
        return np.nan


def eval_record(rec):
    pose = rec.get("vina", {}).get("dock", [{}])[0].get("pose")
    mol = rec.get("mol")
    if pose is None or mol is None:
        return np.nan
    return scrmsd_one(mol, pose)


def pocket_from_pkl(path):
    with open(path, "rb") as f:
        recs = pickle.load(f)
    vals = [eval_record(r) for r in recs]
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    return arr, len(recs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_path", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    sample_path = os.path.abspath(args.sample_path)
    pkls = sorted(
        glob(os.path.join(sample_path, "vina*.pkl")),
        key=lambda p: int(os.path.basename(p)[4:-4]),
    )
    if not pkls:
        raise SystemExit("no vina*.pkl under %s" % sample_path)
    eval_dir = os.path.join(sample_path, "eval_results")
    os.makedirs(eval_dir, exist_ok=True)
    rows = []
    allv = []
    n_total = 0
    for pkl in pkls:
        pocket = int(os.path.basename(pkl)[4:-4])
        arr, n_rec = pocket_from_pkl(pkl)
        n_total += n_rec
        allv.append(arr)
        lt1 = 100.0 * float(np.mean(arr < 1.0)) if arr.size else float("nan")
        lt2 = 100.0 * float(np.mean(arr < 2.0)) if arr.size else float("nan")
        mean = float(np.mean(arr)) if arr.size else float("nan")
        med = float(np.median(arr)) if arr.size else float("nan")
        rows.append((pocket, arr.size, n_rec, mean, med, lt1, lt2))
        print(
            "p%d  n=%d/%d  mean=%.3f med=%.3f  <1A=%.1f%%  <2A=%.1f%%"
            % (pocket, arr.size, n_rec, mean, med, lt1, lt2),
            flush=True,
        )
    cat = np.concatenate([a for a in allv if a.size]) if any(a.size for a in allv) else np.array([])
    npy = os.path.join(eval_dir, "scrmsd.npy")
    np.save(npy, cat)
    txt = os.path.join(eval_dir, "scrmsd.txt")
    lines = [
        "===== MolPilot scRMSD  spyrmsd.symmrmsd  %s =====" % os.path.basename(sample_path),
        "pockets %d  mols_ok %d of %d  coverage %.1f%%"
        % (len(rows), cat.size, n_total, 100.0 * cat.size / n_total if n_total else 0),
        "mean %.3f  med %.3f" % (float(np.mean(cat)) if cat.size else float("nan"), float(np.median(cat)) if cat.size else float("nan")),
        "scRMSD < 1 A: %.1f%%  (%d/%d)"
        % (100.0 * float(np.mean(cat < 1.0)) if cat.size else float("nan"), int((cat < 1).sum()) if cat.size else 0, cat.size),
        "scRMSD < 2 A: %.1f%%  (%d/%d)"
        % (100.0 * float(np.mean(cat < 2.0)) if cat.size else float("nan"), int((cat < 2).sum()) if cat.size else 0, cat.size),
        "pocket-mean <2 A: %.1f%%" % float(np.nanmean([r[6] for r in rows])),
        "p  n_ok  mean  med  <1A%  <2A%",
    ]
    for pocket, n_ok, n_rec, mean, med, lt1, lt2 in rows:
        lines.append(" %2d  %d/%d  %.3f  %.3f  %.1f  %.1f" % (pocket, n_ok, n_rec, mean, med, lt1, lt2))
    with open(txt, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:7]), flush=True)
    print("saved", txt, npy, flush=True)


if __name__ == "__main__":
    main()
