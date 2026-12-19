#!/usr/bin/env python3
"""
Extract 10 A ligand-centered pockets for filtered APObind pairs.

Follows MTMGen others/pocket10.py idea:
  keep a residue if ANY heavy atom is within POCKET_RADIUS of ANY ligand heavy atom.
Writes both apo and holo pockets when both receptors are provided.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Optional, Set, Tuple

import numpy as np
from Bio.PDB import PDBIO, PDBParser, Select
from rdkit import Chem


class PocketSelect(Select):
    def __init__(self, keep_ids: Set[Tuple]):
        self.keep_ids = keep_ids

    def accept_residue(self, residue):
        het, resseq, icode = residue.id
        if het.strip():
            return 0
        key = (residue.get_parent().id, int(resseq), (icode or "").strip())
        return 1 if key in self.keep_ids else 0


def ligand_heavy_xyz(path: str) -> Optional[np.ndarray]:
    p = path.lower()
    mol = None
    if p.endswith(".sdf"):
        for m in Chem.SDMolSupplier(path, removeHs=True, sanitize=True):
            if m is not None and m.GetNumConformers() > 0:
                mol = m
                break
    elif p.endswith(".mol2"):
        mol = Chem.MolFromMol2File(path, removeHs=True, sanitize=True)
    elif p.endswith(".pdb"):
        mol = Chem.MolFromPDBFile(path, removeHs=True, sanitize=True)
    if mol is None or mol.GetNumConformers() == 0:
        return None
    conf = mol.GetConformer()
    xyz = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        pos = conf.GetAtomPosition(atom.GetIdx())
        xyz.append([pos.x, pos.y, pos.z])
    if not xyz:
        return None
    return np.asarray(xyz, float)


def extract_pocket(rec_pdb: str, lig_xyz: np.ndarray, out_pdb: str, radius: float) -> int:
    parser = PDBParser(QUIET=True)
    st = parser.get_structure("rec", rec_pdb)
    model = list(st.get_models())[0]
    keep = set()
    for ch in model:
        for res in ch:
            het, resseq, icode = res.id
            if het.strip():
                continue
            coords = []
            for atom in res.get_atoms():
                elem = (atom.element or "").upper()
                if elem == "H":
                    continue
                coords.append(atom.get_coord())
            if not coords:
                continue
            X = np.asarray(coords, float)
            d2 = np.sum((X[:, None, :] - lig_xyz[None, :, :]) ** 2, axis=-1)
            if float(np.sqrt(np.min(d2))) <= radius:
                keep.add((ch.id, int(resseq), (icode or "").strip()))
    if not keep:
        return 0
    io = PDBIO()
    io.set_structure(st)
    os.makedirs(os.path.dirname(os.path.abspath(out_pdb)) or ".", exist_ok=True)
    io.save(out_pdb, PocketSelect(keep))
    return len(keep)


def _get(row, keys):
    for k in keys:
        if k in row and str(row[k]).strip() and str(row[k]).strip().lower() != "nan":
            return str(row[k]).strip()
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kept-csv", required=True, help="apobind_kept.csv from filter script")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--radius", type=float, default=10.0)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    failed = []
    ok = 0

    with open(args.kept_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for i, row in enumerate(rows):
        pair_id = _get(row, ["pair_id", "id"]) or ("pair_%05d" % i)
        lig = _get(row, ["ligand_path", "ligand", "ligand_sdf", "ligand_mol2", "ref_ligand"])
        apo = _get(row, ["apo_pdb_path", "apo_path", "apo_protein"])
        holo = _get(row, ["holo_pdb_path", "holo_path", "holo_protein", "protein_pdb"])
        if not lig:
            failed.append({"pair_id": pair_id, "reason": "no_ligand"})
            continue
        xyz = ligand_heavy_xyz(lig)
        if xyz is None:
            failed.append({"pair_id": pair_id, "reason": "bad_ligand", "ligand": lig})
            continue

        case_dir = out_root / pair_id
        case_dir.mkdir(parents=True, exist_ok=True)

        for tag, rec in [("apo", apo), ("holo", holo)]:
            if not rec:
                continue
            if not os.path.exists(rec):
                failed.append({"pair_id": pair_id, "reason": "missing_%s" % tag, "path": rec})
                continue
            out_pdb = case_dir / ("%s_pocket10.pdb" % tag)
            nres = extract_pocket(rec, xyz, str(out_pdb), args.radius)
            if nres <= 0:
                failed.append({"pair_id": pair_id, "reason": "empty_%s_pocket" % tag})
            else:
                ok += 1

        # also copy / note ligand path in a sidecar
        with open(case_dir / "meta.csv", "w", newline="", encoding="utf-8") as mf:
            w = csv.DictWriter(mf, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerow(row)

    fail_path = out_root / "pocket_failed.csv"
    with open(fail_path, "w", newline="", encoding="utf-8") as f:
        if failed:
            keys = sorted({k for r in failed for k in r})
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(failed)
        else:
            f.write("pair_id,reason\n")

    print("[done] pockets_written≈%d failed=%d out=%s" % (ok, len(failed), out_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
