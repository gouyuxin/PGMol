#!/usr/bin/env python3
"""
Approximate MTMGen-style APObind filtering.

MTMGen paper (Bioinformatics 2026) describes, but does NOT publish exact cutoffs for:
  1) apo–holo structural correspondence
     (sequence identity / coverage / TM-score / apo resolution / backbone RMSD)
  2) leakage control vs CrossDocked2020
     (remove overlapping apo/holo PDB IDs; Morgan fingerprint Tanimoto on ligands)

Default numeric thresholds below are therefore *reconstructed* from:
  - original APObind construction (identity/coverage >= 0.8, CA RMSD <= 15 A)
  - common apo–holo / leakage practice (TM-score >= 0.5, resolution <= 3.0 A,
    ligand Tanimoto <= 0.5)
and are fully configurable via CLI.

Expected APObind CSV columns (aliases accepted):
  pair_id / id
  apo_pdb / apo_pdb_id
  holo_pdb / holo_pdb_id
  apo_pdb_path / apo_path          (optional, for on-the-fly metrics)
  holo_pdb_path / holo_path        (optional)
  ligand_path / ligand / ligand_sdf / ligand_mol2
  seq_identity / identity          (optional precomputed, 0-1 or 0-100)
  seq_coverage / coverage          (optional)
  tm_score / tmscore               (optional)
  apo_resolution / resolution      (optional)
  backbone_rmsd / ca_rmsd / rmsd   (optional)

CrossDocked reference:
  --crossdocked-csv  MTMGen PART/ALL data.filtered.csv
  and/or --crossdocked-pdb-list / --crossdocked-smiles-list
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs, Descriptors
except ImportError as e:  # pragma: no cover
    raise SystemExit("rdkit is required: %s" % e)

# Biopython is only needed when computing missing structural metrics.
pairwise2 = None
PDBParser = None
AA3_TO_1 = {"MSE": "M"}


def _ensure_biopython():
    global pairwise2, PDBParser, AA3_TO_1
    if pairwise2 is not None and PDBParser is not None:
        return
    try:
        from Bio import pairwise2 as _pairwise2
        from Bio.PDB import PDBParser as _PDBParser
        from Bio.Data.IUPACData import protein_letters_3to1
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "biopython is required for --compute-missing-metrics / structure parsing: %s" % e
        )
    pairwise2 = _pairwise2
    PDBParser = _PDBParser
    AA3_TO_1 = {k.upper(): v for k, v in protein_letters_3to1.items()}
    AA3_TO_1["MSE"] = "M"


PDB_ID_RE = re.compile(r"(?<![0-9A-Za-z])([0-9][0-9A-Za-z]{3})(?![0-9A-Za-z])")


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _norm_frac(x: Optional[float]) -> Optional[float]:
    if x is None:
        return None
    x = float(x)
    if x > 1.0 and x <= 100.0:
        return x / 100.0
    return x


def _first_present(row: dict, keys: Sequence[str]) -> Optional[str]:
    for k in keys:
        if k in row and row[k] is not None:
            v = str(row[k]).strip()
            if v and v.lower() != "nan":
                return v
    return None


def _to_float(v: Optional[str]) -> Optional[float]:
    if v is None:
        return None
    try:
        return float(str(v).strip())
    except Exception:
        return None


def normalize_pdb_id(x: Optional[str]) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if not s or s.lower() == "nan":
        return None
    # accept path-like inputs
    base = os.path.basename(s)
    m = re.match(r"^([0-9][0-9A-Za-z]{3})", base)
    if m:
        return m.group(1).lower()
    m = PDB_ID_RE.search(s)
    return m.group(1).lower() if m else None


def extract_pdb_ids_from_text(text: str) -> Set[str]:
    return {m.group(1).lower() for m in PDB_ID_RE.finditer(text)}


def read_csv_rows(path: str) -> List[dict]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: List[dict], fieldnames: Optional[List[str]] = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            if fieldnames:
                csv.DictWriter(f, fieldnames=fieldnames).writeheader()
        return
    keys = fieldnames or sorted({k for r in rows for k in r.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ---------------------------------------------------------------------------
# CrossDocked leakage references
# ---------------------------------------------------------------------------

def load_crossdocked_pdb_ids_from_csv(csv_path: str) -> Set[str]:
    ids: Set[str] = set()
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            blob = " ".join(str(v) for v in row.values() if v is not None)
            ids |= extract_pdb_ids_from_text(blob)
    return ids


def load_crossdocked_pdb_ids_from_zip(zip_path: str, inner_csv: str) -> Set[str]:
    ids: Set[str] = set()
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(inner_csv) as f:
            text = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
            reader = csv.DictReader(text)
            for row in reader:
                blob = " ".join(str(v) for v in row.values() if v is not None)
                ids |= extract_pdb_ids_from_text(blob)
    return ids


def load_id_list(path: Optional[str]) -> Set[str]:
    if not path:
        return set()
    out: Set[str] = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            pid = normalize_pdb_id(line.split()[0])
            if pid:
                out.add(pid)
    return out


def load_smiles_list(path: Optional[str]) -> List[str]:
    if not path:
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            # allow "smiles id" or plain smiles
            out.append(s.split()[0])
    return out


def mol_from_path(path: str) -> Optional[Chem.Mol]:
    if not path or not os.path.exists(path):
        return None
    p = path.lower()
    tmp = None
    try:
        if p.endswith(".gz"):
            fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(p[:-3])[1] or ".sdf")
            os.close(fd)
            with gzip.open(path, "rb") as fin, open(tmp, "wb") as fout:
                fout.write(fin.read())
            path = tmp
            p = path.lower()

        if p.endswith(".sdf"):
            for m in Chem.SDMolSupplier(path, removeHs=True, sanitize=True):
                if m is not None:
                    return m
            return None
        if p.endswith(".mol2"):
            return Chem.MolFromMol2File(path, removeHs=True, sanitize=True)
        if p.endswith(".pdb"):
            return Chem.MolFromPDBFile(path, removeHs=True, sanitize=True)
        if p.endswith(".smi") or p.endswith(".smiles"):
            with open(path, "r", encoding="utf-8") as f:
                smi = f.readline().strip().split()[0]
            return Chem.MolFromSmiles(smi)
        # fallback
        m = Chem.MolFromSmiles(path)
        return m
    except Exception:
        return None
    finally:
        if tmp and os.path.exists(tmp):
            try:
                os.remove(tmp)
            except Exception:
                pass


def morgan_fp(mol: Chem.Mol, radius: int = 2, nbits: int = 2048):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)


def build_crossdocked_fps(
    smiles_list: Sequence[str],
    ligand_paths: Sequence[str],
    radius: int,
    nbits: int,
) -> List:
    fps = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fps.append(morgan_fp(mol, radius, nbits))
    for lp in ligand_paths:
        mol = mol_from_path(lp)
        if mol is not None:
            fps.append(morgan_fp(mol, radius, nbits))
    return fps


def max_tanimoto(fp, ref_fps: Sequence) -> float:
    if not ref_fps:
        return 0.0
    sims = DataStructs.BulkTanimotoSimilarity(fp, list(ref_fps))
    return float(max(sims)) if sims else 0.0


# ---------------------------------------------------------------------------
# Structure metrics
# ---------------------------------------------------------------------------

def parse_resolution_from_pdb(pdb_path: str) -> Optional[float]:
    """Best-effort resolution from PDB header."""
    try:
        with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                if i > 400:
                    break
                if line.startswith("REMARK   2 RESOLUTION."):
                    m = re.search(r"RESOLUTION\.\s+([0-9.]+)", line)
                    if m:
                        return float(m.group(1))
                if line.startswith("REMARK") and "RESOLUTION" in line.upper():
                    m = re.search(r"([0-9]+\.[0-9]+)\s*ANGSTROMS?", line.upper())
                    if m:
                        return float(m.group(1))
    except Exception:
        return None
    return None


def _ca_coords_and_seq(pdb_path: str) -> Tuple[np.ndarray, str, List[Tuple[str, int]]]:
    _ensure_biopython()
    parser = PDBParser(QUIET=True)
    st = parser.get_structure("x", pdb_path)
    model = list(st.get_models())[0]
    coords = []
    seq = []
    keys = []
    for chain in model:
        for res in chain:
            het, resseq, icode = res.id
            if het.strip():
                continue
            name = res.get_resname().upper()
            if name not in AA3_TO_1:
                continue
            if "CA" not in res:
                continue
            coords.append(res["CA"].get_coord())
            seq.append(AA3_TO_1[name])
            keys.append((chain.id, int(resseq)))
    if not coords:
        return np.zeros((0, 3), float), "", []
    return np.asarray(coords, float), "".join(seq), keys


def pairwise_identity_coverage(seq_a: str, seq_b: str) -> Tuple[float, float]:
    _ensure_biopython()
    if not seq_a or not seq_b:
        return 0.0, 0.0
    alns = pairwise2.align.globalxx(seq_a, seq_b, one_alignment_only=True)
    if not alns:
        return 0.0, 0.0
    a, b, score, begin, end = alns[0]
    matches = sum(1 for x, y in zip(a, b) if x == y and x != "-")
    aligned = sum(1 for x, y in zip(a, b) if x != "-" and y != "-")
    denom_id = max(1, min(len(seq_a), len(seq_b)))
    denom_cov = max(1, max(len(seq_a), len(seq_b)))
    identity = matches / denom_id
    coverage = aligned / denom_cov
    return float(identity), float(coverage)


def aligned_ca_rmsd_and_tm(
    coords_a: np.ndarray,
    seq_a: str,
    coords_b: np.ndarray,
    seq_b: str,
) -> Tuple[Optional[float], Optional[float]]:
    """Map residues by global sequence alignment, then Kabsch RMSD + approximate TM-score."""
    _ensure_biopython()
    if len(coords_a) == 0 or len(coords_b) == 0 or not seq_a or not seq_b:
        return None, None
    alns = pairwise2.align.globalxx(seq_a, seq_b, one_alignment_only=True)
    if not alns:
        return None, None
    a, b, *_ = alns[0]
    ia = ib = 0
    pa, pb = [], []
    for x, y in zip(a, b):
        if x != "-" and y != "-":
            pa.append(coords_a[ia])
            pb.append(coords_b[ib])
        if x != "-":
            ia += 1
        if y != "-":
            ib += 1
    if len(pa) < 3:
        return None, None
    P = np.asarray(pa, float)
    Q = np.asarray(pb, float)
    Pc = P - P.mean(0, keepdims=True)
    Qc = Q - Q.mean(0, keepdims=True)
    C = Pc.T @ Qc
    V, S, Wt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(V @ Wt))
    R = V @ np.diag([1.0, 1.0, d]) @ Wt
    P_aln = Pc @ R
    diff = P_aln - Qc
    rmsd = float(np.sqrt((diff ** 2).sum() / P.shape[0]))

    # Approximate TM-score on the aligned residue set (Zhang & Skolnick).
    Ltar = max(len(seq_a), len(seq_b))
    d0 = 1.24 * max(Ltar - 15, 0) ** (1.0 / 3.0) - 1.8
    d0 = max(d0, 0.5)
    dist = np.sqrt((diff ** 2).sum(axis=1))
    tm = float((1.0 / Ltar) * np.sum(1.0 / (1.0 + (dist / d0) ** 2)))
    return rmsd, tm


def run_tmalign(apo_path: str, holo_path: str, tmalign_bin: str) -> Optional[float]:
    """Parse TM-score from TMalign stdout (normalized by length of chain 2 if available)."""
    try:
        proc = subprocess.run(
            [tmalign_bin, apo_path, holo_path],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return None
    text = proc.stdout + "\n" + proc.stderr
    scores = []
    for line in text.splitlines():
        if "TM-score=" in line:
            m = re.search(r"TM-score=\s*([0-9.]+)", line)
            if m:
                scores.append(float(m.group(1)))
    return max(scores) if scores else None


def compute_pair_metrics(
    apo_path: Optional[str],
    holo_path: Optional[str],
    tmalign_bin: Optional[str],
) -> Dict[str, Optional[float]]:
    out = {
        "seq_identity": None,
        "seq_coverage": None,
        "tm_score": None,
        "backbone_rmsd": None,
        "apo_resolution": None,
    }
    if apo_path and os.path.exists(apo_path):
        out["apo_resolution"] = parse_resolution_from_pdb(apo_path)
    if not (apo_path and holo_path and os.path.exists(apo_path) and os.path.exists(holo_path)):
        return out

    ca_a, seq_a, _ = _ca_coords_and_seq(apo_path)
    ca_b, seq_b, _ = _ca_coords_and_seq(holo_path)
    ident, cov = pairwise_identity_coverage(seq_a, seq_b)
    out["seq_identity"] = ident
    out["seq_coverage"] = cov
    rmsd, tm_approx = aligned_ca_rmsd_and_tm(ca_a, seq_a, ca_b, seq_b)
    out["backbone_rmsd"] = rmsd

    tm = None
    if tmalign_bin:
        tm = run_tmalign(apo_path, holo_path, tmalign_bin)
    out["tm_score"] = tm if tm is not None else tm_approx
    return out


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------

@dataclass
class Thresholds:
    min_seq_identity: float = 0.80
    min_seq_coverage: float = 0.80
    min_tm_score: float = 0.50
    max_apo_resolution: float = 3.0
    max_backbone_rmsd: float = 15.0
    max_ligand_tanimoto: float = 0.50
    max_ligand_mw: float = 1000.0
    require_metrics: bool = False  # if True, missing metric => reject


@dataclass
class FilterStats:
    total: int = 0
    kept: int = 0
    reasons: Counter = field(default_factory=Counter)


def evaluate_row(
    row: dict,
    thr: Thresholds,
    crossdocked_pdbs: Set[str],
    ref_fps: Sequence,
    fp_radius: int,
    fp_nbits: int,
    tmalign_bin: Optional[str],
    compute_missing: bool,
) -> Tuple[bool, str, dict]:
    """Return (keep, reason, enriched_row)."""
    enriched = dict(row)

    apo_id = normalize_pdb_id(
        _first_present(row, ["apo_pdb", "apo_pdb_id", "apo", "apo_id"])
    )
    holo_id = normalize_pdb_id(
        _first_present(row, ["holo_pdb", "holo_pdb_id", "holo", "holo_id", "pdb", "pdb_id"])
    )
    apo_path = _first_present(row, ["apo_pdb_path", "apo_path", "apo_protein", "apo_receptor"])
    holo_path = _first_present(
        row, ["holo_pdb_path", "holo_path", "holo_protein", "holo_receptor", "protein_pdb"]
    )
    lig_path = _first_present(
        row, ["ligand_path", "ligand", "ligand_sdf", "ligand_mol2", "ref_ligand", "mol_path"]
    )
    lig_smi = _first_present(row, ["smiles", "ligand_smiles", "canonical_smiles"])

    enriched["apo_pdb_norm"] = apo_id or ""
    enriched["holo_pdb_norm"] = holo_id or ""

    # Precomputed metrics (prefer CSV values).
    metrics = {
        "seq_identity": _norm_frac(_to_float(_first_present(row, ["seq_identity", "identity", "seqid"]))),
        "seq_coverage": _norm_frac(_to_float(_first_present(row, ["seq_coverage", "coverage", "seqcov"]))),
        "tm_score": _to_float(_first_present(row, ["tm_score", "tmscore", "tm"])),
        "apo_resolution": _to_float(_first_present(row, ["apo_resolution", "resolution", "reso"])),
        "backbone_rmsd": _to_float(_first_present(row, ["backbone_rmsd", "ca_rmsd", "rmsd", "bb_rmsd"])),
    }

    if compute_missing and (apo_path or holo_path):
        need = any(metrics[k] is None for k in metrics)
        if need:
            computed = compute_pair_metrics(apo_path, holo_path, tmalign_bin)
            for k, v in computed.items():
                if metrics[k] is None and v is not None:
                    metrics[k] = v

    for k, v in metrics.items():
        enriched[k] = "" if v is None else f"{v:.6f}"

    # ---- Leakage: PDB overlap with CrossDocked ----
    if apo_id and apo_id in crossdocked_pdbs:
        return False, "pdb_overlap_apo", enriched
    if holo_id and holo_id in crossdocked_pdbs:
        return False, "pdb_overlap_holo", enriched

    # ---- Structural correspondence ----
    def _check(name: str, val: Optional[float], op: str, bound: float) -> Optional[str]:
        if val is None:
            return "missing_metric_%s" % name if thr.require_metrics else None
        if op == ">=" and val < bound:
            return "fail_%s" % name
        if op == "<=" and val > bound:
            return "fail_%s" % name
        return None

    for name, val, op, bound in [
        ("seq_identity", metrics["seq_identity"], ">=", thr.min_seq_identity),
        ("seq_coverage", metrics["seq_coverage"], ">=", thr.min_seq_coverage),
        ("tm_score", metrics["tm_score"], ">=", thr.min_tm_score),
        ("apo_resolution", metrics["apo_resolution"], "<=", thr.max_apo_resolution),
        ("backbone_rmsd", metrics["backbone_rmsd"], "<=", thr.max_backbone_rmsd),
    ]:
        reason = _check(name, val, op, bound)
        if reason:
            return False, reason, enriched

    # ---- Ligand chemical validity + MW + CrossDocked Tanimoto ----
    mol = None
    if lig_path:
        mol = mol_from_path(lig_path)
    if mol is None and lig_smi:
        mol = Chem.MolFromSmiles(lig_smi)
    if mol is None:
        if thr.require_metrics:
            return False, "missing_ligand", enriched
        # if ligand not required / unavailable, skip ligand filters
        return True, "kept", enriched

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return False, "invalid_ligand", enriched

    mw = float(Descriptors.MolWt(mol))
    enriched["ligand_mw"] = f"{mw:.3f}"
    if mw > thr.max_ligand_mw:
        return False, "fail_ligand_mw", enriched

    if ref_fps:
        fp = morgan_fp(mol, fp_radius, fp_nbits)
        tan = max_tanimoto(fp, ref_fps)
        enriched["max_tanimoto_vs_crossdocked"] = f"{tan:.6f}"
        if tan >= thr.max_ligand_tanimoto:
            return False, "ligand_tanimoto_overlap", enriched
    else:
        enriched["max_tanimoto_vs_crossdocked"] = ""

    return True, "kept", enriched


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="MTMGen-style APObind filtering (approximate reconstructed thresholds)."
    )
    p.add_argument("--apobind-csv", required=True, help="Input APObind pair table CSV")
    p.add_argument("--out-dir", required=True, help="Output directory")

    # CrossDocked references
    p.add_argument("--crossdocked-csv", default=None, help="MTMGen data.filtered.csv")
    p.add_argument(
        "--mtmgen-zip",
        default=None,
        help="Optional MTMGen.zip; used with --mtmgen-zip-csv",
    )
    p.add_argument(
        "--mtmgen-zip-csv",
        default="MTMGen/PART/data.filtered.csv",
        help="Inner CSV path inside MTMGen.zip",
    )
    p.add_argument("--crossdocked-pdb-list", default=None, help="One PDB id per line")
    p.add_argument(
        "--crossdocked-smiles-list",
        default=None,
        help="One SMILES per line for ligand leakage check",
    )
    p.add_argument(
        "--crossdocked-ligand-list",
        default=None,
        help="Text file with ligand file paths (sdf/mol2) for fingerprint refs",
    )

    # Thresholds
    p.add_argument("--min-seq-identity", type=float, default=0.80)
    p.add_argument("--min-seq-coverage", type=float, default=0.80)
    p.add_argument("--min-tm-score", type=float, default=0.50)
    p.add_argument("--max-apo-resolution", type=float, default=3.0)
    p.add_argument("--max-backbone-rmsd", type=float, default=15.0)
    p.add_argument("--max-ligand-tanimoto", type=float, default=0.50)
    p.add_argument("--max-ligand-mw", type=float, default=1000.0)
    p.add_argument(
        "--require-metrics",
        action="store_true",
        help="Reject pairs with missing structural/ligand metrics instead of skipping that check",
    )

    # Computation
    p.add_argument(
        "--compute-missing-metrics",
        action="store_true",
        help="If CSV lacks identity/TM/RMSD/resolution, compute from apo/holo PDB paths",
    )
    p.add_argument(
        "--tmalign-bin",
        default=None,
        help="Optional TMalign binary. If absent, uses approximate TM-score from CA alignment",
    )
    p.add_argument("--morgan-radius", type=int, default=2)
    p.add_argument("--morgan-nbits", type=int, default=2048)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    thr = Thresholds(
        min_seq_identity=args.min_seq_identity,
        min_seq_coverage=args.min_seq_coverage,
        min_tm_score=args.min_tm_score,
        max_apo_resolution=args.max_apo_resolution,
        max_backbone_rmsd=args.max_backbone_rmsd,
        max_ligand_tanimoto=args.max_ligand_tanimoto,
        max_ligand_mw=args.max_ligand_mw,
        require_metrics=args.require_metrics,
    )

    # Collect CrossDocked PDB ids
    cd_pdbs: Set[str] = set()
    if args.crossdocked_csv:
        print("[info] loading CrossDocked PDB ids from", args.crossdocked_csv)
        cd_pdbs |= load_crossdocked_pdb_ids_from_csv(args.crossdocked_csv)
    if args.mtmgen_zip:
        print("[info] loading CrossDocked PDB ids from zip", args.mtmgen_zip, args.mtmgen_zip_csv)
        cd_pdbs |= load_crossdocked_pdb_ids_from_zip(args.mtmgen_zip, args.mtmgen_zip_csv)
    cd_pdbs |= load_id_list(args.crossdocked_pdb_list)
    print("[info] CrossDocked PDB id count:", len(cd_pdbs))
    write_csv(
        str(out_dir / "crossdocked_pdb_ids.csv"),
        [{"pdb_id": x} for x in sorted(cd_pdbs)],
        fieldnames=["pdb_id"],
    )

    # Ligand fingerprint references
    lig_paths = []
    if args.crossdocked_ligand_list:
        with open(args.crossdocked_ligand_list, "r", encoding="utf-8") as f:
            lig_paths = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    smiles = load_smiles_list(args.crossdocked_smiles_list)
    print("[info] building CrossDocked ligand fingerprints: smiles=%d files=%d" % (len(smiles), len(lig_paths)))
    ref_fps = build_crossdocked_fps(smiles, lig_paths, args.morgan_radius, args.morgan_nbits)
    print("[info] reference fingerprint count:", len(ref_fps))

    rows = read_csv_rows(args.apobind_csv)
    stats = FilterStats(total=len(rows))
    kept_rows: List[dict] = []
    rejected_rows: List[dict] = []

    for row in rows:
        keep, reason, enriched = evaluate_row(
            row=row,
            thr=thr,
            crossdocked_pdbs=cd_pdbs,
            ref_fps=ref_fps,
            fp_radius=args.morgan_radius,
            fp_nbits=args.morgan_nbits,
            tmalign_bin=args.tmalign_bin,
            compute_missing=args.compute_missing_metrics,
        )
        enriched["filter_reason"] = reason
        if keep:
            stats.kept += 1
            kept_rows.append(enriched)
        else:
            stats.reasons[reason] += 1
            rejected_rows.append(enriched)

    write_csv(str(out_dir / "apobind_kept.csv"), kept_rows)
    write_csv(str(out_dir / "apobind_rejected.csv"), rejected_rows)

    summary = {
        "total": stats.total,
        "kept": stats.kept,
        "rejected": stats.total - stats.kept,
        **{"reason_%s" % k: v for k, v in stats.reasons.most_common()},
        **{"thr_%s" % k: v for k, v in asdict(thr).items()},
        "crossdocked_pdb_ids": len(cd_pdbs),
        "crossdocked_ligand_fps": len(ref_fps),
        "note": (
            "Thresholds are reconstructed defaults; MTMGen did not publish exact cutoffs. "
            "Tune CLI flags to match your desired protocol."
        ),
    }
    write_csv(str(out_dir / "filter_summary.csv"), [summary])

    print("[done] total=%d kept=%d rejected=%d" % (stats.total, stats.kept, stats.total - stats.kept))
    if stats.reasons:
        print("[done] reject reasons:")
        for k, v in stats.reasons.most_common():
            print("  %s: %d" % (k, v))
    print("[done] outputs in", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
