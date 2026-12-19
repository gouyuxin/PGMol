#!/usr/bin/env python3
"""Dock Apo2Mol official-test crystal ligands on holo/apo pocket10.

Same protocol as generated-mol eval: Vina score_only / minimize / dock,
exhaustiveness=16, 20 workers. ~478 pockets × 2 proteins.

  conda activate paflow
  export PATH="/home/gouyuxin/anaconda3/envs/paflow/bin:$PATH"
  export PYTHONPATH="/home/gouyuxin/PAFlow_bond10:$PYTHONPATH"
  python apo2mol_settings/scripts/dock_ref_ligands_test.py --n_workers 20
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import tempfile
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BOND10 = "/home/gouyuxin/PAFlow_bond10"
DATA = "/home/gouyuxin/Apo2Mol/apo2mol_dataset/data_folder"
HOLO_SAMPLE = os.path.join(ROOT, "results/mode_paflow_apo2mol_holo_183400_n20")
OUT_DEFAULT = os.path.join(HOLO_SAMPLE, "eval_results", "ref_ligand_vina.pkl")

if BOND10 not in sys.path:
    sys.path.insert(0, BOND10)


def collect_jobs(sample_path: str):
    jobs = []
    pkls = sorted(
        glob(os.path.join(sample_path, "vina*.pkl")),
        key=lambda p: int(os.path.basename(p)[4:-4]),
    )
    seen = set()
    for p in pkls:
        idx = int(os.path.basename(p)[4:-4])
        recs = pickle.load(open(p, "rb"))
        if not recs:
            pt = os.path.join(sample_path, "result_%d.pt" % idx)
            if not os.path.isfile(pt):
                continue
            import torch

            lig = torch.load(pt, map_location="cpu")["data"].ligand_filename
        else:
            lig = recs[0]["ligand_filename"]
        if lig in seen:
            continue
        seen.add(lig)
        d = os.path.dirname(lig)
        for mode, base in (("holo", "receptor_holo_pocket10.pdb"), ("apo", "receptor_apo_pocket10.pdb")):
            jobs.append(
                {
                    "pocket_idx": idx,
                    "pocket_type": mode,
                    "ligand_filename": lig,
                    "ligand_sdf": os.path.join(DATA, lig),
                    "protein_pdb": os.path.join(DATA, d, base),
                }
            )
    return jobs


def _run_one(job: dict) -> dict:
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    from utils.evaluation.docking_vina import VinaDockingTask

    out = dict(job)
    out["vina"] = {}
    out["error"] = None
    if not os.path.isfile(job["ligand_sdf"]):
        out["error"] = "missing ligand %s" % job["ligand_sdf"]
        return out
    if not os.path.isfile(job["protein_pdb"]):
        out["error"] = "missing protein %s" % job["protein_pdb"]
        return out
    lig = next(iter(Chem.SDMolSupplier(job["ligand_sdf"], sanitize=True)), None)
    if lig is None:
        lig = next(iter(Chem.SDMolSupplier(job["ligand_sdf"], sanitize=False)), None)
        if lig is None:
            out["error"] = "failed to read sdf"
            return out
        try:
            Chem.SanitizeMol(lig)
        except Exception:
            pass
    tmp = tempfile.mkdtemp(prefix="refvina_")
    try:
        task = VinaDockingTask(job["protein_pdb"], lig, tmp_dir=tmp)
        for mode in ("score_only", "minimize", "dock"):
            rec = task.run(mode=mode, exhaustiveness=job["exhaustiveness"], cpu=1)
            out["vina"][mode] = float(rec[0]["affinity"])
    except Exception:
        out["error"] = traceback.format_exc(limit=3)
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample_path", default=HOLO_SAMPLE)
    p.add_argument("--out", default=OUT_DEFAULT)
    p.add_argument("--n_workers", type=int, default=20)
    p.add_argument("--exhaustiveness", type=int, default=16)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    jobs = collect_jobs(args.sample_path)
    for j in jobs:
        j["exhaustiveness"] = args.exhaustiveness
    done = {}
    if args.resume and os.path.isfile(args.out):
        prev = pickle.load(open(args.out, "rb"))
        for r in prev.get("rows", []):
            done[(r["pocket_idx"], r["pocket_type"])] = r
        print("resume %d rows" % len(done), flush=True)
    pending = [j for j in jobs if (j["pocket_idx"], j["pocket_type"]) not in done]
    print("jobs=%d pending=%d workers=%d out=%s" % (
        len(jobs), len(pending), args.n_workers, args.out), flush=True)
    rows = list(done.values())
    n_ok = n_fail = 0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.n_workers) as ex:
            futs = [ex.submit(_run_one, j) for j in pending]
            for i, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                rows.append(rec)
                if rec.get("error") or not rec.get("vina"):
                    n_fail += 1
                else:
                    n_ok += 1
                if i % 20 == 0 or i == len(futs):
                    pickle.dump({"rows": rows}, open(args.out, "wb"))
                    print("[%d/%d] ok=%d fail=%d last=p%s %s vina=%s err=%s" % (
                        i, len(futs), n_ok, n_fail,
                        rec.get("pocket_idx"), rec.get("pocket_type"),
                        rec.get("vina"), (rec.get("error") or "")[:80],
                    ), flush=True)
    pickle.dump({"rows": rows}, open(args.out, "wb"))
    print("saved %s n=%d" % (args.out, len(rows)), flush=True)


if __name__ == "__main__":
    main()
