"""PoseBusters dock checks for PAFlow generated poses.

One dock run per molecule. The CSV keeps every test, and the summary reports
two rates from the same table:

- mol_pass: intramolecular tests only (no protein)
- pb_valid: every dock test, including the protein

Each molecule has a hard wall-clock timeout (default 10s). Timed-out or crashed
checks are written as all-False (pb_valid=False), not left pending.
"""

import argparse
import multiprocessing as mp
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob

import numpy as np
import pandas as pd
import torch
import posebusters
import yaml
from posebusters import PoseBusters

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Column names after PoseBusters lowercases and replaces spaces.
PROTEIN_COLS = [
    "mol_cond_loaded",
    "protein-ligand_maximum_distance",
    "minimum_distance_to_protein",
    "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors",
    "minimum_distance_to_waters",
    "volume_overlap_with_protein",
    "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors",
    "volume_overlap_with_waters",
]
MOL_TEST_COLS = [
    "mol_pred_loaded",
    "sanitization",
    "inchi_convertible",
    "all_atoms_connected",
    "no_radicals",
    "bond_lengths",
    "bond_angles",
    "internal_steric_clash",
    "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness",
    "double_bond_flatness",
    "internal_energy",
]
TEST_COLS = MOL_TEST_COLS + PROTEIN_COLS
META_COLS = ["file", "molecule", "position", "pocket_idx", "sample_idx", "mol_pass", "pb_valid"]
DEFAULT_TIMEOUT_SEC = 10.0


def _is_true(value):
    if value is True or value is np.True_:
        return True
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return False


def _numeric_idx(path, prefix, suffix):
    name = os.path.basename(path)
    return int(name[len(prefix):-len(suffix)])


def collect_pairs(sample_path, protein_root):
    rows = []
    missing = []
    pts = glob(os.path.join(sample_path, "result_*.pt"))
    pts = sorted(pts, key=lambda p: _numeric_idx(p, "result_", ".pt"))
    for pt in pts:
        pocket_idx = _numeric_idx(pt, "result_", ".pt")
        data = torch.load(pt, map_location="cpu")["data"]
        ligand = data.ligand_filename
        protein = os.path.join(
            protein_root,
            os.path.dirname(ligand),
            os.path.basename(ligand)[:10] + ".pdb",
        )
        if not os.path.isfile(protein):
            missing.append((pocket_idx, protein))
        sdf_dir = os.path.join(sample_path, "eval_results", f"sdf_{pocket_idx}")
        sdfs = sorted(
            glob(os.path.join(sdf_dir, "res_*.sdf")),
            key=lambda p: _numeric_idx(p, "res_", ".sdf"),
        )
        use_res_name = True
        if not sdfs:
            sdf_dir = os.path.join(sample_path, f"sdf_{pocket_idx}")
            sdfs = sorted(glob(os.path.join(sdf_dir, "*.sdf")))
            use_res_name = False
        for sdf in sdfs:
            name = os.path.basename(sdf)
            if use_res_name:
                sample_idx = _numeric_idx(sdf, "res_", ".sdf")
            else:
                sample_idx = int(os.path.splitext(name)[0])
            rows.append({
                "mol_pred": os.path.abspath(sdf),
                "mol_cond": os.path.abspath(protein),
                "pocket_idx": pocket_idx,
                "sample_idx": sample_idx,
            })
    return pd.DataFrame(rows), missing


def annotate(df, pairs):
    out = df.reset_index()
    out = out.merge(
        pairs[["mol_pred", "pocket_idx", "sample_idx"]],
        left_on="file",
        right_on="mol_pred",
        how="left",
    )
    out = out.drop(columns=["mol_pred"])
    test_cols = [c for c in out.columns if c not in META_COLS]
    mol_cols = [c for c in test_cols if c not in PROTEIN_COLS]
    protein_cols = [c for c in test_cols if c in PROTEIN_COLS]
    unknown = [c for c in PROTEIN_COLS if c not in test_cols]
    if unknown:
        raise RuntimeError(f"PoseBusters output is missing protein columns: {unknown}")
    out["mol_pass"] = out[mol_cols].apply(lambda row: all(_is_true(v) for v in row), axis=1)
    out["pb_valid"] = out[test_cols].apply(lambda row: all(_is_true(v) for v in row), axis=1)
    ordered = ["file", "pocket_idx", "sample_idx", "mol_pass", "pb_valid"] + test_cols
    return out[ordered], mol_cols, protein_cols


def load_done(path):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return set()
    done = pd.read_csv(path, usecols=["file"])
    return set(done["file"].astype(str))


_WORKER_PB = None
_WORKER_TIMEOUT = DEFAULT_TIMEOUT_SEC


def dock_config():
    """Dock checks. Conformer sampling uses one thread so worker progress stays visible."""
    yml = os.path.join(os.path.dirname(posebusters.__file__), "config", "dock.yml")
    with open(yml, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    for module in config["modules"]:
        if module.get("function") == "energy_ratio":
            module.setdefault("parameters", {})["num_threads"] = 1
    return config


def _init_worker(config, timeout_sec):
    global _WORKER_PB, _WORKER_TIMEOUT
    _WORKER_PB = PoseBusters(config=config, max_workers=0)
    _WORKER_TIMEOUT = float(timeout_sec)


def _bust_table_to_path(mol_pred, mol_cond, out_path):
    """Child process entry: run PoseBusters and pickle the result table to disk."""
    pb = PoseBusters(config=dock_config(), max_workers=0)
    table = pd.DataFrame([{"mol_pred": mol_pred, "mol_cond": mol_cond}])
    try:
        raw = pb.bust_table(table)
        raw.to_pickle(out_path)
    except Exception as exc:
        with open(out_path + ".err", "w", encoding="utf-8") as handle:
            handle.write(f"{type(exc).__name__}: {exc}")


def false_row(mol_pred, pocket_idx, sample_idx):
    """All tests False → mol_pass/pb_valid False (timeout / crash fallback)."""
    row = {
        "file": mol_pred,
        "pocket_idx": int(pocket_idx),
        "sample_idx": int(sample_idx),
        "mol_pass": False,
        "pb_valid": False,
    }
    for col in TEST_COLS:
        row[col] = False
    return pd.DataFrame([row])


def _bust_one(mol_pred, mol_cond, pocket_idx, sample_idx):
    """Hard-kill PoseBusters if it exceeds timeout; caller then records False."""
    timeout = float(_WORKER_TIMEOUT)
    fd, tmp_path = tempfile.mkstemp(prefix="pb_", suffix=".pkl")
    os.close(fd)
    err_path = tmp_path + ".err"
    for path in (tmp_path, err_path):
        if os.path.isfile(path):
            os.remove(path)
    proc = mp.Process(
        target=_bust_table_to_path,
        args=(mol_pred, mol_cond, tmp_path),
    )
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(1.0)
        if proc.is_alive():
            proc.kill()
            proc.join(1.0)
        for path in (tmp_path, err_path):
            if os.path.isfile(path):
                os.remove(path)
        return false_row(mol_pred, pocket_idx, sample_idx), f"TIMEOUT>{timeout:.0f}s"

    if os.path.isfile(err_path):
        with open(err_path, encoding="utf-8") as handle:
            error = handle.read().strip() or "unknown_error"
        for path in (tmp_path, err_path):
            if os.path.isfile(path):
                os.remove(path)
        return false_row(mol_pred, pocket_idx, sample_idx), error

    if not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) == 0:
        for path in (tmp_path, err_path):
            if os.path.isfile(path):
                os.remove(path)
        return false_row(mol_pred, pocket_idx, sample_idx), "empty_result"

    try:
        raw = pd.read_pickle(tmp_path)
    except Exception as exc:
        for path in (tmp_path, err_path):
            if os.path.isfile(path):
                os.remove(path)
        return false_row(mol_pred, pocket_idx, sample_idx), f"{type(exc).__name__}: {exc}"
    finally:
        for path in (tmp_path, err_path):
            if os.path.isfile(path):
                os.remove(path)

    if raw is None or raw.empty:
        return false_row(mol_pred, pocket_idx, sample_idx), "empty_result"
    return raw, None


def summarize(df, mol_cols, protein_cols, out_path):
    n = len(df)
    mol_n = int(df["mol_pass"].sum())
    pb_n = int(df["pb_valid"].sum())
    lines = [
        f"molecules: {n}",
        f"mol_pass (no protein): {mol_n} / {n} = {mol_n / n:.4f}",
        f"pb_valid (with protein): {pb_n} / {n} = {pb_n / n:.4f}",
        "",
        "per-test pass rate:",
    ]
    for col in mol_cols + protein_cols:
        passed = int(df[col].map(_is_true).sum())
        lines.append(f"  {col}: {passed} / {n} = {passed / n:.4f}")
    text = "\n".join(lines)
    summary_path = os.path.splitext(out_path)[0] + "_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text, flush=True)
    print(f"csv: {out_path}", flush=True)
    print(f"summary: {summary_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run PoseBusters dock on PAFlow SDF results")
    parser.add_argument("--sample_path", type=str, required=True)
    parser.add_argument(
        "--protein_root", type=str, default="/home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0",
    )
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--chunk_size", type=int, default=100)
    parser.add_argument("--limit", type=int, default=0, help="only the first N molecules, 0 means all")
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SEC,
        help="per-molecule wall-clock seconds; timeout → all tests False (pb_valid=False)",
    )
    parser.add_argument(
        "--pockets", type=str, default="",
        help="comma-separated pocket indices from result_N.pt, e.g. 0 or 0,1,5",
    )
    args = parser.parse_args()

    sample_path = os.path.abspath(args.sample_path)
    out_path = args.out or os.path.join(sample_path, "posebusters_dock.csv")
    pairs, missing = collect_pairs(sample_path, args.protein_root)
    if args.pockets.strip():
        wanted = {int(part) for part in args.pockets.split(",") if part.strip() != ""}
        pairs = pairs[pairs["pocket_idx"].isin(wanted)].reset_index(drop=True)
        missing = [(idx, path) for idx, path in missing if idx in wanted]
        print(f"pockets: {sorted(wanted)}", flush=True)
    if pairs.empty:
        raise SystemExit(f"no SDF files under {sample_path}/eval_results or sdf_*")
    if missing:
        shown = "\n".join(f"  pocket {idx}: {path}" for idx, path in missing[:10])
        raise SystemExit(f"{len(missing)} proteins are missing:\n{shown}")
    if args.limit > 0:
        pairs = pairs.iloc[:args.limit].copy()

    done = load_done(out_path)
    pending = pairs[~pairs["mol_pred"].isin(done)].reset_index(drop=True)
    print(
        f"molecules: {len(pairs)}  done: {len(pairs) - len(pending)}  pending: {len(pending)}",
        flush=True,
    )
    print(
        f"workers: {args.workers}  timeout: {args.timeout:g}s  out: {out_path}",
        flush=True,
    )
    print("one line per finished molecule; timeout/crash → pb_valid=False", flush=True)

    started = time.time()
    finished = 0
    n_timeout = 0
    config = dock_config()
    # spawn context so nested Process inside pool workers can be killed cleanly
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(config, args.timeout),
    ) as pool:
        futures = {
            pool.submit(
                _bust_one, row.mol_pred, row.mol_cond, row.pocket_idx, row.sample_idx,
            ): row
            for row in pending.itertuples(index=False)
        }
        for future in as_completed(futures):
            row = futures[future]
            raw, error = future.result()
            finished += 1
            elapsed = time.time() - started
            left = (len(pending) - finished) / (finished / elapsed) if finished else 0
            timed_out = bool(error and str(error).startswith("TIMEOUT"))
            if timed_out:
                n_timeout += 1
            if error or raw is None or (hasattr(raw, "empty") and raw.empty):
                annotated = false_row(row.mol_pred, row.pocket_idx, row.sample_idx)
                tag = "TIMEOUT" if timed_out else f"FAIL:{error}"
            else:
                meta = pd.DataFrame([{
                    "mol_pred": row.mol_pred,
                    "pocket_idx": row.pocket_idx,
                    "sample_idx": row.sample_idx,
                }])
                annotated, _, _ = annotate(raw, meta)
                tag = None
            write_header = not os.path.isfile(out_path) or os.path.getsize(out_path) == 0
            annotated.to_csv(out_path, mode="a", header=write_header, index=False)
            record = annotated.iloc[0]
            extra = f"  {tag}" if tag else ""
            print(
                f"{finished}/{len(pending)}  pocket {int(record.pocket_idx)} "
                f"sample {int(record.sample_idx)}  "
                f"mol_pass {int(bool(record.mol_pass))}  pb_valid {int(bool(record.pb_valid))}  "
                f"eta {left / 60:.1f} min{extra}",
                flush=True,
            )

    print(f"timeouts: {n_timeout}/{len(pending)}", flush=True)
    if not os.path.isfile(out_path):
        raise SystemExit("PoseBusters produced no rows")
    final = pd.read_csv(out_path)
    test_cols = [c for c in final.columns if c not in META_COLS]
    mol_cols = [c for c in test_cols if c not in PROTEIN_COLS]
    protein_cols = [c for c in test_cols if c in PROTEIN_COLS]
    summarize(final, mol_cols, protein_cols, out_path)


if __name__ == "__main__":
    # Required for spawn + nested Process on Linux.
    mp.set_start_method("spawn", force=True)
    main()
