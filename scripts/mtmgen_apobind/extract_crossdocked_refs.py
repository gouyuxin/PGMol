#!/usr/bin/env python3
"""Extract CrossDocked2020 PDB-id / path references from MTMGen.zip or data.filtered.csv."""

from __future__ import annotations

import argparse
import csv
import io
import os
import re
import zipfile
from pathlib import Path
from typing import Iterable, Optional, Set


PDB_ID_RE = re.compile(r"(?<![0-9A-Za-z])([0-9][0-9A-Za-z]{3})(?![0-9A-Za-z])")


def extract_ids(text: str) -> Set[str]:
    return {m.group(1).lower() for m in PDB_ID_RE.finditer(text)}


def iter_rows_from_csv(path: str) -> Iterable[dict]:
    with open(path, "r", newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def iter_rows_from_zip(zip_path: str, inner: str) -> Iterable[dict]:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(inner) as f:
            text = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
            yield from csv.DictReader(text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mtmgen-zip", default="/home/gouyuxin/PAFlow_bond10_12/MTMGen.zip")
    ap.add_argument("--inner-csv", default="MTMGen/PART/data.filtered.csv")
    ap.add_argument("--csv", default=None, help="Alternative: already-extracted data.filtered.csv")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.csv:
        rows = list(iter_rows_from_csv(args.csv))
    else:
        rows = list(iter_rows_from_zip(args.mtmgen_zip, args.inner_csv))

    pdb_ids: Set[str] = set()
    pocket_paths = []
    ligand_paths = []
    for r in rows:
        blob = " ".join(str(v) for v in r.values() if v is not None)
        pdb_ids |= extract_ids(blob)
        if r.get("pocket_path"):
            pocket_paths.append(r["pocket_path"])
        if r.get("ligand_path"):
            ligand_paths.append(r["ligand_path"])

    with open(out / "crossdocked_pdb_ids.txt", "w", encoding="utf-8") as f:
        for x in sorted(pdb_ids):
            f.write(x + "\n")

    with open(out / "crossdocked_pocket_paths.txt", "w", encoding="utf-8") as f:
        for x in pocket_paths:
            f.write(x + "\n")

    with open(out / "crossdocked_ligand_paths.txt", "w", encoding="utf-8") as f:
        for x in ligand_paths:
            f.write(x + "\n")

    print("[done] rows=%d pdb_ids=%d" % (len(rows), len(pdb_ids)))
    print("[done] wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
