#!/usr/bin/env python3
"""汇总 evaluate_pocket_parallel 写出的 pocket_*_qed_sa_vina.txt。

默认对每个口袋的 mean 再取平均（口袋等权）。

  python apo2mol_settings/scripts/summarize_vina_txt.py \
    --eval_dir /home/gouyuxin/PAFlow_bond10_12/results/mode_paflow_apo2mol_holo_183400_n20/eval_results \
    --start 0 --end 140
"""
from __future__ import annotations

import argparse
import os
import re
import statistics
import sys

METRICS = ("QED", "SA", "Score", "Min", "Dock")
PAT = {
    "n_eval": re.compile(r"n_eval=(\d+) n_fail=(\d+) / (\d+)"),
    "QED": re.compile(r"QED:\s+mean=([-\d.nan]+) median=([-\d.nan]+)"),
    "SA": re.compile(r"SA:\s+mean=([-\d.nan]+) median=([-\d.nan]+)"),
    "Score": re.compile(r"Vina Score:\s+mean=([-\d.nan]+) median=([-\d.nan]+)"),
    "Min": re.compile(r"Vina Min:\s+mean=([-\d.nan]+) median=([-\d.nan]+)"),
    "Dock": re.compile(r"Vina Dock:\s+mean=([-\d.nan]+) median=([-\d.nan]+)"),
}


def _f(s: str) -> float:
    try:
        v = float(s)
    except ValueError:
        return float("nan")
    return v


def parse_txt(path: str) -> dict | None:
    text = open(path, encoding="utf-8").read()
    rec: dict = {}
    m = PAT["n_eval"].search(text)
    if m:
        rec["n_eval"] = int(m.group(1))
        rec["n_fail"] = int(m.group(2))
        rec["n_tot"] = int(m.group(3))
    else:
        rec["n_eval"] = rec["n_fail"] = rec["n_tot"] = 0
    for key in METRICS:
        m = PAT[key].search(text)
        if not m:
            rec[key + "_mean"] = rec[key + "_med"] = float("nan")
        else:
            rec[key + "_mean"] = _f(m.group(1))
            rec[key + "_med"] = _f(m.group(2))
    return rec


def finite(xs):
    return [x for x in xs if x == x]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", type=str, required=True)
    p.add_argument("--start", type=int, default=None, help="inclusive pocket idx")
    p.add_argument("--end", type=int, default=None, help="inclusive pocket idx")
    args = p.parse_args()

    eval_dir = os.path.abspath(args.eval_dir)
    if not os.path.isdir(eval_dir):
        sys.exit("not a directory: %s" % eval_dir)

    rows = []
    missing = []
    if args.start is None and args.end is None:
        idxs = []
        for name in os.listdir(eval_dir):
            m = re.match(r"pocket_(\d+)_qed_sa_vina\.txt$", name)
            if m:
                idxs.append(int(m.group(1)))
        idxs = sorted(idxs)
        if not idxs:
            sys.exit("no pocket_*_qed_sa_vina.txt in %s" % eval_dir)
        lo, hi = idxs[0], idxs[-1]
        want = list(range(lo, hi + 1))
    else:
        lo = 0 if args.start is None else args.start
        hi = args.end if args.end is not None else args.start
        want = list(range(lo, hi + 1))

    for i in want:
        path = os.path.join(eval_dir, "pocket_%d_qed_sa_vina.txt" % i)
        if not os.path.isfile(path):
            missing.append(i)
            continue
        rec = parse_txt(path)
        rec["idx"] = i
        rows.append(rec)

    print("dir: %s" % eval_dir)
    print("pockets: %d / %d  (%d..%d)  missing=%d" % (
        len(rows), len(want), want[0], want[-1], len(missing)))
    if missing:
        shown = missing if len(missing) <= 20 else missing[:20]
        print("missing idx: %s%s" % (shown, " ..." if len(missing) > 20 else ""))
    if not rows:
        sys.exit(1)

    n_eval = sum(r["n_eval"] for r in rows)
    n_fail = sum(r["n_fail"] for r in rows)
    n_tot = sum(r["n_tot"] for r in rows)
    print("n_eval=%d n_fail=%d n_tot=%d  n_eval/pocket=%.2f" % (
        n_eval, n_fail, n_tot, n_eval / len(rows)))
    print()
    print("%-10s %6s %14s %16s %16s" % (
        "metric", "n", "mean_of_means", "median_of_means", "mean_of_medians"))
    for key in METRICS:
        means = finite([r[key + "_mean"] for r in rows])
        meds = finite([r[key + "_med"] for r in rows])
        print("%-10s %6d %14.4f %16.4f %16.4f" % (
            key,
            len(means),
            statistics.fmean(means) if means else float("nan"),
            statistics.median(means) if means else float("nan"),
            statistics.fmean(meds) if meds else float("nan"),
        ))

    dock = finite([r["Dock_mean"] for r in rows])
    vmin = finite([r["Min_mean"] for r in rows])
    score = finite([r["Score_mean"] for r in rows])
    if dock:
        print()
        print("Dock pocket-mean < -8:  %.1f%%" % (100.0 * sum(x < -8 for x in dock) / len(dock)))
        print("Dock pocket-mean < -10: %.1f%%" % (100.0 * sum(x < -10 for x in dock) / len(dock)))
    if vmin:
        print("Min  pocket-mean < -8:  %.1f%%" % (100.0 * sum(x < -8 for x in vmin) / len(vmin)))
    bad = [r["idx"] for r in rows if r["Score_mean"] == r["Score_mean"] and r["Score_mean"] > 0]
    if bad:
        print("Score mean>0 pockets: %s" % bad)


if __name__ == "__main__":
    main()
