#!/usr/bin/env python
"""Plot groups 1 and 4 ablation metrics (no figure title, generous spacing)."""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = "/home/gouyuxin/PAFlow_bond10_0_copy_bond4_copy/results/hparam_guide_bond4/eval_logs"
DATA = json.load(open(os.path.join(OUT_DIR, "group14_all_metrics.json")))

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "legend.fontsize": 8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
AVG = "#2ca02c"
MED = "#ff7f0e"

# drop scRMSD panels
PANELS = [
    ("vina_score", "Vina Score", "avgmed"),
    ("vina_min", "Vina Min", "avgmed"),
    ("vina_dock", "Vina Dock", "avgmed"),
    ("qed", "QED", "avgmed"),
    ("sa", "SA", "avgmed"),
    ("diversity", "Diversity", "avgmed"),
    ("pb_valid", "PB-Valid (%)", "rate"),
    ("cfr", "CFR (%)", "mol_pocket"),
]


def draw(group_key, xs, xlabel, outfile):
    keys = [str(x) for x in xs]
    n = len(PANELS)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig = plt.figure(figsize=(16.5, 3.7 * nrows))
    gs = fig.add_gridspec(
        nrows, ncols, wspace=0.38, hspace=0.48,
        left=0.06, right=0.99, top=0.98, bottom=0.08,
    )
    for i, (key, ylab, mode) in enumerate(PANELS):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        avg = [DATA[group_key][k][key]["mean"] for k in keys]
        med = [DATA[group_key][k][key]["median"] for k in keys]
        if mode == "rate":
            ax.plot(xs, avg, "-o", color=MED, markersize=5, linewidth=1.6, label=ylab)
        elif mode == "mol_pocket":
            ax.plot(xs, avg, "-o", color=AVG, markersize=5, linewidth=1.6, label=f"Mol. {ylab}")
            ax.plot(xs, med, "-o", color=MED, markersize=5, linewidth=1.6, label=f"Pocket-mean {ylab}")
        else:
            ax.plot(xs, avg, "-o", color=AVG, markersize=5, linewidth=1.6, label=f"Avg. {ylab}")
            ax.plot(xs, med, "-o", color=MED, markersize=5, linewidth=1.6, label=f"Med. {ylab}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylab)
        ax.set_xticks(xs)
        ax.legend(loc="best", frameon=True, fancybox=False, edgecolor="#cccccc", fontsize=7.5)
    fig.savefig(outfile, dpi=200)
    plt.close(fig)
    print(outfile)


def main():
    draw("e1", [0, 150, 350, 500], r"$\gamma$",
         os.path.join(OUT_DIR, "fig_group1_all_metrics.png"))
    draw("e4", [10, 20, 50, 100], "Step",
         os.path.join(OUT_DIR, "fig_group4_all_metrics.png"))


if __name__ == "__main__":
    main()
