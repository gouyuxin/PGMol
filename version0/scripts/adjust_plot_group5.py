#!/usr/bin/env python
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt

out_dir = "/home/gouyuxin/PAFlow_bond10_0_copy_bond4_copy/results/hparam_guide_bond4/eval_logs"
path = os.path.join(out_dir, "group5_all_metrics.json")
data = json.load(open(path))

old_key = "1+nowrite\n(it900)"
new_key = "1+nowrite"
if old_key in data and new_key not in data:
    data[new_key] = data.pop(old_key)
elif old_key in data:
    data.pop(old_key)
json.dump(data, open(path, "w"), indent=2)

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8.5,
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
labels = ["1+write", "1+nowrite", "10+nowrite"]
xs = list(range(3))
fig, axes = plt.subplots(2, 4, figsize=(16.2, 7.6), constrained_layout=True)
fig.set_constrained_layout_pads(w_pad=0.12, h_pad=0.14, wspace=0.10, hspace=0.14)
for i, (key, ylab, mode) in enumerate(PANELS):
    ax = axes[i // 4, i % 4]
    avg = [data[lab][key]["mean"] for lab in labels]
    med = [data[lab][key]["median"] for lab in labels]
    if mode == "rate":
        ax.plot(xs, avg, "-o", color=MED, markersize=5, linewidth=1.6, label=ylab, clip_on=True)
    elif mode == "mol_pocket":
        ax.plot(xs, avg, "-o", color=AVG, markersize=5, linewidth=1.6, label=f"Mol. {ylab}", clip_on=True)
        ax.plot(xs, med, "-o", color=MED, markersize=5, linewidth=1.6, label=f"Pocket-mean {ylab}", clip_on=True)
    else:
        ax.plot(xs, avg, "-o", color=AVG, markersize=5, linewidth=1.6, label=f"Avg. {ylab}", clip_on=True)
        ax.plot(xs, med, "-o", color=MED, markersize=5, linewidth=1.6, label=f"Med. {ylab}", clip_on=True)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.2, 2.2)
    ymin = min(avg + ([m for m in med if m is not None] if mode != "rate" else []))
    ymax = max(avg + ([m for m in med if m is not None] if mode != "rate" else []))
    pad = max((ymax - ymin) * 0.12, abs(ymax) * 0.01 + 1e-4)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_xlabel("interaction loss × writeback")
    ax.set_ylabel(ylab)
    ax.legend(loc="best", frameon=True, fancybox=False, edgecolor="#cccccc", fontsize=7)
out = os.path.join(out_dir, "fig_group5_all_metrics.png")
fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.25)
plt.close(fig)
print("saved", out)
