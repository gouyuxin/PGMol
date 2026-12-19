#!/usr/bin/env python
"""ModePAFlow：Apo2Mol 官方 test（478 口袋）。切 holo/apo，默认每口袋 20 分子。"""
from __future__ import annotations

import argparse
import os
import runpy
import sys

ROOT = "/home/gouyuxin/PAFlow_bond10_12"
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)

DEFAULT_CKPT = (
    ROOT
    + "/logs_paflow/training_holo_guide_bond_2026_11_25__20_58_09_apo2mol_holo_guide_bond"
    + "/checkpoints/183400.pt"
)
DEFAULT_SITE = (
    "/home/gouyuxin/PAFlow_bond4/logs_paflow/"
    "training_site_votenet_2026_11_22__17_50_34_apo2mol_site_votenet/checkpoints/best.pt"
)
DEFAULT_ESP = "/home/gouyuxin/Apo2Mol/esp_grids_apo2mol"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pocket_mode", choices=["holo", "apo"], default="holo")
    p.add_argument("--config", default="configs/sampling_guide_bond_site_prox_risk_n20.yml")
    p.add_argument("--main_ckpt", default=DEFAULT_CKPT)
    p.add_argument("--site_ckpt", default=DEFAULT_SITE)
    p.add_argument("--esp_dir", default=DEFAULT_ESP)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=477)
    p.add_argument("--result_path", default="")
    p.add_argument("--pos_grad_w", type=float, default=350.0)
    p.add_argument("--guide_budget_frac", type=float, default=0.35)
    p.add_argument("--bond_budget_frac", type=float, default=0.15)
    p.add_argument("--hotspot_k", type=int, default=3)
    args, rest = p.parse_known_args()

    os.environ["APO2MOL_POCKET_MODE"] = args.pocket_mode
    import datasets as _datasets

    orig = _datasets.get_dataset

    def _get_dataset_apo2mol(config, *a, **kw):
        config.name = "apo2mol_pl"
        config.pocket_mode = args.pocket_mode
        config.use_valid_as_test = False
        config.skip_missing_affinity = False
        print(
            "[apo2mol] pocket_mode=%s use_valid_as_test=False" % args.pocket_mode,
            flush=True,
        )
        return orig(config, *a, **kw)

    _datasets.get_dataset = _get_dataset_apo2mol

    result_path = args.result_path or (
        "./results/mode_paflow_apo2mol_%s_183400_n20" % args.pocket_mode
    )
    sys.argv = [
        os.path.join(ROOT, "scripts", "run_sample_guide_bond_site_prox_mode.py"),
        "--config",
        args.config,
        "--model_variant",
        "guide_bond",
        "--main_ckpt",
        args.main_ckpt,
        "--site_ckpt",
        args.site_ckpt,
        "--esp_dir",
        args.esp_dir,
        "--pos_grad_w",
        str(args.pos_grad_w),
        "--start",
        str(args.start),
        "--end",
        str(args.end),
        "--guide_budget_frac",
        str(args.guide_budget_frac),
        "--bond_budget_frac",
        str(args.bond_budget_frac),
        "--hotspot_k",
        str(args.hotspot_k),
        "--result_path",
        result_path,
    ] + rest
    print("[apo2mol] ModePAFlow %s %s..%s -> %s" % (
        args.pocket_mode, args.start, args.end, result_path), flush=True)
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
