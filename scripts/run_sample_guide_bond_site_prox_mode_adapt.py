#!/usr/bin/env python
"""与 run_sample_guide_bond_site_prox_mode.py 相同，另加按分子自适应的键图重抽和一轮坐标补修。

不改原采样脚本。判断不看口袋编号：重建失败才换键，违反还在才补修，变差就退回。

  python scripts/run_sample_guide_bond_site_prox_mode_adapt.py \\
    --config configs/sampling_guide_bond_site_prox_risk.yml \\
    --model_variant guide_bond \\
    --main_ckpt <262100.pt> --site_ckpt <site.pt> --esp_dir <esp> \\
    --pos_grad_w 350 --start 1 --end 1 \\
    --guide_budget_frac 0.35 --bond_budget_frac 0.15 --hotspot_k 3 \\
    --result_path ./results/mode_paflow_pv4_adapt
"""
from __future__ import annotations

import builtins
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scripts.run_sample_guide_bond_site_prox_mode as _mode
import scripts.run_sample_guide_bond_site_prox_risk as _risk
import scripts.run_sample_guide_bond_site_prox_shared as _shared

_READ = "    with open(SAMPLE_PY, 'r', encoding='utf-8') as f:\n        src = f.read()\n"
_PATCH = (
    _READ
    + "    from utils.adaptive_bond import inject_sample_source\n"
    + "    src = inject_sample_source(src)\n"
)


if __name__ == "__main__":
    _mode._MODE_EXTRA = _mode._parse_mode_extra()
    _shared._SCHED_EXTRA = _shared._parse_shared_extra()
    if "--model_variant" not in sys.argv:
        sys.argv.extend(["--model_variant", "guide_bond"])
    if "--main_ckpt" not in sys.argv and "--help" not in sys.argv and "-h" not in sys.argv:
        raise SystemExit("需要 --main_ckpt（本仓库简化 guide_bond 权重）")
    _shared._set_defaults_like_shared()
    _shared._install_sample_kw_hook()
    _risk._apply_risk_center_grad = _mode._apply_mode
    _risk._load_site_prox_and_attach = _shared._attach_and_check
    extra = _mode._MODE_EXTRA
    print(
        "[mode_paflow_adapt] T0: mode+adapt; T2/T3: raw shared then adapt; "
        f"guide_budget={extra.guide_budget_frac:g} "
        f"bond_budget={extra.bond_budget_frac:g} "
        f"hotspot_k={extra.hotspot_k} "
        f"pv_search={not extra.no_pv_search}",
        flush=True,
    )
    risk_py = os.path.join(ROOT, "scripts", "run_sample_guide_bond_site_prox_risk.py")
    with builtins.open(risk_py, "r", encoding="utf-8") as f:
        risk_src = f.read()
    if _READ not in risk_src:
        raise RuntimeError("未找到采样脚本读取位置，自适应入口无法挂上")
    risk_src = risk_src.replace(_READ, _PATCH, 1)
    risk_ns = {
        "__name__": "__main__",
        "__file__": risk_py,
        "__package__": None,
    }
    exec(compile(risk_src, risk_py, "exec"), risk_ns)
