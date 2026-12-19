#!/usr/bin/env python
"""
位点引导采样（shared 日程）+ 价键约束重建护栏（valence repair）。

在 `run_sample_guide_bond_site_prox_shared.py` 之上，把采样后端换成：

  scripts/sample_flow_VP_guide_bond_site_prox_valence.py

重建策略：
  Phase 1（edge）：预测键 → 失败则 valence_repair → 再失败计 fail
  Phase 2（fallback）：edge 失败达上限后，改用 OpenBabel 坐标连键

用法（仓库根目录）：

  python scripts/run_sample_guide_bond_site_prox_shared_valence.py \\
    --config configs/sampling_guide_bond_site_prox_risk.yml \\
    --model_variant guide_bond4 \\
    --main_ckpt <ckpt> \\
    --site_ckpt /home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt \\
    --esp_dir /home/gouyuxin/DMDiff/data/crossdocked/esp_grids_pocket10 \\
    --pos_grad_w 350 --start 0 --end 99 \\
    --result_path ./results/bond4_shared_valence

可选：
  --no_valence_repair
  --valence_repair_allow_bond_deletion
  --valence_repair_max_edits 2 --valence_repair_top_k 4 --valence_repair_max_states 200
  --no_fallback
"""
from __future__ import annotations

import builtins
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scripts.run_sample_guide_bond_site_prox_risk as _risk
import scripts.run_sample_guide_bond_site_prox_shared as _sh

# 指向带 valence repair 的采样后端
_SAMPLE_VALENCE = os.path.join(
    ROOT, 'scripts', 'sample_flow_VP_guide_bond_site_prox_valence.py'
)
_risk.SAMPLE_PY = _SAMPLE_VALENCE


if __name__ == '__main__':
    _sh._SCHED_EXTRA = _sh._parse_shared_extra()
    _sh._set_defaults_like_shared()
    _sh._install_sample_kw_hook()
    _risk._apply_risk_center_grad = _sh._apply_risk_then_shared
    _risk._load_site_prox_and_attach = _sh._attach_and_check
    print(
        '[site_prox_shared_valence] override _risk.SAMPLE_PY → '
        'sample_flow_VP_guide_bond_site_prox_valence.py; '
        'Phase1=bond→valence_repair, Phase2=OpenBabel after fail limit; '
        f'25 atom@700 / 15 com@w / 10 none; '
        f'r_min={_sh._SCHED_EXTRA.center_guide_r_min:g}; '
        f'clash_hard_mode={_sh._SCHED_EXTRA.clash_hard_mode}',
        flush=True,
    )
    print(f'[site_prox_shared_valence] _risk.SAMPLE_PY={_risk.SAMPLE_PY}', flush=True)
    risk_py = os.path.join(ROOT, 'scripts', 'run_sample_guide_bond_site_prox_risk.py')
    with builtins.open(risk_py, 'r', encoding='utf-8') as f:
        risk_src = f.read()
    risk_ns = {
        '__name__': '__main__',
        '__file__': risk_py,
        '__package__': None,
    }
    exec(compile(risk_src, risk_py, 'exec'), risk_ns)
