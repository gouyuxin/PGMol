#!/usr/bin/env python
"""
位点引导采样（shared 日程）+ 单分子三级联重建，采满成功数。

采样后端：
  scripts/sample_flow_VP_guide_bond_site_prox_cascade.py

对同一个采样结果：
  预测键 → 失败则 valence_repair → 仍失败则 OpenBabel
三者皆败才丢弃，继续采样直到凑满 num_samples（默认 100）。

用法（仓库根目录）：

  CUDA_VISIBLE_DEVICES=0 python scripts/run_sample_guide_bond_site_prox_shared_cascade.py \\
    --config configs/sampling_guide_bond_site_prox_risk.yml \\
    --model_variant guide_bond4 \\
    --main_ckpt <ckpt> \\
    --site_ckpt /home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt \\
    --esp_dir /home/gouyuxin/DMDiff/data/crossdocked/esp_grids_pocket10 \\
    --pos_grad_w 350 --start 0 --end 99 \\
    --clash_hard_mode t0t3 \\
    --result_path ./results/bond4_t0t3_cascade

可选：
  --no_valence_repair          # 跳过第 2 步
  --no_fallback                # 跳过第 3 步 OpenBabel
  --no_until_success           # 改回失败上限（max_fail_multiplier）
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

_SAMPLE_CASCADE = os.path.join(
    ROOT, 'scripts', 'sample_flow_VP_guide_bond_site_prox_cascade.py'
)
_risk.SAMPLE_PY = _SAMPLE_CASCADE


if __name__ == '__main__':
    _sh._SCHED_EXTRA = _sh._parse_shared_extra()
    _sh._set_defaults_like_shared()
    _sh._install_sample_kw_hook()
    _risk._apply_risk_center_grad = _sh._apply_risk_then_shared
    _risk._load_site_prox_and_attach = _sh._attach_and_check
    print(
        '[site_prox_shared_cascade] SAMPLE_PY → sample_flow_VP_guide_bond_site_prox_cascade.py; '
        'per-mol: edge → valence_repair → OpenBabel; until_success (fill num_samples); '
        f'25 atom@700 / 15 com@w / 10 none; '
        f'r_min={_sh._SCHED_EXTRA.center_guide_r_min:g}; '
        f'clash_hard_mode={_sh._SCHED_EXTRA.clash_hard_mode}',
        flush=True,
    )
    risk_py = os.path.join(ROOT, 'scripts', 'run_sample_guide_bond_site_prox_risk.py')
    with builtins.open(risk_py, 'r', encoding='utf-8') as f:
        risk_src = f.read()
    risk_ns = {
        '__name__': '__main__',
        '__file__': risk_py,
        '__package__': None,
    }
    exec(compile(risk_src, risk_py, 'exec'), risk_ns)
