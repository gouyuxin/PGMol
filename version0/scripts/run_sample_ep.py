#!/usr/bin/env python
"""
采样入口：注册 guide_bond_ep，不改动 sample_flow_VP_guide_bond_lj_safe.py。

用法：
  python scripts/run_sample_ep.py \\
    --config configs/sampling_guide_bond_ep.yml \\
    --model_variant guide_bond_ep \\
    --result_path ./results/bond_ep \\
    --start 0 --end 99 --pos_grad_w 350
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

VARIANT = 'guide_bond_ep'
MODULE = 'models.molopt_score_model_guide_bond_ep'
SAMPLE_PY = os.path.join(ROOT, 'scripts', 'sample_flow_VP_guide_bond_lj_safe.py')


class _InjectNS(dict):
    """exec 采样脚本时，在定义 MODEL_VARIANTS 后注入新 variant。"""

    def __setitem__(self, key, value):
        if key == 'MODEL_VARIANTS' and isinstance(value, dict):
            value = dict(value)
            value[VARIANT] = MODULE
        super().__setitem__(key, value)


if __name__ == '__main__':
    if '--model_variant' not in sys.argv:
        sys.argv.extend(['--model_variant', VARIANT])
    if '--config' not in sys.argv:
        sys.argv.extend(['--config', './configs/sampling_guide_bond_ep.yml'])
    if '--result_path' not in sys.argv:
        sys.argv.extend(['--result_path', './results/bond_ep'])

    with open(SAMPLE_PY, 'r', encoding='utf-8') as f:
        code = f.read()

    globs = _InjectNS()
    globs['__name__'] = '__main__'
    globs['__file__'] = SAMPLE_PY
    globs['__package__'] = None
    exec(compile(code, SAMPLE_PY, 'exec'), globs)
