#!/usr/bin/env python
"""
位点引导采样：25/15/10 日程（口袋 61 上验证过）。

在 `run_sample_guide_bond_site_prox_risk.py` 之上，每个口袋按 risk 档位
拿到中心引导强度 w 后，把 50 步采样拆成：

  前 25 步  逐原子 hinge（‖x_i−site‖ > r_min 才拉），强度 2w
  接着 15 步 质心 COM 引导，强度 w
  最后 10 步 关掉位点引导，让键连成型

Clash 硬投影保持默认开（不要加 --no_clash_hard_project）。
COM-only 全程引导会在薄口袋上把分子撕成两团；前段逐原子、后段收引导可避免。

默认与 61 号实验对齐：tier3，T3 w=350 → 原子 700 / COM 350。
T0（w=0）日程全为 0，等价于不引导。

用法（仓库根目录）：

  python scripts/run_sample_guide_bond_site_prox_sched.py \\
    --config configs/sampling_guide_bond_site_prox_risk.yml \\
    --model_variant guide_bond1 \\
    --main_ckpt <guide_bond1 ckpt> \\
    --site_ckpt /home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt \\
    --esp_dir /home/gouyuxin/DMDiff/data/crossdocked/esp_grids_pocket10 \\
    --pos_grad_w 350 --start 0 --end 99 \\
    --result_path ./results/bond1_sched251510

可选：
  --center_guide_atom_steps 25 --center_guide_com_steps 15 --center_guide_none_steps 10
  --center_guide_atom_w_scale 2.0
  --center_guide_atom_w 700 --center_guide_com_w 350   # 覆盖按 w 换算
  --center_guide_r_min 5.0
"""
from __future__ import annotations

import argparse
import builtins
import inspect
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scripts.run_sample_guide_bond_site_prox_risk as _risk

_SCHED_EXTRA = None
_ORIG_APPLY = _risk._apply_risk_center_grad
_ORIG_ATTACH = _risk._load_site_prox_and_attach


def build_center_guide_schedule(
    w,
    atom_steps=25,
    com_steps=15,
    none_steps=10,
    atom_w_scale=2.0,
    atom_w=None,
    com_w=None,
):
    """按口袋 risk 强度 w 构造 25/15/10 位点引导表。"""
    w = float(w or 0.0)
    atom_w = float(atom_w) if atom_w is not None else float(atom_w_scale) * w
    com_w = float(com_w) if com_w is not None else w
    return [
        {'steps': int(atom_steps), 'mode': 'atom', 'w': float(atom_w)},
        {'steps': int(com_steps), 'mode': 'com', 'w': float(com_w)},
        {'steps': int(none_steps), 'mode': 'none', 'w': 0.0},
    ]


def _parse_sched_extra():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--center_guide_atom_steps', type=int, default=25)
    pre.add_argument('--center_guide_com_steps', type=int, default=15)
    pre.add_argument('--center_guide_none_steps', type=int, default=10)
    pre.add_argument('--center_guide_atom_w_scale', type=float, default=2.0,
                     help='前段逐原子强度 = scale * risk_w；61 号实验为 2')
    pre.add_argument('--center_guide_atom_w', type=float, default=None,
                     help='覆盖前段逐原子强度；默认 2 * risk_w')
    pre.add_argument('--center_guide_com_w', type=float, default=None,
                     help='覆盖中段质心强度；默认 = risk_w')
    pre.add_argument('--center_guide_r_min', type=float, default=5.0,
                     help='逐原子 hinge 半径 Å，超过才拉')
    known, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def _apply_risk_then_schedule(globs, data, data_index=None):
    _ORIG_APPLY(globs, data, data_index=data_index)
    extra = _SCHED_EXTRA
    if extra is None:
        return
    model = globs['model']
    w = float(getattr(model, 'center_grad_w', 0.0) or 0.0)
    sched = build_center_guide_schedule(
        w,
        atom_steps=extra.center_guide_atom_steps,
        com_steps=extra.center_guide_com_steps,
        none_steps=extra.center_guide_none_steps,
        atom_w_scale=extra.center_guide_atom_w_scale,
        atom_w=extra.center_guide_atom_w,
        com_w=extra.center_guide_com_w,
    )
    model.center_guide_schedule = sched
    model.center_guide_r_min = float(extra.center_guide_r_min)
    model.center_guide_mode = 'com'
    model.center_guide_early_steps = None
    info = getattr(model, '_last_center_risk', {}) or {}
    idx_s = '?' if data_index is None else str(data_index)
    tag = info.get('tag', '?')
    print(
        f'[site_prox_sched] idx={idx_s} {tag} risk_w={w:g} → '
        f'{sched[0]["steps"]} atom@{sched[0]["w"]:g} / '
        f'{sched[1]["steps"]} com@{sched[1]["w"]:g} / '
        f'{sched[2]["steps"]} none@0  '
        f'(r_min={model.center_guide_r_min:g}, clash_hard=ON)',
        flush=True,
    )


def _attach_and_check(globs):
    _ORIG_ATTACH(globs)
    model = globs['model']
    sig = inspect.signature(model.sample_guided_flow_VP)
    if 'center_guide_schedule' not in sig.parameters:
        print(
            '[site_prox_sched] WARNING: sample_guided_flow_VP 无 center_guide_schedule 参数；'
            '将尝试 getattr(model, "center_guide_schedule")。请确认模型继承 '
            'molopt_score_model_guide_bond.ScorePosNet3D_guided_flow',
            flush=True,
        )


def _set_defaults_like_p61():
    """未显式指定时，对齐 61 号验证过的 risk 档位。"""
    if '--center_grad_schedule' not in sys.argv:
        sys.argv.extend(['--center_grad_schedule', 'tier3'])
    if '--center_grad_w_high' not in sys.argv:
        sys.argv.extend(['--center_grad_w_high', '350'])
    if '--center_grad_w_mid' not in sys.argv:
        sys.argv.extend(['--center_grad_w_mid', '150'])
    if '--center_grad_w_min' not in sys.argv:
        sys.argv.extend(['--center_grad_w_min', '0'])


_KW_MARKER = "'center_grad_w': getattr(model, 'center_grad_w', None),"
_KW_INJECT = (
    _KW_MARKER + "\n"
    "                'center_guide_schedule': getattr(model, 'center_guide_schedule', None),\n"
    "                'center_guide_r_min': getattr(model, 'center_guide_r_min', 5.0),\n"
    "                'center_guide_mode': getattr(model, 'center_guide_mode', 'com'),"
)


def _install_sample_kw_hook():
    """让采样 batch 把日程参数传进 sample_guided_flow_VP。"""
    target = os.path.abspath(_risk.SAMPLE_PY)
    real_open = builtins.open

    def hooked(file, mode='r', *args, **kwargs):
        path = file if isinstance(file, (str, bytes, os.PathLike)) else None
        read_text = (
            path is not None
            and os.path.abspath(str(path)) == target
            and 'r' in str(mode)
            and 'b' not in str(mode)
        )
        if not read_text:
            return real_open(file, mode, *args, **kwargs)
        with real_open(file, mode, *args, **kwargs) as fh:
            src = fh.read()
        if _KW_MARKER in src and "getattr(model, 'center_guide_schedule'" not in src:
            src = src.replace(_KW_MARKER, _KW_INJECT, 1)
            print(
                '[site_prox_sched] injected center_guide_* into sampling batch kwargs',
                flush=True,
            )
        return io.StringIO(src)

    builtins.open = hooked


if __name__ == '__main__':
    _SCHED_EXTRA = _parse_sched_extra()
    _set_defaults_like_p61()
    _install_sample_kw_hook()
    _risk._apply_risk_center_grad = _apply_risk_then_schedule
    _risk._load_site_prox_and_attach = _attach_and_check
    print(
        '[site_prox_sched] 25 atom (2w) / 15 com (w) / 10 none; '
        'clash hard-project stays ON',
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
