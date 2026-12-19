#!/usr/bin/env python
"""
位点引导采样：T0 / T2 / T3 各自指定前 25 逐原子、中 15 质心、硬投影。

日程仍是 25 atom / 15 com / 10 none，`r_min` 默认 3Å。档位由 risk tier3 判定，
强度不再用 2w，而是下表（默认对齐 shared）：

  T3  atom=700  com=350  hard=1
  T2  atom=700  com=150  hard=0
  T0  atom=0    com=0    hard=0

例：T0 前 25 步也拉 350，其余不动：

  python scripts/run_sample_guide_bond_site_prox_tier.py \\
    ... --t0_atom_w 350 --t0_com_w 0 --t0_clash_hard 0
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


def _bool01(value):
    s = str(value).strip().lower()
    if s in ('1', 'true', 'on', 'yes'):
        return True
    if s in ('0', 'false', 'off', 'no'):
        return False
    raise argparse.ArgumentTypeError(f'expected 0/1 (or on/off), got {value!r}')


def tier_key(tier):
    t = int(tier or 0)
    if t >= 3:
        return 't3'
    if t == 2:
        return 't2'
    return 't0'


def build_tier_schedule(extra, key):
    atom_w = float(getattr(extra, f'{key}_atom_w'))
    com_w = float(getattr(extra, f'{key}_com_w'))
    return [
        {'steps': int(extra.center_guide_atom_steps), 'mode': 'atom', 'w': atom_w},
        {'steps': int(extra.center_guide_com_steps), 'mode': 'com', 'w': com_w},
        {'steps': int(extra.center_guide_none_steps), 'mode': 'none', 'w': 0.0},
    ]


def _parse_tier_extra():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--center_guide_atom_steps', type=int, default=25)
    pre.add_argument('--center_guide_com_steps', type=int, default=15)
    pre.add_argument('--center_guide_none_steps', type=int, default=10)
    pre.add_argument('--center_guide_r_min', type=float, default=3.0)
    pre.add_argument('--t3_atom_w', type=float, default=700.0)
    pre.add_argument('--t3_com_w', type=float, default=350.0)
    pre.add_argument('--t3_clash_hard', type=_bool01, default=True)
    pre.add_argument('--t2_atom_w', type=float, default=700.0)
    pre.add_argument('--t2_com_w', type=float, default=150.0)
    pre.add_argument('--t2_clash_hard', type=_bool01, default=False)
    pre.add_argument('--t0_atom_w', type=float, default=0.0)
    pre.add_argument('--t0_com_w', type=float, default=0.0)
    pre.add_argument('--t0_clash_hard', type=_bool01, default=False)
    known, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def _apply_risk_then_tier(globs, data, data_index=None):
    _ORIG_APPLY(globs, data, data_index=data_index)
    extra = _SCHED_EXTRA
    if extra is None:
        return
    model = globs['model']
    info = getattr(model, '_last_center_risk', {}) or {}
    tier = int(info.get('tier', 0) or 0)
    key = tier_key(tier)
    sched = build_tier_schedule(extra, key)
    clash_hard = bool(getattr(extra, f'{key}_clash_hard'))
    model.center_guide_schedule = sched
    model.center_guide_r_min = float(extra.center_guide_r_min)
    model.center_guide_mode = 'com'
    model.center_guide_early_steps = None
    model._shared_clash_hard_project = clash_hard
    idx_s = '?' if data_index is None else str(data_index)
    tag = info.get('tag', '?')
    print(
        f'[site_prox_tier] idx={idx_s} {tag} → {key} '
        f'{sched[0]["steps"]} atom@{sched[0]["w"]:g} / '
        f'{sched[1]["steps"]} com@{sched[1]["w"]:g} / '
        f'{sched[2]["steps"]} none@0  '
        f'(r_min={model.center_guide_r_min:g}, clash_hard={int(clash_hard)})',
        flush=True,
    )


def _attach_and_check(globs):
    _ORIG_ATTACH(globs)
    model = globs['model']
    sig = inspect.signature(model.sample_guided_flow_VP)
    if 'center_guide_schedule' not in sig.parameters:
        print(
            '[site_prox_tier] WARNING: sample_guided_flow_VP 无 center_guide_schedule 参数；'
            '请确认模型继承 molopt_score_model_guide_bond.ScorePosNet3D_guided_flow',
            flush=True,
        )


def _set_defaults_tier3():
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
    "                'center_guide_r_min': getattr(model, 'center_guide_r_min', 3.0),\n"
    "                'center_guide_mode': getattr(model, 'center_guide_mode', 'com'),"
)
_HARD_MARKER = "'clash_hard_project': clash_hard_project,"
_HARD_INJECT = (
    "'clash_hard_project': getattr("
    "model, '_shared_clash_hard_project', clash_hard_project),"
)


def _install_sample_kw_hook():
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
            print('[site_prox_tier] injected center_guide_* into sampling batch kwargs', flush=True)
        if _HARD_MARKER in src and '_shared_clash_hard_project' not in src:
            src = src.replace(_HARD_MARKER, _HARD_INJECT, 1)
            print('[site_prox_tier] injected per-pocket clash_hard_project', flush=True)
        return io.StringIO(src)

    builtins.open = hooked


def _banner(extra):
    rows = []
    for key, name in (('t3', 'T3'), ('t2', 'T2'), ('t0', 'T0')):
        rows.append(
            f"  {name}  atom={getattr(extra, key + '_atom_w'):g}  "
            f"com={getattr(extra, key + '_com_w'):g}  "
            f"hard={int(getattr(extra, key + '_clash_hard'))}"
        )
    print(
        '[site_prox_tier] 25 atom / 15 com / 10 none; '
        f'r_min={extra.center_guide_r_min:g}\n' + '\n'.join(rows),
        flush=True,
    )


if __name__ == '__main__':
    _SCHED_EXTRA = _parse_tier_extra()
    _set_defaults_tier3()
    _install_sample_kw_hook()
    _risk._apply_risk_center_grad = _apply_risk_then_tier
    _risk._load_site_prox_and_attach = _attach_and_check
    _banner(_SCHED_EXTRA)
    risk_py = os.path.join(ROOT, 'scripts', 'run_sample_guide_bond_site_prox_risk.py')
    with builtins.open(risk_py, 'r', encoding='utf-8') as f:
        risk_src = f.read()
    risk_ns = {
        '__name__': '__main__',
        '__file__': risk_py,
        '__package__': None,
    }
    exec(compile(risk_src, risk_py, 'exec'), risk_ns)
