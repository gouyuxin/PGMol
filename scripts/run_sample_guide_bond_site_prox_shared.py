#!/usr/bin/env python
"""
位点引导采样：shared 日程（32 / 46 / 61 可视化验证）。

在 `run_sample_guide_bond_site_prox_risk.py` 之上，每个口袋按 risk 档位
拿到中心引导强度 w 后，把 50 步拆成：

  前 25 步  逐原子 hinge（‖x_i−site‖ > r_min 才拉），强度 700（T0 为 0）
  接着 15 步 质心 COM 引导，强度 w（T3=350，T2=150，T0=0）
  最后 10 步 关掉位点引导，让键连成型

r_min 默认 3Å。硬投影默认 T3 开、T2/T0 关（软 clash 仍开）。
`--clash_hard_mode t0t3` 时 T0 与 T3 开、T2 关。
T2 若用 T3 的质心 350 或硬投影开，偏心口袋（46）会穿模或拆团。

用法（仓库根目录）：

  python scripts/run_sample_guide_bond_site_prox_shared.py \\
    --config configs/sampling_guide_bond_site_prox_risk.yml \\
    --model_variant guide_bond \\
    --main_ckpt <ckpt> \\
    --site_ckpt /home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt \\
    --esp_dir /home/gouyuxin/DMDiff/data/crossdocked/esp_grids_pocket10 \\
    --pos_grad_w 350 --start 0 --end 99 \\
    --result_path ./results/bond_scdr1_shared

可选：
  --center_guide_atom_steps 25 --center_guide_com_steps 15 --center_guide_none_steps 10
  --center_guide_atom_w 700 --center_guide_r_min 3.0
  --clash_hard_mode t3    # t3=仅 T3；t0t3=T0+T3；on=全开；off=全关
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

ATOM_W_ON = 700.0


def build_shared_schedule(w, atom_steps=25, com_steps=15, none_steps=10, atom_w=None):
    """引导开时前段固定 ATOM_W_ON，中段用 risk w。"""
    w = float(w or 0.0)
    if atom_w is None:
        atom_w = ATOM_W_ON if w > 0 else 0.0
    else:
        atom_w = float(atom_w) if w > 0 else 0.0
    return [
        {'steps': int(atom_steps), 'mode': 'atom', 'w': float(atom_w)},
        {'steps': int(com_steps), 'mode': 'com', 'w': float(w)},
        {'steps': int(none_steps), 'mode': 'none', 'w': 0.0},
    ]


def clash_hard_for_tier(tier, mode='t3'):
    mode = str(mode or 't3').lower()
    tier = int(tier or 0)
    if mode in ('on', 'all', 'true', '1'):
        return True
    if mode in ('off', 'none', 'false', '0'):
        return False
    if mode in ('t0t3', 't03', 't0+t3'):
        return tier in (0, 3)
    return tier >= 3


def _parse_shared_extra():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--center_guide_atom_steps', type=int, default=25)
    pre.add_argument('--center_guide_com_steps', type=int, default=15)
    pre.add_argument('--center_guide_none_steps', type=int, default=10)
    pre.add_argument('--center_guide_atom_w', type=float, default=None,
                     help=f'前段逐原子强度；默认引导开时 {ATOM_W_ON:g}，T0 为 0')
    pre.add_argument('--center_guide_r_min', type=float, default=3.0,
                     help='逐原子 hinge 半径 Å，超过才拉')
    pre.add_argument('--clash_hard_mode', type=str, default='t3',
                     help='t3=仅 T3（默认，对齐 mode_paflow_bond4_68900）；t0t3=T0 与 T3 开、T2 关；on=一律开；off=一律关')
    known, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def _apply_risk_then_shared(globs, data, data_index=None):
    _ORIG_APPLY(globs, data, data_index=data_index)
    extra = _SCHED_EXTRA
    if extra is None:
        return
    model = globs['model']
    w = float(getattr(model, 'center_grad_w', 0.0) or 0.0)
    info = getattr(model, '_last_center_risk', {}) or {}
    tier = int(info.get('tier', 0) or 0)
    sched = build_shared_schedule(
        w,
        atom_steps=extra.center_guide_atom_steps,
        com_steps=extra.center_guide_com_steps,
        none_steps=extra.center_guide_none_steps,
        atom_w=extra.center_guide_atom_w,
    )
    clash_hard = clash_hard_for_tier(tier, extra.clash_hard_mode)
    model.center_guide_schedule = sched
    model.center_guide_r_min = float(extra.center_guide_r_min)
    model.center_guide_mode = 'com'
    model.center_guide_early_steps = None
    model._shared_clash_hard_project = bool(clash_hard)
    idx_s = '?' if data_index is None else str(data_index)
    tag = info.get('tag', '?')
    print(
        f'[site_prox_shared] idx={idx_s} {tag} risk_w={w:g} → '
        f'{sched[0]["steps"]} atom@{sched[0]["w"]:g} / '
        f'{sched[1]["steps"]} com@{sched[1]["w"]:g} / '
        f'{sched[2]["steps"]} none@0  '
        f'(r_min={model.center_guide_r_min:g}, clash_hard={clash_hard})',
        flush=True,
    )


def _attach_and_check(globs):
    _ORIG_ATTACH(globs)
    model = globs['model']
    sig = inspect.signature(model.sample_guided_flow_VP)
    if 'center_guide_schedule' not in sig.parameters:
        print(
            '[site_prox_shared] WARNING: sample_guided_flow_VP 无 center_guide_schedule 参数；'
            '将尝试 getattr(model, "center_guide_schedule")。请确认模型继承 '
            'molopt_score_model_guide_bond.ScorePosNet3D_guided_flow',
            flush=True,
        )


def _set_defaults_like_shared():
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
    """让采样 batch 把日程和按口袋硬投影传进 sample_guided_flow_VP。"""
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
                '[site_prox_shared] injected center_guide_* into sampling batch kwargs',
                flush=True,
            )
        if _HARD_MARKER in src and '_shared_clash_hard_project' not in src:
            src = src.replace(_HARD_MARKER, _HARD_INJECT, 1)
            print(
                '[site_prox_shared] injected per-pocket clash_hard_project',
                flush=True,
            )
        return io.StringIO(src)

    builtins.open = hooked


if __name__ == '__main__':
    _SCHED_EXTRA = _parse_shared_extra()
    _set_defaults_like_shared()
    _install_sample_kw_hook()
    _risk._apply_risk_center_grad = _apply_risk_then_shared
    _risk._load_site_prox_and_attach = _attach_and_check
    print(
        '[site_prox_shared] 25 atom@700 / 15 com@w / 10 none; '
        f'r_min={_SCHED_EXTRA.center_guide_r_min:g}; '
        f'clash_hard_mode={_SCHED_EXTRA.clash_hard_mode}',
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
