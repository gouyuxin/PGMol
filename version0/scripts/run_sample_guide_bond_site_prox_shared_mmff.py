#!/usr/bin/env python
"""
3F shared 位点日程 + MMFF94 能量引导。

在 `run_sample_guide_bond_site_prox_shared.py` 之上，推理时再减 λ∇E，
E = MMFF94(X) + EvdW(X,Y) + EQ(X,Y)。不重训。

适合 guide_bond4（也适用于继承 sample_guided_flow_VP_shared_mmff 的其它变体）。

用法（仓库根目录）：

  python scripts/run_sample_guide_bond_site_prox_shared_mmff.py \\
    --config configs/sampling_guide_bond_site_prox_risk.yml \\
    --model_variant guide_bond4 \\
    --main_ckpt <ckpt> \\
    --site_ckpt /home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt \\
    --esp_dir /home/gouyuxin/DMDiff/data/crossdocked/esp_grids_pocket10 \\
    --pos_grad_w 350 --mmff_grad_w 1.0 \\
    --start 0 --end 99 \\
    --result_path ./results/bond4_shared_mmff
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
import scripts.run_sample_guide_bond_site_prox_shared as _sh

_MMFF_EXTRA = None
_ORIG_SHARED_APPLY = _sh._apply_risk_then_shared
_ORIG_SHARED_ATTACH = _sh._attach_and_check


def _parse_mmff_extra():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--mmff_grad_w', type=float, default=1.0,
                     help='λ：ODE 步减去 λ∇E；0 关闭（默认 1）')
    pre.add_argument('--mmff_intra_w', type=float, default=1.0)
    pre.add_argument('--mmff_vdw_w', type=float, default=1.0)
    pre.add_argument('--mmff_elec_w', type=float, default=1.0)
    pre.add_argument('--mmff_cutoff', type=float, default=12.0)
    pre.add_argument('--mmff_grad_clip', type=float, default=5.0)
    pre.add_argument('--mmff_target', type=str, default='pred',
                     choices=['pred', 'xt'])
    pre.add_argument('--mmff_start_step', type=int, default=0)
    known, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def _apply_mmff_attrs(model, extra):
    if extra is None:
        return
    model.mmff_grad_w = float(extra.mmff_grad_w)
    model.mmff_intra_w = float(extra.mmff_intra_w)
    model.mmff_vdw_w = float(extra.mmff_vdw_w)
    model.mmff_elec_w = float(extra.mmff_elec_w)
    model.mmff_cutoff = float(extra.mmff_cutoff)
    model.mmff_grad_clip = float(extra.mmff_grad_clip)
    model.mmff_target = str(extra.mmff_target)
    model.mmff_start_step = int(extra.mmff_start_step)


def _apply_shared_then_mmff(globs, data, data_index=None):
    _ORIG_SHARED_APPLY(globs, data, data_index=data_index)
    model = globs['model']
    _apply_mmff_attrs(model, _MMFF_EXTRA)
    idx_s = '?' if data_index is None else str(data_index)
    print(
        f'[site_prox_shared_mmff] idx={idx_s} λ={float(getattr(model, "mmff_grad_w", 0)):g} '
        f'target={getattr(model, "mmff_target", "pred")} '
        f'intra/vdw/q={getattr(model, "mmff_intra_w", 1):g}/'
        f'{getattr(model, "mmff_vdw_w", 1):g}/{getattr(model, "mmff_elec_w", 1):g}',
        flush=True,
    )


def _attach_and_check(globs):
    _ORIG_SHARED_ATTACH(globs)
    model = globs['model']
    _apply_mmff_attrs(model, _MMFF_EXTRA)
    if not hasattr(model, 'sample_guided_flow_VP_shared_mmff'):
        print(
            '[site_prox_shared_mmff] WARNING: 无 sample_guided_flow_VP_shared_mmff，'
            '回退 sample_guided_flow_VP（仍可走 mmff_* kwargs）',
            flush=True,
        )
    sig = inspect.signature(model.sample_guided_flow_VP)
    if 'mmff_grad_w' not in sig.parameters:
        print(
            '[site_prox_shared_mmff] WARNING: sample_guided_flow_VP 无 mmff_grad_w；'
            '请确认模型继承 molopt_score_model_guide_bond.ScorePosNet3D_guided_flow',
            flush=True,
        )


_MMFF_KW = (
    "\n"
    "                'mmff_grad_w': getattr(model, 'mmff_grad_w', 0.0),\n"
    "                'mmff_intra_w': getattr(model, 'mmff_intra_w', 1.0),\n"
    "                'mmff_vdw_w': getattr(model, 'mmff_vdw_w', 1.0),\n"
    "                'mmff_elec_w': getattr(model, 'mmff_elec_w', 1.0),\n"
    "                'mmff_cutoff': getattr(model, 'mmff_cutoff', 12.0),\n"
    "                'mmff_grad_clip': getattr(model, 'mmff_grad_clip', 5.0),\n"
    "                'mmff_target': getattr(model, 'mmff_target', 'pred'),\n"
    "                'mmff_start_step': getattr(model, 'mmff_start_step', 0),"
)
_CALL_OLD = 'r = model.sample_guided_flow_VP('
_CALL_NEW = (
    "r = getattr(model, 'sample_guided_flow_VP_shared_mmff', "
    "model.sample_guided_flow_VP)("
)


def _install_hooks():
    _sh._install_sample_kw_hook()
    shared_open = builtins.open
    target = os.path.abspath(_risk.SAMPLE_PY)

    def hooked(file, mode='r', *args, **kwargs):
        path = file if isinstance(file, (str, bytes, os.PathLike)) else None
        read_text = (
            path is not None
            and os.path.abspath(str(path)) == target
            and 'r' in str(mode)
            and 'b' not in str(mode)
        )
        fh = shared_open(file, mode, *args, **kwargs)
        if not read_text:
            return fh
        src = fh.read()
        if hasattr(fh, 'close'):
            fh.close()
        if "getattr(model, 'mmff_grad_w'" not in src:
            if _sh._KW_MARKER in src:
                src = src.replace(_sh._KW_MARKER, _sh._KW_MARKER + _MMFF_KW, 1)
                print(
                    '[site_prox_shared_mmff] injected mmff_* into sampling batch kwargs',
                    flush=True,
                )
        if _CALL_OLD in src and 'sample_guided_flow_VP_shared_mmff' not in src:
            src = src.replace(_CALL_OLD, _CALL_NEW, 1)
            print(
                '[site_prox_shared_mmff] routing to sample_guided_flow_VP_shared_mmff',
                flush=True,
            )
        return io.StringIO(src)

    builtins.open = hooked


if __name__ == '__main__':
    _MMFF_EXTRA = _parse_mmff_extra()
    _sh._SCHED_EXTRA = _sh._parse_shared_extra()
    _sh._set_defaults_like_shared()
    _install_hooks()
    _risk._apply_risk_center_grad = _apply_shared_then_mmff
    _risk._load_site_prox_and_attach = _attach_and_check
    extra = _sh._SCHED_EXTRA
    print(
        '[site_prox_shared_mmff] 25 atom@700 / 15 com@w / 10 none + MMFF; '
        f'r_min={extra.center_guide_r_min:g}; '
        f'clash_hard_mode={extra.clash_hard_mode}; '
        f'λ={_MMFF_EXTRA.mmff_grad_w:g} target={_MMFF_EXTRA.mmff_target}',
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
