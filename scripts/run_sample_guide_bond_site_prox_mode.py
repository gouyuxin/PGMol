#!/usr/bin/env python
"""ModePAFlow 采样：shared 日程 + 热点占用 + 步长预算。

与 mode_paflow_bond4_68900 相同，模型是简化后的 guide_bond。
T0：mode 叠层（guide/bond 预算、hotspot、QRG、PV）。
T2 / T3：mode 全关，只保留 shared（25 atom@700 / 15 com@w / 10 none）。
硬投影默认仅 T3（`--clash_hard_mode t3`）。

不读 ProLIF。VoteNet 热点只在 T0 上做占用统计，不替换单位点。
`--no_pv_search` 关闭 T0 的 PV；T2/T3 始终关。

  python scripts/run_sample_guide_bond_site_prox_mode.py \\
    --config configs/sampling_guide_bond_site_prox_risk.yml \\
    --model_variant guide_bond \\
    --main_ckpt <简化 guide_bond.pt> \\
    --site_ckpt /home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt \\
    --esp_dir <esp_grids> \\
    --pos_grad_w 350 --start 0 --end 0 \\
    --guide_budget_frac 0.35 --bond_budget_frac 0.15 --hotspot_k 3 \\
    --result_path ./results/mode_paflow
"""
from __future__ import annotations

import argparse
import builtins
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import scripts.run_sample_guide_bond_site_prox_risk as _risk
import scripts.run_sample_guide_bond_site_prox_shared as _shared

_MODE_EXTRA = None


def _parse_mode_extra():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--guide_budget_frac', type=float, default=0.35,
                     help='热点修正不超过该比例乘当前 VP 步范数；0 关闭')
    pre.add_argument('--bond_budget_frac', type=float, default=0.15,
                     help='键长残差修正的步范数比例；0 关闭')
    pre.add_argument('--hotspot_k', type=int, default=3,
                     help='VoteNet 多峰热点数；0 退回单中心')
    pre.add_argument('--hotspot_cutoff', type=float, default=4.0,
                     help='占用向量的距离阈值，单位 Å')
    pre.add_argument('--no_pv_search', action='store_true',
                     help='关闭采样后的提案–验证几何搜索')
    pre.add_argument('--pv_stage_a', type=int, default=4,
                     help='Stage A 多位点展开轮数')
    pre.add_argument('--pv_stage_b', type=int, default=4,
                     help='Stage B 单点细化轮数')
    pre.add_argument('--qrg_budget_frac', type=float, default=0.15,
                     help='最后几步距离残差和蛋白推开各自不超过该比例乘 VP 步范数；0 关闭修正')
    pre.add_argument('--qrg_last_steps', type=int, default=4,
                     help='最后若干步把键型改成后验 argmax，并做预算内的距离残差修正')
    known, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0]] + rest
    return known


def _disable_mode_overlays(model):
    """T2/T3：回到原始 shared，不要 mode 预算 / 热点 / QRG / PV。"""
    model.guide_budget_frac = 0.0
    model.bond_budget_frac = 0.0
    model.hotspot_k = 0
    model.hotspot_cutoff = 4.0
    model.qrg_budget_frac = 0.0
    model.qrg_last_steps = 0
    model.qrg_commit_bonds = False
    model.pv_geom_search = False
    model.pv_config = None


def _apply_mode(globs, data, data_index=None):
    _shared._apply_risk_then_shared(globs, data, data_index=data_index)
    extra = _MODE_EXTRA
    model = globs['model']
    info = getattr(model, '_last_center_risk', {}) or {}
    tier = int(info.get('tier', 0) or 0)
    idx_s = '?' if data_index is None else str(data_index)
    if tier in (2, 3):
        _disable_mode_overlays(model)
        print(
            f'[mode_paflow] idx={idx_s} T{tier} raw shared: mode overlays OFF '
            '(no hotspot/guide_budget/bond_budget/QRG/PV)',
            flush=True,
        )
        return
    model.guide_budget_frac = float(extra.guide_budget_frac)
    model.bond_budget_frac = float(extra.bond_budget_frac)
    model.hotspot_k = int(extra.hotspot_k)
    model.hotspot_cutoff = float(extra.hotspot_cutoff)
    model.qrg_budget_frac = float(extra.qrg_budget_frac)
    model.qrg_last_steps = int(extra.qrg_last_steps)
    model.qrg_commit_bonds = True
    from utils.pv_geom_search import PVConfig
    model.pv_geom_search = not bool(extra.no_pv_search)
    model.pv_config = PVConfig(
        stage_a_rounds=int(extra.pv_stage_a),
        stage_b_rounds=int(extra.pv_stage_b),
    )
    print(
        f'[mode_paflow] idx={idx_s} hotspot_k={model.hotspot_k} '
        f'cutoff={model.hotspot_cutoff:g} '
        f'guide_budget={model.guide_budget_frac:g} '
        f'bond_budget={model.bond_budget_frac:g} '
        f'qrg_budget={model.qrg_budget_frac:g} '
        f'qrg_last_steps={model.qrg_last_steps} '
        f'pv_search={model.pv_geom_search} '
        f'pv_rounds={model.pv_config.stage_a_rounds}/{model.pv_config.stage_b_rounds}',
        flush=True,
    )


if __name__ == '__main__':
    _MODE_EXTRA = _parse_mode_extra()
    _shared._SCHED_EXTRA = _shared._parse_shared_extra()
    if '--model_variant' not in sys.argv:
        sys.argv.extend(['--model_variant', 'guide_bond'])
    if '--main_ckpt' not in sys.argv and '--help' not in sys.argv and '-h' not in sys.argv:
        raise SystemExit(
            '需要 --main_ckpt（本仓库简化 guide_bond 权重）。'
            '采样日程与 mode_paflow_bond4_68900 / _p0 / _p1 相同；'
            '那三次加载的是 guide_bond4 68900.pt，不能直接用于本仓库。'
        )
    _shared._set_defaults_like_shared()
    _shared._install_sample_kw_hook()
    _risk._apply_risk_center_grad = _apply_mode
    _risk._load_site_prox_and_attach = _shared._attach_and_check
    print(
        '[mode_paflow] T0: shared + budgeted hotspot/bond/QRG/PV; '
        'T2/T3: raw shared only (mode off); '
        f'guide_budget={_MODE_EXTRA.guide_budget_frac:g} '
        f'bond_budget={_MODE_EXTRA.bond_budget_frac:g} '
        f'hotspot_k={_MODE_EXTRA.hotspot_k} '
        f'pv_search={not _MODE_EXTRA.no_pv_search}',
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
