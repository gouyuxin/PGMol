#!/usr/bin/env python
"""
基于 bond_site_prox_61_100 同款引导，risk 自适应中心引导强度。

行为（与 61_100 一致的部分）：
  - 初始化：口袋 COM
  - 引导目标：VoteNet + soft 空腔 + site_gap_tau 回推
  - 无 |site−COM| 自适应门控：有 w 就拉
  - 默认不定侧 flip；esp_grad_w=0
  - fallback 阶段默认不设失败上限，直到凑满 num_samples（可用 --limit_fallback_fail 恢复旧上限）

强度日程（--center_grad_schedule）：
  binary（默认）
    risk ON  → w_max；OFF → w_min
    risk = flat OR eccentric；约命中 {32,46,60,61,86}

  tier3（推荐可选项）
    T3：flat 且 dmin_com≤1.6 → w_high（默认 200；仅 61）
    T2：eccentric             → w_mid （默认 40；32、46）
    T0：其余（含 60/86）      → w_min （默认 0）

用法（在 PAFlow_bond4 仓库根目录）：

  PYTHONPATH=/home/gouyuxin/PAFlow_bond4/results/bond_site_prox_61_100:$PYTHONPATH \\
  python .../run_sample_guide_bond_site_prox_risk.py \\
    --esp_dir .../esp_grids_pocket10 \\
    --center_grad_schedule tier3 \\
    --center_grad_w_high 200 --center_grad_w_mid 40 --center_grad_w_min 0 \\
    --pos_grad_w 350 --start 0 --end 99 \\
    --result_path ./results/bond_site_prox_risk_tier3
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

_BOND123 = {
    'guide_bond_plip': 'models.molopt_score_model_guide_bond_plip',
    'guide_bond1': 'models.molopt_score_model_guide_bond1',
    'guide_bond2': 'models.molopt_score_model_guide_bond2',
    'guide_bond3': 'models.molopt_score_model_guide_bond3',
    'guide_bond3_old': 'models.molopt_score_model_guide_bond3_old',
    'guide_bond3plus': 'models.molopt_score_model_guide_bond3plus',
    'guide_bond4': 'models.molopt_score_model_guide_bond4',
    'guide_bond4_l2d': 'models.molopt_score_model_guide_bond4_l2d',
    'bond4_l2d': 'models.molopt_score_model_guide_bond4_l2d',
    'guide_bond4_kan': 'models.molopt_score_model_guide_bond4_kan',
    'bond4_kan': 'models.molopt_score_model_guide_bond4_kan',
    'guide_bond4_vp': 'models.molopt_score_model_guide_bond4_vp',
    'bond4_vp': 'models.molopt_score_model_guide_bond4_vp',
    'guide_bond5': 'models.molopt_score_model_guide_bond5',
    'guide_bond6': 'models.molopt_score_model_guide_bond6',
    'guide_bond7': 'models.molopt_score_model_guide_bond7',
    'guide_bond8': 'models.molopt_score_model_guide_bond8',
    'bond8': 'models.molopt_score_model_guide_bond8',
    'guide_bond9': 'models.molopt_score_model_guide_bond9',
    'bond9': 'models.molopt_score_model_guide_bond9',
    'bond5_dbg1': 'models.molopt_score_model_guide_bond5_dbg1',
    'bond5_dbg2': 'models.molopt_score_model_guide_bond5_dbg2',
    'bond5_dbg3': 'models.molopt_score_model_guide_bond5_dbg3',
    'guide_bond5_dbg1': 'models.molopt_score_model_guide_bond5_dbg1',
    'guide_bond5_dbg2': 'models.molopt_score_model_guide_bond5_dbg2',
    'guide_bond5_dbg3': 'models.molopt_score_model_guide_bond5_dbg3',
    'bond4_dbg1': 'models.molopt_score_model_guide_bond4_dbg1',
    'bond4_dbg2': 'models.molopt_score_model_guide_bond4_dbg2',
    'bond4_dbg3': 'models.molopt_score_model_guide_bond4_dbg3',
    'guide_bond4_dbg1': 'models.molopt_score_model_guide_bond4_dbg1',
    'guide_bond4_dbg2': 'models.molopt_score_model_guide_bond4_dbg2',
    'guide_bond4_dbg3': 'models.molopt_score_model_guide_bond4_dbg3',
    'bond_scdr1': 'models.molopt_score_model_guide_bond_scdr1',
    'bond_scdr2': 'models.molopt_score_model_guide_bond_scdr2',
    'bond_scdr3': 'models.molopt_score_model_guide_bond_scdr3',
    'guide_bond_scdr1': 'models.molopt_score_model_guide_bond_scdr1',
    'guide_bond_scdr2': 'models.molopt_score_model_guide_bond_scdr2',
    'guide_bond_scdr3': 'models.molopt_score_model_guide_bond_scdr3',
}
VARIANT = 'guide_bond_subgraph_geo_fill_hg'
MODULE = 'models.molopt_score_model_guide_bond_subgraph_geo_fill_hg'
SAMPLE_PY = os.path.join(ROOT, 'scripts', 'sample_flow_VP_guide_bond_site_prox.py')
THIS_MOD = 'scripts.run_sample_guide_bond_site_prox_risk'

_PROX_EXTRA = None


def _load_site_prox_and_attach(globs):
    """挂载位点模型为 site_prox_model（不覆盖 compute_sample_init_centers）。"""
    from models.site_votenet_esp import SiteVoteNetESP
    import utils.transforms as trans

    args = globs['args']
    config = globs.get('config')
    model = globs['model']
    device = globs['args'].device
    logger = globs.get('logger')
    sample_cfg = getattr(config, 'sample', None) if config is not None else None

    def _cfg_float(name, default):
        val = getattr(args, name, None)
        if val is None and sample_cfg is not None:
            val = getattr(sample_cfg, name, None)
        return float(default if val is None else val)

    def _cfg_str(name, default):
        val = getattr(args, name, None)
        if val is None and sample_cfg is not None:
            val = getattr(sample_cfg, name, None)
        return str(default if val is None else val)

    schedule = _cfg_str('center_grad_schedule', 'binary').lower()
    if schedule in ('tier', 'tiers', 't3'):
        schedule = 'tier3'
    model.center_grad_schedule = schedule

    w_max = getattr(args, 'center_grad_w_max', None)
    if w_max is None:
        w_max = getattr(args, 'center_grad_w', None)
    if w_max is None or float(w_max) == 0.0:
        w_max = getattr(sample_cfg, 'center_grad_w', 100.0) if sample_cfg else 100.0
    model.center_grad_w_max = float(w_max)
    model.center_grad_w_min = _cfg_float('center_grad_w_min', 0.0)
    model.center_grad_w_high = _cfg_float('center_grad_w_high', 200.0)
    model.center_grad_w_mid = _cfg_float('center_grad_w_mid', 40.0)
    model.center_grad_w = (
        float(model.center_grad_w_high) if schedule == 'tier3'
        else float(model.center_grad_w_max)
    )
    model.center_grad_risk_adaptive = True
    # 与 61_100 一致：有 w 就拉，不做 |site−COM| 门控
    model.site_guide_adaptive = False
    model.side_follow_gate = False

    model.side_gate_flat_eps = _cfg_float('side_gate_flat_eps', 0.25)
    model.side_gate_clearance_off_min = _cfg_float('side_gate_clearance_off_min', 5.0)
    model.side_gate_dmin_com_max = _cfg_float('side_gate_dmin_com_max', 1.6)

    gap = getattr(args, 'site_gap_tau', None)
    if gap is None:
        gap = getattr(sample_cfg, 'site_gap_tau', 2.2) if sample_cfg else 2.2
    model.site_gap_tau = float(gap)

    use_gt = bool(getattr(args, 'use_gt_site', False))
    if use_gt:
        model.site_prox_model = None
        model._guide_site_centers = None
        msg = (
            f'GT COM site_prox ON | schedule={model.center_grad_schedule} '
            f'w_high={model.center_grad_w_high} w_mid={model.center_grad_w_mid} '
            f'w_max={model.center_grad_w_max} w_min={model.center_grad_w_min} | '
            f'site_gap_tau={model.site_gap_tau} | init=pocket COM'
        )
        if logger is not None:
            logger.info(msg)
        print(f'[site_prox_risk] {msg}')
        return

    site_ckpt = getattr(args, 'site_ckpt', None)
    if not site_ckpt and config is not None:
        site_ckpt = getattr(getattr(config, 'model', config), 'site_checkpoint', None)
    if not site_ckpt:
        raise ValueError('需要 --site_ckpt 或 config.model.site_checkpoint（或加 --use_gt_site）')

    ckpt = torch.load(site_ckpt, map_location=device)
    site_cfg = ckpt.get('config', None)
    if site_cfg is None:
        raise ValueError(f'site ckpt 缺少 config: {site_ckpt}')

    protein_featurizer = trans.FeaturizeProteinAtom()
    site_model = SiteVoteNetESP(
        site_cfg, protein_atom_feature_dim=protein_featurizer.feature_dim,
    ).to(device)
    site_model.load_state_dict(ckpt['model'])
    site_model.eval()
    for p in site_model.parameters():
        p.requires_grad_(False)

    mode = str(
        getattr(args, 'site_mode', None)
        or getattr(sample_cfg, 'site_mode', 'single')
        or 'single'
    ).lower()
    pick = str(
        getattr(args, 'site_pick', None)
        or getattr(sample_cfg, 'site_pick', 'best')
        or 'best'
    )
    top_k = int(
        getattr(args, 'site_top_k', None)
        or getattr(sample_cfg, 'site_top_k', 3)
        or 3
    )

    cavity_mode = str(
        getattr(args, 'cavity_mode', None)
        or getattr(sample_cfg, 'cavity_mode', None)
        or 'soft'
    ).lower()
    if cavity_mode in ('option2', 'flip_soft', 'cap'):
        cavity_mode = 'soft'
    if cavity_mode not in ('soft', 'full'):
        raise ValueError(f'未知 cavity_mode={cavity_mode}，可选 soft|full')
    site_model.cavity_project_mode = cavity_mode
    min_off = getattr(args, 'cavity_min_offset', None)
    max_off = getattr(args, 'cavity_max_offset', None)
    if min_off is None:
        min_off = getattr(sample_cfg, 'cavity_side_min_offset', 1.0) if sample_cfg else 1.0
    if max_off is None:
        max_off = getattr(sample_cfg, 'cavity_side_max_offset', 4.0) if sample_cfg else 4.0
    site_model.cavity_side_min_offset = float(min_off)
    site_model.cavity_side_max_offset = float(max_off)

    model.site_prox_model = site_model
    model.site_prox_mode = mode
    model.site_prox_pick = pick
    model.site_prox_top_k = top_k
    if hasattr(model, 'compute_sample_init_centers'):
        try:
            delattr(model, 'compute_sample_init_centers')
        except Exception:
            pass

    model.eval()
    if schedule == 'tier3':
        w_desc = (
            f'schedule=tier3 w_high={model.center_grad_w_high} '
            f'w_mid={model.center_grad_w_mid} w_min={model.center_grad_w_min}'
        )
    else:
        w_desc = (
            f'schedule=binary w_max={model.center_grad_w_max} '
            f'w_min={model.center_grad_w_min}'
        )
    msg = (
        f'SiteProx+risk from {site_ckpt} | '
        f'mode={mode} pick={pick} cavity={cavity_mode} | '
        f'{w_desc} gap_tau={model.site_gap_tau} | '
        f'flat_eps={model.side_gate_flat_eps} '
        f'off_min={model.side_gate_clearance_off_min} '
        f'dmin_max={model.side_gate_dmin_com_max} | '
        f'init=pocket COM (protein)'
    )
    if logger is not None:
        logger.info(msg)
    print(f'[site_prox_risk] {msg}')


def _apply_risk_center_grad(globs, data, data_index=None):
    """每个口袋采样前：按 schedule 设置 center_grad_w。"""
    from utils.cavity_side_constraint import (
        side_risk_flag_for_pocket,
        side_risk_tier_for_pocket,
    )

    model = globs['model']
    logger = globs.get('logger')
    if data_index is not None:
        model._sample_data_index = int(data_index)

    flat_eps = float(getattr(model, 'side_gate_flat_eps', 0.25) or 0.25)
    off_min = float(getattr(model, 'side_gate_clearance_off_min', 5.0) or 5.0)
    dmin_max = float(getattr(model, 'side_gate_dmin_com_max', 1.6) or 1.6)
    schedule = str(getattr(model, 'center_grad_schedule', 'binary') or 'binary').lower()
    w_min = float(getattr(model, 'center_grad_w_min', 0.0) or 0.0)

    if schedule == 'tier3':
        tier, info = side_risk_tier_for_pocket(
            data.protein_pos,
            flat_eps=flat_eps,
            clearance_off_min=off_min,
            dmin_com_max=dmin_max,
        )
        w_high = float(getattr(model, 'center_grad_w_high', 200.0) or 200.0)
        w_mid = float(getattr(model, 'center_grad_w_mid', 40.0) or 40.0)
        if tier == 3:
            w, tag = w_high, 'T3'
        elif tier == 2:
            w, tag = w_mid, 'T2'
        else:
            w, tag = w_min, 'T0'
        on = tier > 0
    else:
        on, info = side_risk_flag_for_pocket(
            data.protein_pos,
            flat_eps=flat_eps,
            clearance_off_min=off_min,
            dmin_com_max=dmin_max,
        )
        w_max = float(getattr(model, 'center_grad_w_max', 100.0) or 100.0)
        w = w_max if on else w_min
        tier = 1 if on else 0
        tag = 'ON' if on else 'OFF'

    model.center_grad_w = float(w)
    model._last_center_risk = {'on': on, 'w': w, 'tier': tier, 'tag': tag, **info}
    idx_s = '?' if data_index is None else str(data_index)
    reason = []
    if info.get('flat'):
        reason.append('flat')
    if info.get('eccentric'):
        reason.append('eccentric')
    reason_s = '+'.join(reason) if reason else 'none'
    msg = (
        f'idx={idx_s} {tag} → center_grad_w={w:g} '
        f'({reason_s}; gap={info["crowd_gap"]:.3f} '
        f'off={info["clearance_off"]:+.2f} dmin_com={info["dmin_com"]:.2f})'
    )
    if logger is not None:
        logger.info(msg)
    print(f'[site_prox_risk] {msg}')


def _set_gt_site_for_data(globs, data, data_index=None):
    _apply_risk_center_grad(globs, data, data_index=data_index)
    model = globs['model']
    args = globs['args']
    if not bool(getattr(args, 'use_gt_site', False)):
        return
    com = data.ligand_pos.mean(dim=0).detach().to(args.device)
    model._guide_site_centers = com
    logger = globs.get('logger')
    msg = f'GT guide site COM = [{com[0].item():.3f}, {com[1].item():.3f}, {com[2].item():.3f}]'
    if logger is not None:
        logger.info(msg)
    print(f'[site_prox_risk] {msg}')


class _InjectNS(dict):
    def __setitem__(self, key, value):
        if key == 'MODEL_VARIANTS' and isinstance(value, dict):
            value = dict(value)
            value.update(_BOND123)
            value[VARIANT] = MODULE
        super().__setitem__(key, value)


def _parse_extra():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--site_ckpt', type=str, default=None)
    pre.add_argument('--main_ckpt', type=str, default=None)
    pre.add_argument('--site_top_k', type=int, default=None)
    pre.add_argument('--site_mode', type=str, default=None, choices=['single', 'multi'])
    pre.add_argument('--site_pick', type=str, default=None, choices=['best', 'k0'])
    pre.add_argument('--use_gt_site', action='store_true', default=False)
    pre.add_argument('--cavity_mode', type=str, default=None, choices=['soft', 'full'])
    pre.add_argument('--cavity_min_offset', type=float, default=None)
    pre.add_argument('--cavity_max_offset', type=float, default=None)
    pre.add_argument('--site_gap_tau', type=float, default=None,
                     help='贴墙回推阈值 Å；默认读 yml（2.2）；0 关闭')
    pre.add_argument(
        '--center_grad_schedule', type=str, default='binary',
        choices=['binary', 'tier3', 'tier', 'tiers', 't3'],
        help='binary=ON/OFF；tier3=T3/T2/T0 三档（推荐）',
    )
    pre.add_argument('--center_grad_w', type=float, default=None,
                     help='兼容旧参数：等价于 --center_grad_w_max')
    pre.add_argument('--center_grad_w_max', type=float, default=100.0,
                     help='binary：risk ON 权重（默认 100）')
    pre.add_argument('--center_grad_w_min', type=float, default=0.0,
                     help='T0 / risk OFF 权重（默认 0）')
    pre.add_argument('--center_grad_w_high', type=float, default=200.0,
                     help='tier3：T3 权重（默认 200，仅挤平口袋如 61）')
    pre.add_argument('--center_grad_w_mid', type=float, default=40.0,
                     help='tier3：T2 权重（默认 40，偏心如 32/46）')
    pre.add_argument('--side_gate_flat_eps', type=float, default=0.25)
    pre.add_argument('--side_gate_clearance_off_min', type=float, default=5.0)
    pre.add_argument('--side_gate_dmin_com_max', type=float, default=1.6)
    pre.add_argument(
        '--limit_fallback_fail', action='store_true', default=False,
        help='恢复 fallback 旧失败上限；默认不设上限直到凑满 num_samples',
    )
    known, rest = pre.parse_known_args()
    if known.center_grad_w is not None and '--center_grad_w_max' not in sys.argv:
        known.center_grad_w_max = float(known.center_grad_w)
    if known.center_grad_schedule in ('tier', 'tiers', 't3'):
        known.center_grad_schedule = 'tier3'
    sys.argv = [sys.argv[0]] + rest
    return known


if __name__ == '__main__':
    extra = _parse_extra()
    import scripts.run_sample_guide_bond_site_prox_risk as self_mod
    self_mod._PROX_EXTRA = extra
    # 包装器（shared_valence / shared_cascade）可改 self_mod.SAMPLE_PY；
    # exec(本文件源码) 会重绑本地 SAMPLE_PY，必须再取回模块上的覆盖值。
    SAMPLE_PY = self_mod.SAMPLE_PY
    print(f'[site_prox_risk] SAMPLE_PY → {SAMPLE_PY}', flush=True)

    if '--model_variant' not in sys.argv:
        sys.argv.extend(['--model_variant', VARIANT])
    if '--config' not in sys.argv:
        sys.argv.extend(['--config', './configs/sampling_guide_bond_site_prox_risk.yml'])
    if '--esp_grad_w' not in sys.argv:
        sys.argv.extend(['--esp_grad_w', '0'])
    if '--center_grad_w' not in sys.argv:
        init_w = (
            float(extra.center_grad_w_high)
            if extra.center_grad_schedule == 'tier3'
            else float(extra.center_grad_w_max)
        )
        sys.argv.extend(['--center_grad_w', str(init_w)])

    with open(SAMPLE_PY, 'r', encoding='utf-8') as f:
        src = f.read()

    ind = '    '

    marker_load = f'{ind}ckpt = torch.load(config.model.checkpoint'
    if marker_load not in src:
        raise RuntimeError('未找到主模型 checkpoint 加载语句，无法注入')
    inject_ckpt = (
        f"{ind}# --- site_prox_risk: override main checkpoint ---\n"
        f"{ind}import {THIS_MOD} as _sp\n"
        f"{ind}_ex = getattr(_sp, '_PROX_EXTRA', None)\n"
        f"{ind}if _ex is not None and getattr(_ex, 'main_ckpt', None):\n"
        f"{ind}    config.model.checkpoint = _ex.main_ckpt\n"
        f"{ind}    print('[site_prox_risk] main ckpt ->', _ex.main_ckpt)\n"
        f"{marker_load}"
    )
    src = src.replace(marker_load, inject_ckpt, 1)

    marker_ok = ind + "logger.info(f'Successfully load the model! {config.model.checkpoint}')"
    if marker_ok not in src:
        raise RuntimeError('未找到 Successfully load the model 日志行，无法注入位点挂载')
    inject_attach = (
        f"{marker_ok}\n"
        f"{ind}import {THIS_MOD} as _sp\n"
        f"{ind}_ex = getattr(_sp, '_PROX_EXTRA', None)\n"
        f"{ind}if _ex is not None:\n"
        f"{ind}    if getattr(_ex, 'site_ckpt', None):\n"
        f"{ind}        args.site_ckpt = _ex.site_ckpt\n"
        f"{ind}    if getattr(_ex, 'site_top_k', None) is not None:\n"
        f"{ind}        args.site_top_k = _ex.site_top_k\n"
        f"{ind}    if getattr(_ex, 'site_mode', None) is not None:\n"
        f"{ind}        args.site_mode = _ex.site_mode\n"
        f"{ind}    if getattr(_ex, 'site_pick', None) is not None:\n"
        f"{ind}        args.site_pick = _ex.site_pick\n"
        f"{ind}    if getattr(_ex, 'use_gt_site', False):\n"
        f"{ind}        args.use_gt_site = True\n"
        f"{ind}    if getattr(_ex, 'cavity_mode', None) is not None:\n"
        f"{ind}        args.cavity_mode = _ex.cavity_mode\n"
        f"{ind}    if getattr(_ex, 'cavity_min_offset', None) is not None:\n"
        f"{ind}        args.cavity_min_offset = _ex.cavity_min_offset\n"
        f"{ind}    if getattr(_ex, 'cavity_max_offset', None) is not None:\n"
        f"{ind}        args.cavity_max_offset = _ex.cavity_max_offset\n"
        f"{ind}    if getattr(_ex, 'site_gap_tau', None) is not None:\n"
        f"{ind}        args.site_gap_tau = _ex.site_gap_tau\n"
        f"{ind}    if getattr(_ex, 'center_grad_schedule', None) is not None:\n"
        f"{ind}        args.center_grad_schedule = _ex.center_grad_schedule\n"
        f"{ind}    if getattr(_ex, 'center_grad_w_max', None) is not None:\n"
        f"{ind}        args.center_grad_w_max = _ex.center_grad_w_max\n"
        f"{ind}    if getattr(_ex, 'center_grad_w_min', None) is not None:\n"
        f"{ind}        args.center_grad_w_min = _ex.center_grad_w_min\n"
        f"{ind}    if getattr(_ex, 'center_grad_w_high', None) is not None:\n"
        f"{ind}        args.center_grad_w_high = _ex.center_grad_w_high\n"
        f"{ind}    if getattr(_ex, 'center_grad_w_mid', None) is not None:\n"
        f"{ind}        args.center_grad_w_mid = _ex.center_grad_w_mid\n"
        f"{ind}    if getattr(_ex, 'center_grad_w', None) is not None:\n"
        f"{ind}        args.center_grad_w = _ex.center_grad_w\n"
        f"{ind}    if getattr(_ex, 'side_gate_flat_eps', None) is not None:\n"
        f"{ind}        args.side_gate_flat_eps = _ex.side_gate_flat_eps\n"
        f"{ind}    if getattr(_ex, 'side_gate_clearance_off_min', None) is not None:\n"
        f"{ind}        args.side_gate_clearance_off_min = _ex.side_gate_clearance_off_min\n"
        f"{ind}    if getattr(_ex, 'side_gate_dmin_com_max', None) is not None:\n"
        f"{ind}        args.side_gate_dmin_com_max = _ex.side_gate_dmin_com_max\n"
        f"{ind}_sp._load_site_prox_and_attach(globals())"
    )
    src = src.replace(marker_ok, inject_attach, 1)


    # fallback：默认不设失败上限，直到凑满 num_samples
    if not getattr(extra, 'limit_fallback_fail', False):
        # lj_safe 里该行是 12 空格缩进
        fb_marker = (
            f"{ind}        max_failures, reconstruct_mol_with_openbabel, "
            f"require_connected, verbose_recon,"
        )
        if fb_marker not in src:
            raise RuntimeError('未找到 fallback 阶段 max_failures 传参，无法取消失败上限')
        src = src.replace(
            fb_marker,
            f"{ind}        10**18, reconstruct_mol_with_openbabel, "
            f"require_connected, verbose_recon,  # fallback 不设失败上限",
            1,
        )
        print('[site_prox_risk] fallback fail limit OFF (until num_samples reached)')
    else:
        print('[site_prox_risk] fallback fail limit ON (--limit_fallback_fail，恢复旧上限)')

    marker_data = f'{ind}    data = test_set[i]'
    if marker_data not in src:
        raise RuntimeError('未找到 data = test_set[i]，无法注入 risk 门控')
    inject_gt = (
        f"{marker_data}\n"
        f"{ind}    import {THIS_MOD} as _sp\n"
        f"{ind}    _sp._set_gt_site_for_data(globals(), data, data_index=i)"
    )
    src = src.replace(marker_data, inject_gt, 1)

    try:
        compile(src, SAMPLE_PY, 'exec')
    except SyntaxError as e:
        raise RuntimeError(f'site_prox_risk 注入后采样脚本语法错误: {e}') from e

    globs = _InjectNS()
    globs['__name__'] = '__main__'
    globs['__file__'] = SAMPLE_PY
    globs['__package__'] = None
    exec(compile(src, SAMPLE_PY, 'exec'), globs)
