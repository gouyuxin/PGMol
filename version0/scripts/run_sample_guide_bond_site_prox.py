#!/usr/bin/env python
"""
原版 guide_bond + 位点预测中心引导（center_prox）+ 空腔定侧。

目标：多数口袋照常；位点明显偏离 COM 的口袋（如 46/58/61）拉向位点，
并用与位点模型相同的空腔平面（含 ESP）把分子翻到正确一侧。

用法：
  python scripts/run_sample_guide_bond_site_prox.py \\
    --config configs/sampling_guide_bond_site_prox.yml \\
    --site_ckpt .../20000.pt --main_ckpt .../xxx.pt \\
    --esp_dir /home/gouyuxin/DMDiff/data/crossdocked/esp_grids_pocket10 \\
    --center_grad_w 10 --pos_grad_w 350 \\
    --start 61 --end 61 --result_path ./results/bond_site_prox_61

诊断：--use_gt_site 用参考配体 COM 作引导目标；位点模型仍可用于定侧平面。
定侧默认关；需要时加 --side_flip_molecule（建议同时 --esp_dir）。
定侧默认跟随自适应门控（门控关则不翻）；要独立扰动加 --no_side_follow_gate。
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

_PROX_EXTRA = None


def _attach_cavity_side_from_site(model, site_model, enable_flip=True, enable_hard=False):
    """
    把位点模型同款空腔平面（含 ESP tie-break）挂到主模型，供定侧 flip/project。
    原版 guide_bond 本身没有 build_cavity_planes。
    """
    import types

    def build_cavity_planes(
        self, protein_pos, batch_protein,
        protein_filenames=None, esp_cache=None, num_graphs=None,
    ):
        sm = getattr(self, 'site_prox_model', None)
        if sm is None:
            raise RuntimeError('site_prox_model missing for cavity planes')
        if num_graphs is None:
            num_graphs = int(batch_protein.max().item()) + 1
        device = protein_pos.device
        pcs = protein_pos.new_zeros(num_graphs, 3)
        ns = protein_pos.new_zeros(num_graphs, 3)
        fns = None
        if protein_filenames is not None:
            fns = [protein_filenames] if isinstance(protein_filenames, str) else list(protein_filenames)
        for g in range(num_graphs):
            m = batch_protein == g
            if not m.any():
                ns[g, 2] = 1.0
                continue
            prot_g = protein_pos[m]
            origin = spacing = grid = None
            if esp_cache is not None and fns is not None and g < len(fns):
                pack = esp_cache.get_torch(fns[g], device)
                if pack is not None:
                    origin, spacing, grid, _, _ = pack
            try:
                pc, n_cav = sm._cavity_plane(
                    prot_g, origin=origin, spacing=spacing, grid=grid)
            except Exception:
                pc = prot_g.mean(dim=0)
                n_cav = protein_pos.new_tensor([0.0, 0.0, 1.0])
            pcs[g] = pc
            ns[g] = n_cav / (n_cav.norm() + 1e-8)
        return pcs, ns

    model.build_cavity_planes = types.MethodType(build_cavity_planes, model)
    model.side_flip_molecule = bool(enable_flip)
    model.side_hard_project = bool(enable_hard)
    model.side_project_every_step = False
    if getattr(model, 'side_grad_w', None) is None:
        model.side_grad_w = 0.0
    if getattr(model, 'side_margin', None) is None:
        model.side_margin = 1.0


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

    # 中心引导权重
    cgw = getattr(args, 'center_grad_w', None)
    if cgw is None or float(cgw) == 0.0:
        cgw = getattr(sample_cfg, 'center_grad_w', 10.0) if sample_cfg else 10.0
    model.center_grad_w = float(cgw)

    # 间隙回推
    gap = getattr(args, 'site_gap_tau', None)
    if gap is None:
        gap = getattr(sample_cfg, 'site_gap_tau', 2.2) if sample_cfg else 2.2
    model.site_gap_tau = float(gap)

    # 自适应门控：位点明显偏离 COM 且不贴墙才引导
    adaptive = getattr(args, 'site_guide_adaptive', None)
    if adaptive is None:
        adaptive = getattr(sample_cfg, 'site_guide_adaptive', True) if sample_cfg else True
    model.site_guide_adaptive = bool(adaptive)
    min_off = getattr(args, 'site_guide_min_offset', None)
    if min_off is None:
        min_off = getattr(sample_cfg, 'site_guide_min_offset', 2.0) if sample_cfg else 2.0
    model.site_guide_min_offset = float(min_off)

    # 定侧是否跟随自适应门控（默认 True：正常口袋不定侧扰动）
    follow = getattr(args, 'side_follow_gate', None)
    if follow is None:
        follow = getattr(sample_cfg, 'side_follow_gate', True) if sample_cfg else True
    if bool(getattr(args, 'no_side_follow_gate', False)):
        follow = False
    model.side_follow_gate = bool(follow)

    # 定侧：默认关；需显式 --side_flip_molecule 或 yml 打开
    enable_flip = False
    if bool(getattr(args, 'no_side_flip_molecule', False)):
        enable_flip = False
    elif bool(getattr(args, 'side_flip_molecule', False)):
        enable_flip = True
    elif sample_cfg is not None and getattr(sample_cfg, 'side_flip_molecule', None) is not None:
        enable_flip = bool(sample_cfg.side_flip_molecule)
    enable_hard = bool(getattr(args, 'side_hard_project', False))
    if not enable_hard and sample_cfg is not None:
        enable_hard = bool(getattr(sample_cfg, 'side_hard_project', False))

    use_gt = bool(getattr(args, 'use_gt_site', False))
    site_ckpt = getattr(args, 'site_ckpt', None)
    if not site_ckpt and config is not None:
        site_ckpt = getattr(getattr(config, 'model', config), 'site_checkpoint', None)

    if use_gt and not site_ckpt:
        model.site_prox_model = None
        model._guide_site_centers = None
        msg = (
            f'GT COM site_prox ON（无 site_ckpt，不定侧平面）| '
            f'center_grad_w={model.center_grad_w} | init=pocket COM'
        )
        if logger is not None:
            logger.info(msg)
        print(f'[site_prox] {msg}')
        return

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
    min_cavity = getattr(args, 'cavity_min_offset', None)
    max_cavity = getattr(args, 'cavity_max_offset', None)
    if min_cavity is None:
        min_cavity = getattr(sample_cfg, 'cavity_side_min_offset', 1.0) if sample_cfg else 1.0
    if max_cavity is None:
        max_cavity = getattr(sample_cfg, 'cavity_side_max_offset', 4.0) if sample_cfg else 4.0
    site_model.cavity_side_min_offset = float(min_cavity)
    site_model.cavity_side_max_offset = float(max_cavity)

    model.site_prox_model = site_model
    model.site_prox_mode = mode
    model.site_prox_pick = pick
    model.site_prox_top_k = top_k
    if use_gt:
        # 引导目标用 GT COM；位点模型仍用于空腔定侧平面
        model._guide_site_centers = None

    # 关键：不要挂 compute_sample_init_centers，否则会变成位点系初始化
    if hasattr(model, 'compute_sample_init_centers'):
        try:
            delattr(model, 'compute_sample_init_centers')
        except Exception:
            pass

    _attach_cavity_side_from_site(
        model, site_model, enable_flip=enable_flip, enable_hard=enable_hard,
    )

    model.eval()
    msg = (
        f'SiteProx attached from {site_ckpt} | '
        f'mode={mode} pick={pick} cavity={cavity_mode} | '
        f'center_grad_w={model.center_grad_w} gap_tau={model.site_gap_tau} | '
        f'adaptive={model.site_guide_adaptive} min_off={model.site_guide_min_offset} | '
        f'side_flip={enable_flip} side_hard={enable_hard} '
        f'side_follow_gate={model.side_follow_gate} | '
        f'gt_site={use_gt} | init=pocket COM (protein)'
    )
    if logger is not None:
        logger.info(msg)
    print(f'[site_prox] {msg}')


def _set_gt_site_for_data(globs, data):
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
    print(f'[site_prox] {msg}')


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
    pre.add_argument('--center_grad_w', type=float, default=None,
                     help='中心引导权重；默认读 yml（10）')
    pre.add_argument(
        '--site_guide_adaptive', action='store_true', default=None,
        help='开启自适应门控（默认开）：仅当位点偏离 COM 且不贴墙时引导',
    )
    pre.add_argument(
        '--no_site_guide_adaptive', action='store_true', default=False,
        help='关闭自适应：所有口袋都做中心引导',
    )
    pre.add_argument(
        '--site_guide_min_offset', type=float, default=None,
        help='自适应：|site−pocket_COM| 低于该 Å 则关引导（默认 2.0）',
    )
    pre.add_argument(
        '--side_follow_gate', action='store_true', default=None,
        help='定侧跟随自适应门控（默认开）：门控关则不 flip/project',
    )
    pre.add_argument(
        '--no_side_follow_gate', action='store_true', default=False,
        help='定侧独立于门控：只要开了 --side_flip_molecule 就始终翻',
    )
    known, rest = pre.parse_known_args()
    if known.no_site_guide_adaptive:
        known.site_guide_adaptive = False
    elif known.site_guide_adaptive is None:
        known.site_guide_adaptive = None  # 交给 yml/默认 True
    if known.no_side_follow_gate:
        known.side_follow_gate = False
    elif known.side_follow_gate is None:
        known.side_follow_gate = None  # yml/默认 True
    sys.argv = [sys.argv[0]] + rest
    return known


if __name__ == '__main__':
    extra = _parse_extra()
    import scripts.run_sample_guide_bond_site_prox as self_mod
    self_mod._PROX_EXTRA = extra

    if '--model_variant' not in sys.argv:
        sys.argv.extend(['--model_variant', VARIANT])
    if '--config' not in sys.argv:
        sys.argv.extend(['--config', './configs/sampling_guide_bond_site_prox.yml'])
    if '--esp_grad_w' not in sys.argv:
        sys.argv.extend(['--esp_grad_w', '0'])
    # 把 center_grad_w 传给采样后端（若用户/yml 有值）
    if '--center_grad_w' not in sys.argv:
        cgw = extra.center_grad_w
        if cgw is None:
            cgw = 10.0
        sys.argv.extend(['--center_grad_w', str(cgw)])
    # 默认不开定侧翻面；需要时显式加 --side_flip_molecule（并带 --esp_dir）
    # if (
    #     '--side_flip_molecule' not in sys.argv
    #     and '--no_side_flip_molecule' not in sys.argv
    # ):
    #     sys.argv.append('--side_flip_molecule')

    with open(SAMPLE_PY, 'r', encoding='utf-8') as f:
        src = f.read()

    ind = '    '

    marker_load = f'{ind}ckpt = torch.load(config.model.checkpoint'
    if marker_load not in src:
        raise RuntimeError('未找到主模型 checkpoint 加载语句，无法注入')
    inject_ckpt = (
        f"{ind}# --- site_prox: override main checkpoint ---\n"
        f"{ind}import scripts.run_sample_guide_bond_site_prox as _sp\n"
        f"{ind}_ex = getattr(_sp, '_PROX_EXTRA', None)\n"
        f"{ind}if _ex is not None and getattr(_ex, 'main_ckpt', None):\n"
        f"{ind}    config.model.checkpoint = _ex.main_ckpt\n"
        f"{ind}    print('[site_prox] main ckpt ->', _ex.main_ckpt)\n"
        f"{marker_load}"
    )
    src = src.replace(marker_load, inject_ckpt, 1)

    marker_ok = ind + "logger.info(f'Successfully load the model! {config.model.checkpoint}')"
    if marker_ok not in src:
        raise RuntimeError('未找到 Successfully load the model 日志行，无法注入位点挂载')
    inject_attach = (
        f"{marker_ok}\n"
        f"{ind}import scripts.run_sample_guide_bond_site_prox as _sp\n"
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
        f"{ind}    if getattr(_ex, 'center_grad_w', None) is not None:\n"
        f"{ind}        args.center_grad_w = _ex.center_grad_w\n"
        f"{ind}    if getattr(_ex, 'site_guide_adaptive', None) is not None:\n"
        f"{ind}        args.site_guide_adaptive = _ex.site_guide_adaptive\n"
        f"{ind}    if getattr(_ex, 'site_guide_min_offset', None) is not None:\n"
        f"{ind}        args.site_guide_min_offset = _ex.site_guide_min_offset\n"
        f"{ind}    if getattr(_ex, 'side_follow_gate', None) is not None:\n"
        f"{ind}        args.side_follow_gate = _ex.side_follow_gate\n"
        f"{ind}    if getattr(_ex, 'no_side_follow_gate', False):\n"
        f"{ind}        args.no_side_follow_gate = True\n"
        f"{ind}_sp._load_site_prox_and_attach(globals())"
    )
    src = src.replace(marker_ok, inject_attach, 1)

    marker_data = f'{ind}    data = test_set[i]'
    if marker_data not in src:
        raise RuntimeError('未找到 data = test_set[i]，无法注入 GT site')
    inject_gt = (
        f"{marker_data}\n"
        f"{ind}    import scripts.run_sample_guide_bond_site_prox as _sp\n"
        f"{ind}    _sp._set_gt_site_for_data(globals(), data)"
    )
    src = src.replace(marker_data, inject_gt, 1)

    try:
        compile(src, SAMPLE_PY, 'exec')
    except SyntaxError as e:
        raise RuntimeError(f'site_prox 注入后采样脚本语法错误: {e}') from e

    globs = _InjectNS()
    globs['__name__'] = '__main__'
    globs['__file__'] = SAMPLE_PY
    globs['__package__'] = None
    exec(compile(src, SAMPLE_PY, 'exec'), globs)
