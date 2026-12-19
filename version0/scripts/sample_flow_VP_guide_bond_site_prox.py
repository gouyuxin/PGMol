"""
bond7 引导采样后端（site_prox / site_prox_risk 入口注入本文件）。
不要直接调用；请用：
  python scripts/run_sample_guide_bond_site_prox.py
  python scripts/run_sample_guide_bond_site_prox_risk.py
原版无位点引导仍用 scripts/sample_flow_VP_guide_bond_lj_safe.py。

相对原脚本：
- edge 阶段改用 reconstruct_from_generated_with_edges_safe
  （fix_aromatic 穷举加帽，避免坏分子组合爆炸假死）
- 新增 --max_strict_atoms / --max_recon_permutations /
  --max_recon_actions / --skip_strict_aromatic_fix
- 每批打印 success/fail，避免误以为卡住
- 采样 batch 若出现 multinomial 概率 nan/inf/<0：跳过该批，**不计入**失败总数；其他 RuntimeError 仍计失败
"""
import argparse
import inspect
import importlib
import os
import shutil
import time
import sys
import pickle

import numpy as np
import torch

# Ada (sm_89) + torch1.11/cuda11.3：禁用 CUDA JIT fusion，避免 HypergraphConv/GAT softmax NVRTC 报错
try:
    torch._C._jit_override_can_fuse_on_cpu(False)
    torch._C._jit_override_can_fuse_on_gpu(False)
except Exception:
    pass

from torch_geometric.data import Batch
from torch_geometric.transforms import Compose
from torch_scatter import scatter_sum
from tqdm.auto import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.misc as misc
import utils.transforms as trans
from datasets import get_dataset
from sample_atom_num import predict_atom_num
from datasets.pl_data import FOLLOW_BATCH
from utils.evaluation import atom_num
from utils import data as utils_data
from utils.sample_utils import (
    unbatch_data,
    decode_data_discrete_ligand,
    MolReconsError,
)
from utils.sample_utils_safe_recon import reconstruct_from_generated_with_edges_safe
from models.common import add_batch_global_protein_residue_id
from utils import reconstruct
from rdkit import Chem

# 由 CLI 注入，供 reconstruct_mol_with_edges 使用
_SAFE_RECON_KWARGS = {
    'max_strict_atoms': 8,
    'max_permutations': 256,
    'max_actions_per_perm': 64,
    'skip_strict_aromatic_fix': False,
}


MODEL_VARIANTS = {
    'guide_bond': 'models.molopt_score_model_guide_bond',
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
    'guide_bond_subgraph': 'models.molopt_score_model_guide_bond_subgraph',
    'guide_bond_subgraph_atom': 'models.molopt_score_model_guide_bond_subgraph_atom',
    'guide_bond_binddm': 'models.molopt_score_model_guide_bond_binddm',
    'guide_bond_subgraph_geo_fill': 'models.molopt_score_model_guide_bond_subgraph_geo_fill',
    'guide_bond_subgraph_geo_fill_hg': 'models.molopt_score_model_guide_bond_subgraph_geo_fill_hg',
    'guide_bond_subgraph_geo_fill_pp': 'models.molopt_score_model_guide_bond_subgraph_geo_fill_pp',
    'guide_bond_pair': 'models.molopt_score_model_guide_bond_pair',
    'guide_bond_pair1': 'models.molopt_score_model_guide_bond_pair1',
    'guide_bond_pair1_slot': 'models.molopt_score_model_guide_bond_pair1_slot',
    'guide_bond_pair2': 'models.molopt_score_model_guide_bond_pair2',
    'guide_bond_pair2_slot': 'models.molopt_score_model_guide_bond_pair2_slot',
    'guide_bond_pair3': 'models.molopt_score_model_guide_bond_pair3',
    'guide_bond_pair3_slot': 'models.molopt_score_model_guide_bond_pair3_slot',
    'guide_bond_pair_slot': 'models.molopt_score_model_guide_bond_pair_slot',
    'guide_bond_ep': 'models.molopt_score_model_guide_bond_ep',
    'guide_bond_guide': 'models.molopt_score_model_guide_bond_guide',
    'guide_bond_vp': 'models.molopt_score_model_guide_bond_vp',
    'guide_bond_vp_absorb': 'models.molopt_score_model_guide_bond_vp_absorb',
    'guide_bond_side': 'models.molopt_score_model_guide_bond_side',
    'bond_lj': 'models.molopt_score_model_guide_bond_lj',
    'bond_lj_side': 'models.molopt_score_model_guide_bond_lj_side',
}


def build_model_class(variant: str):
    if variant not in MODEL_VARIANTS:
        raise ValueError(f'Unknown --model_variant={variant}, choose from {list(MODEL_VARIANTS)}')
    mod_name = MODEL_VARIANTS[variant]
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as e:
        raise ValueError(
            f'Failed to import model for variant={variant!r} ({mod_name}): {e}'
        ) from e
    if not hasattr(mod, 'ScorePosNet3D_guided_flow'):
        raise ValueError(f'{mod_name} has no ScorePosNet3D_guided_flow')
    return mod.ScorePosNet3D_guided_flow


def pad_mols_to_num_samples(mols, num_samples):
    mols = list(mols)
    while len(mols) < num_samples:
        mols.append(None)
    return mols[:num_samples]


def _to_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def reconstruct_mol_with_edges(output_mol, verbose=True, require_connected=True):
    mol_info = decode_data_discrete_ligand(
        pred_info=output_mol['pred'],
        edge_index=output_mol['edge_index'],
        include_bond=True,
        ligand_atom_mode='add_aromatic',
        num_bond_classes=len(utils_data.BOND_TYPES),
    )
    try:
        mol = reconstruct_from_generated_with_edges_safe(
            mol_info, add_edge='predicted', **_SAFE_RECON_KWARGS)
        smiles = Chem.MolToSmiles(mol)
        if require_connected and '.' in smiles:
            if verbose:
                print(f'[edge/fragment] {smiles}')
            return None
        if verbose:
            print(f'[edge] {smiles}')
        return mol
    except MolReconsError:
        if verbose:
            print('[edge] MolReconsError')
        return None


def reconstruct_mol_with_openbabel(output_mol, verbose=True, require_connected=True):
    v_cls = _to_numpy(output_mol['pred'][0]).reshape(-1)
    pos = _to_numpy(output_mol['pred'][1]).astype(np.float64)
    pred_atom_type = trans.get_atomic_number_from_index(v_cls, mode='add_aromatic')
    try:
        pred_aromatic = trans.is_aromatic_from_index(v_cls, mode='add_aromatic')
        mol = reconstruct.reconstruct_from_generated(pos, pred_atom_type, pred_aromatic)
        smiles = Chem.MolToSmiles(mol)
        if require_connected and '.' in smiles:
            if verbose:
                print(f'[fallback/fragment] {smiles}')
            return None
        if verbose:
            print(f'[fallback] {smiles}')
        return mol
    except reconstruct.MolReconsError:
        return None


def _append_vp_sample_preds(
    k, ligand_cum_atoms, ligand_pos_array, ligand_v_array,
    ligand_pos_traj, ligand_v_traj, ligand_v0_traj, ligand_vt_traj, exp_atom_traj,
    exp_last, all_pred_lists,
):
    (
        all_pred_pos, all_pred_v, all_pred_exp,
        all_pred_pos_traj, all_pred_v_traj, all_pred_exp_traj,
        all_pred_v0_traj, all_pred_vt_traj, all_pred_exp_atom_traj,
    ) = all_pred_lists

    sl = slice(ligand_cum_atoms[k], ligand_cum_atoms[k + 1])
    all_pred_pos.append(ligand_pos_array[sl])

    step_pos = []
    for p in ligand_pos_traj:
        p_array = p.cpu().numpy().astype(np.float64)
        step_pos.append(p_array[sl])
    all_pred_pos_traj.append(np.stack(step_pos))

    all_pred_v.append(ligand_v_array[sl])

    def _one_sample_v_traj(v_traj):
        steps = []
        for v in v_traj:
            steps.append(v.cpu().numpy()[sl])
        return np.stack(steps)

    all_pred_v_traj.append(_one_sample_v_traj(ligand_v_traj))
    all_pred_v0_traj.append(_one_sample_v_traj(ligand_v0_traj))
    all_pred_vt_traj.append(_one_sample_v_traj(ligand_vt_traj))
    if len(exp_atom_traj) > 0:
        all_pred_exp_atom_traj.append(_one_sample_v_traj(exp_atom_traj))

    if exp_last is not None:
        all_pred_exp.append(
            exp_last[sl] if exp_last.shape[0] == ligand_cum_atoms[-1] else exp_last
        )


def _prepare_batch_ligand(
    sample_num_atoms, n_data, device, data, batch, current_i,
    pocket_info=None, atom_predictor_ckpt=None, atom_num_std=None,
):
    if sample_num_atoms == 'prior':
        pocket_size = atom_num.get_space_size(data.protein_pos.detach().cpu().numpy())
        ligand_num_atoms = [
            atom_num.sample_atom_num(pocket_size).astype(int) for _ in range(n_data)
        ]
        batch_ligand = torch.repeat_interleave(
            torch.arange(n_data), torch.tensor(ligand_num_atoms)
        ).to(device)
    elif sample_num_atoms == 'range':
        ligand_num_atoms = list(range(current_i + 1, current_i + n_data + 1))
        batch_ligand = torch.repeat_interleave(
            torch.arange(n_data), torch.tensor(ligand_num_atoms)
        ).to(device)
    elif sample_num_atoms == 'ref':
        batch_ligand = batch.ligand_element_batch
        ligand_num_atoms = scatter_sum(
            torch.ones_like(batch_ligand), batch_ligand, dim=0
        ).tolist()
    elif sample_num_atoms == 'predict':
        ligand_num_atoms = predict_atom_num(
            pocket_info, device, atom_predictor_ckpt, n_data, atom_num_std
        )
        batch_ligand = torch.repeat_interleave(
            torch.arange(n_data), torch.tensor(ligand_num_atoms)
        ).to(device)
    else:
        raise ValueError(f'Unsupported sample_num_atoms: {sample_num_atoms}')
    return batch_ligand, ligand_num_atoms


def _run_sampling_batch(
    model, data, batch_size, device, current_i,
    num_steps, pos_only, center_pos_mode, sample_num_atoms, noise,
    pocket_info, atom_predictor_ckpt, atom_num_std, pos_grad_w, v_grad_w, edge_grad_w,
    bond_guide_mode, bond_len_grad_w, bond_len_min_d, bond_len_max_d,
    clash_grad_w, burial_grad_w, clash_cutoff, burial_r_max, clash_grad_clip,
    clash_hard_project=None,
    esp_cache=None, esp_grad_w=0.0, ligand_atom_mode='add_aromatic',
    ed_cache=None, ed_grad_w=0.0,
    side_grad_w=None, side_margin=None,
    side_hard_project=None, side_flip_molecule=None, side_project_every_step=None,
):
    batch = Batch.from_data_list(
        [data.clone() for _ in range(batch_size)], follow_batch=FOLLOW_BATCH
    ).to(device)
    add_batch_global_protein_residue_id(batch)

    batch_protein = batch.protein_element_batch
    batch_ligand, ligand_num_atoms = _prepare_batch_ligand(
        sample_num_atoms, batch_size, device, data, batch, current_i,
        pocket_info=pocket_info,
        atom_predictor_ckpt=atom_predictor_ckpt,
        atom_num_std=atom_num_std,
    )

    fn = getattr(data, 'protein_filename', None)
    if isinstance(fn, (bytes, bytearray)):
        fn = fn.decode()
    protein_filenames = [fn] * batch_size if fn is not None else None

    r = model.sample_guided_flow_VP(
        protein_pos=batch.protein_pos,
        protein_v=batch.protein_atom_feature.float(),
        batch_protein=batch_protein,
        batch_ligand=batch_ligand,
        ligand_num_atoms=ligand_num_atoms,
        num_steps=num_steps,
        pos_only=pos_only,
        center_pos_mode=center_pos_mode,
        noise=noise,
        pos_grad_w=pos_grad_w,
        v_grad_w=v_grad_w,
        **({
            k: v for k, v in {
                'edge_grad_w': edge_grad_w,
                'bond_guide_mode': bond_guide_mode,
                'bond_len_grad_w': bond_len_grad_w,
                'bond_len_min_d': bond_len_min_d,
                'bond_len_max_d': bond_len_max_d,
                'clash_grad_w': clash_grad_w,
                'burial_grad_w': burial_grad_w,
                'clash_cutoff': clash_cutoff,
                'burial_r_max': burial_r_max,
                'clash_grad_clip': clash_grad_clip,
        'clash_hard_project': clash_hard_project,
                'esp_cache': esp_cache,
                'protein_filenames': protein_filenames,
                'esp_grad_w': esp_grad_w,
                'ed_cache': ed_cache,
                'ed_grad_w': ed_grad_w,
                'ligand_atom_mode': ligand_atom_mode,
                'side_grad_w': side_grad_w,
                'side_margin': side_margin,
                'side_hard_project': side_hard_project,
                'side_flip_molecule': side_flip_molecule,
                'side_project_every_step': side_project_every_step,
                'center_grad_w': getattr(model, 'center_grad_w', None),
                'guide_budget_frac': getattr(model, 'guide_budget_frac', None),
                'bond_budget_frac': getattr(model, 'bond_budget_frac', None),
                'qrg_budget_frac': getattr(model, 'qrg_budget_frac', None),
                'qrg_last_steps': getattr(model, 'qrg_last_steps', 0),
                'qrg_commit_bonds': getattr(model, 'qrg_commit_bonds', True),
                'hotspot_k': getattr(model, 'hotspot_k', 0),
                'hotspot_cutoff': getattr(model, 'hotspot_cutoff', 4.0),
            }.items()
            if k in inspect.signature(model.sample_guided_flow_VP).parameters
        }),
        protein_element=getattr(batch, 'protein_element', None),
        protein_residue_id_global=getattr(batch, 'protein_residue_id_global', None),
        protein_atom_name=getattr(batch, 'protein_atom_name', None),
    )

    results = {
        key: [v.cpu() for v in value if v is not None]
        for key, value in r.items()
    }
    outputs_list = unbatch_data(results, batch_size, include_bond=True)

    ligand_num_atoms = r['ligand_num_atoms'].tolist()
    ligand_cum_atoms = np.cumsum([0] + ligand_num_atoms)
    exp_traj = r['exp_traj']
    exp_last = exp_traj[-1].cpu().numpy() if len(exp_traj) > 0 else None

    batch_data = {
        'outputs_list': outputs_list,
        'ligand_cum_atoms': ligand_cum_atoms,
        'ligand_pos_array': r['pos'].cpu().numpy().astype(np.float64),
        'ligand_v_array': r['v'].cpu().numpy(),
        'ligand_pos_traj': r['pos_traj'],
        'ligand_v_traj': r['v_traj'],
        'ligand_v0_traj': r['v0_traj'],
        'ligand_vt_traj': r['vt_traj'],
        'exp_atom_traj': r['exp_atom_traj'],
        'exp_traj': exp_traj,
        'exp_last': exp_last,
        'protein_pos': batch.protein_pos.detach().cpu(),
        'protein_batch': batch.protein_element_batch.detach().cpu(),
        'protein_z': _protein_atomic_numbers(batch).detach().cpu().long(),
    }
    rec = getattr(model, '_last_mode_record', None)
    if rec is not None and rec.get('occupancy') is not None:
        occ = rec['occupancy']
        batch_data['mode_occupancy'] = [occ[i].numpy() for i in range(occ.shape[0])]
        batch_data['mode_assign'] = rec['assign'].tolist()
    return batch, batch_data


def _protein_atomic_numbers(batch):
    from models.lj_physics import resolve_protein_atomic_numbers
    return resolve_protein_atomic_numbers(
        batch.protein_atom_feature.float(),
        getattr(batch, 'protein_element', None),
    )


def _maybe_pv_refine(model, output_mol, batch_data, k, ligand_atom_mode, verbose_recon):
    """采样结束、重建之前。模型属性 pv_geom_search 为假时不改分子。"""
    if not getattr(model, 'pv_geom_search', False):
        return None
    from utils.pv_geom_search import PVConfig, refine_output_mol
    config = getattr(model, 'pv_config', None) or PVConfig()
    protein_pos = protein_z = None
    prot_batch = batch_data.get('protein_batch')
    if prot_batch is not None and batch_data.get('protein_pos') is not None:
        sel = prot_batch == k
        protein_pos = batch_data['protein_pos'][sel]
        protein_z = batch_data['protein_z'][sel]
    try:
        _, info = refine_output_mol(
            output_mol, ligand_atom_mode=ligand_atom_mode, config=config,
            protein_pos=protein_pos, protein_z=protein_z,
        )
    except Exception as exc:
        if verbose_recon:
            print(f'[pv-skip] {type(exc).__name__}: {exc}', flush=True)
        return None
    sl = slice(
        int(batch_data['ligand_cum_atoms'][k]),
        int(batch_data['ligand_cum_atoms'][k + 1]),
    )
    batch_data['ligand_pos_array'][sl] = (
        output_mol['pred'][1].detach().cpu().numpy().astype(np.float64)
    )
    if verbose_recon and info.get('loss_before') is not None:
        print(
            f"[pv] loss {info['loss_before']:.0f}->{info['loss_after']:.0f} "
            f"{info['detail_before']}->{info['detail_after']} "
            f"bond_edits={info.get('n_bond_edits', 0)}",
            flush=True,
        )
    return info


def _run_recon_phase(
    model, data, num_samples, batch_size, device,
    num_steps, pos_only, center_pos_mode, sample_num_atoms, noise,
    pocket_info, atom_predictor_ckpt, atom_num_std, pos_grad_w, v_grad_w, edge_grad_w,
    bond_guide_mode, bond_len_grad_w, bond_len_min_d, bond_len_max_d,
    clash_grad_w, burial_grad_w, clash_cutoff, burial_r_max, clash_grad_clip,
    clash_hard_project,
    max_failures, reconstruct_fn, require_connected, verbose_recon,
    n_success, all_gen_mols, pred_lists, all_pred_exp_traj, time_list,
    pbar, current_i, batch_idx,
    esp_cache=None, esp_grad_w=0.0, ligand_atom_mode='add_aromatic',
    ed_cache=None, ed_grad_w=0.0,
    side_grad_w=None, side_margin=None,
    side_hard_project=None, side_flip_molecule=None, side_project_every_step=None,
):
    n_fail = 0
    n_phase_success = 0
    n_skip_bad_prob = 0
    # nan/inf 跳过不计入 fail；另设上限避免整批数值崩溃时死循环
    max_bad_prob_skips = max(max_failures * 5, num_samples * 10)

    while n_success < num_samples and n_fail <= max_failures:
        if n_skip_bad_prob > max_bad_prob_skips:
            if verbose_recon:
                print(
                    f'[sample-abort] too many bad-prob skips '
                    f'({n_skip_bad_prob}/{max_bad_prob_skips}), stop phase',
                    flush=True,
                )
            break
        t1 = time.time()
        try:
            with torch.no_grad():
                _, batch_data = _run_sampling_batch(
                    model, data, batch_size, device, current_i,
                    num_steps, pos_only, center_pos_mode, sample_num_atoms, noise,
                    pocket_info, atom_predictor_ckpt, atom_num_std, pos_grad_w, v_grad_w, edge_grad_w,
                    bond_guide_mode, bond_len_grad_w, bond_len_min_d, bond_len_max_d,
                    clash_grad_w, burial_grad_w, clash_cutoff, burial_r_max, clash_grad_clip,
                    clash_hard_project=clash_hard_project,
                    esp_cache=esp_cache, esp_grad_w=esp_grad_w, ligand_atom_mode=ligand_atom_mode,
                    ed_cache=ed_cache, ed_grad_w=ed_grad_w,
                    side_grad_w=side_grad_w, side_margin=side_margin,
                    side_hard_project=side_hard_project,
                    side_flip_molecule=side_flip_molecule,
                    side_project_every_step=side_project_every_step,
                )
        except RuntimeError as e:
            # 常见：multinomial 概率含 nan/inf/<0，或 CUDA 数值崩溃
            msg = str(e)
            bad_prob = (
                'probability tensor contains either `inf`, `nan` or element < 0' in msg
                or 'probability tensor contains either inf, nan or element < 0' in msg
            )
            if verbose_recon:
                tag = 'bad-prob-skip' if bad_prob else 'sample-skip'
                print(
                    f'[{tag}] batch@{current_i} size={batch_size} '
                    f'RuntimeError: {msg[:200]}',
                    flush=True,
                )
            if bad_prob:
                # 跳过该批，不计入失败总数
                n_skip_bad_prob += batch_size
            else:
                n_fail += batch_size
            time_list.append(time.time() - t1)
            current_i += batch_size
            batch_idx += 1
            if verbose_recon:
                print(
                    f'[recon-batch {batch_idx}] success={n_success}/{num_samples} '
                    f'phase_ok={n_phase_success} fail={n_fail}/{max_failures} '
                    f'bad_prob_skip={n_skip_bad_prob} '
                    f'batch_sec={time_list[-1]:.2f} (skipped)',
                    flush=True,
                )
            continue

        with torch.no_grad():
            if len(batch_data['exp_traj']) > 0:
                all_pred_exp_traj += batch_data['exp_traj']

            for k, output_mol in enumerate(batch_data['outputs_list']):
                if n_success >= num_samples or n_fail > max_failures:
                    break
                pv_info = _maybe_pv_refine(
                    model, output_mol, batch_data, k, ligand_atom_mode, verbose_recon,
                )
                mol = reconstruct_fn(
                    output_mol,
                    verbose=verbose_recon,
                    require_connected=require_connected,
                )
                if mol is not None:
                    _append_vp_sample_preds(
                        k, batch_data['ligand_cum_atoms'],
                        batch_data['ligand_pos_array'], batch_data['ligand_v_array'],
                        batch_data['ligand_pos_traj'], batch_data['ligand_v_traj'],
                        batch_data['ligand_v0_traj'], batch_data['ligand_vt_traj'],
                        batch_data['exp_atom_traj'], batch_data['exp_last'],
                        pred_lists,
                    )
                    all_gen_mols.append(mol)
                    if pv_info is not None and not pv_info.get('skipped'):
                        kept_pv = getattr(model, '_pv_records', None)
                        if kept_pv is None:
                            kept_pv = []
                            model._pv_records = kept_pv
                        kept_pv.append(pv_info)
                    occs = batch_data.get('mode_occupancy')
                    if occs is not None and k < len(occs):
                        kept = getattr(model, '_mode_kept_occupancy', None)
                        if kept is None:
                            kept = []
                            model._mode_kept_occupancy = kept
                        kept.append(occs[k])
                    n_success += 1
                    n_phase_success += 1
                    pbar.update(1)
                else:
                    n_fail += 1

        time_list.append(time.time() - t1)
        current_i += batch_size
        batch_idx += 1
        if verbose_recon:
            print(
                f'[recon-batch {batch_idx}] success={n_success}/{num_samples} '
                f'phase_ok={n_phase_success} fail={n_fail}/{max_failures} '
                f'bad_prob_skip={n_skip_bad_prob} '
                f'batch_sec={time_list[-1]:.2f}',
                flush=True,
            )

    return n_success, n_phase_success, n_fail, current_i, batch_idx


def sample_diffusion_ligand_plus_plus(
    model, data, num_samples, batch_size=16, device='cuda:0',
    num_steps=None, pos_only=False, center_pos_mode='protein',
    sample_num_atoms='prior', noise=False, pocket_info=None,
    atom_predictor_ckpt=None, atom_num_std=None,
    pos_grad_w=1.0, v_grad_w=0.0, edge_grad_w=0.0,
    bond_guide_mode='length', bond_len_grad_w=1.0,
    bond_len_min_d=1.0, bond_len_max_d=3.0,
    clash_grad_w=1.0, burial_grad_w=0.1, clash_cutoff=6.0, burial_r_max=5.0, clash_grad_clip=5.0,
    clash_hard_project=None, max_fail_multiplier=2.0,
    require_connected=True, verbose_recon=True, no_fallback=False,
    esp_cache=None, esp_grad_w=0.0, ligand_atom_mode='add_aromatic',
    ed_cache=None, ed_grad_w=0.0,
    side_grad_w=None, side_margin=None,
    side_hard_project=None, side_flip_molecule=None, side_project_every_step=None,
):
    max_failures = int(num_samples * max_fail_multiplier)

    all_pred_pos, all_pred_v, all_pred_exp = [], [], []
    all_pred_pos_traj, all_pred_v_traj, all_pred_exp_traj, all_pred_exp_atom_traj = [], [], [], []
    all_pred_v0_traj, all_pred_vt_traj = [], []
    all_gen_mols = []
    time_list = []
    n_success = 0
    current_i = 0
    batch_idx = 0
    model._mode_kept_occupancy = []
    model._mode_assign_cursor = 0
    model._pv_records = []

    pred_lists = (
        all_pred_pos, all_pred_v, all_pred_exp,
        all_pred_pos_traj, all_pred_v_traj, all_pred_exp_traj,
        all_pred_v0_traj, all_pred_vt_traj, all_pred_exp_atom_traj,
    )

    pbar = tqdm(total=num_samples, desc='complete mol [edge-safe]')
    n_success, n_success_edge, n_fail_edge, current_i, batch_idx = _run_recon_phase(
        model, data, num_samples, batch_size, device,
        num_steps, pos_only, center_pos_mode, sample_num_atoms, noise,
        pocket_info, atom_predictor_ckpt, atom_num_std, pos_grad_w, v_grad_w, edge_grad_w,
        bond_guide_mode, bond_len_grad_w, bond_len_min_d, bond_len_max_d,
        clash_grad_w, burial_grad_w, clash_cutoff, burial_r_max, clash_grad_clip,
        clash_hard_project,
        max_failures, reconstruct_mol_with_edges, require_connected, verbose_recon,
        n_success, all_gen_mols, pred_lists, all_pred_exp_traj, time_list,
        pbar, current_i, batch_idx,
        esp_cache=esp_cache, esp_grad_w=esp_grad_w, ligand_atom_mode=ligand_atom_mode,
        ed_cache=ed_cache, ed_grad_w=ed_grad_w,
        side_grad_w=side_grad_w, side_margin=side_margin,
        side_hard_project=side_hard_project,
        side_flip_molecule=side_flip_molecule,
        side_project_every_step=side_project_every_step,
    )
    pbar.close()

    n_success_fallback = 0
    n_fail_fallback = 0
    if (not no_fallback) and n_success < num_samples:
        pbar = tqdm(total=num_samples - n_success, desc='complete mol [fallback]')
        n_success, n_success_fallback, n_fail_fallback, current_i, batch_idx = _run_recon_phase(
            model, data, num_samples, batch_size, device,
            num_steps, pos_only, center_pos_mode, sample_num_atoms, noise,
            pocket_info, atom_predictor_ckpt, atom_num_std, pos_grad_w, v_grad_w, edge_grad_w,
            bond_guide_mode, bond_len_grad_w, bond_len_min_d, bond_len_max_d,
        clash_grad_w, burial_grad_w, clash_cutoff, burial_r_max, clash_grad_clip,
            clash_hard_project,
            max_failures, reconstruct_mol_with_openbabel, require_connected, verbose_recon,
            n_success, all_gen_mols, pred_lists, all_pred_exp_traj, time_list,
            pbar, current_i, batch_idx,
            esp_cache=esp_cache, esp_grad_w=esp_grad_w, ligand_atom_mode=ligand_atom_mode,
            ed_cache=ed_cache, ed_grad_w=ed_grad_w,
            side_grad_w=side_grad_w, side_margin=side_margin,
            side_hard_project=side_hard_project,
            side_flip_molecule=side_flip_molecule,
            side_project_every_step=side_project_every_step,
        )
        pbar.close()

    all_gen_mols = pad_mols_to_num_samples(all_gen_mols, num_samples)
    n_padded = num_samples - n_success

    if len(all_pred_exp) > 0:
        all_pred_exp = np.array(all_pred_exp, dtype=object)
    else:
        all_pred_exp = np.array([], dtype=object)
    if len(all_pred_exp_traj) > 0:
        all_pred_exp_traj = torch.stack(all_pred_exp_traj, dim=0).numpy()
    else:
        all_pred_exp_traj = np.array([], dtype=object)

    sampling_stats = {
        'n_success': n_success,
        'n_success_edge': n_success_edge,
        'n_success_fallback': n_success_fallback,
        'n_fail_edge': n_fail_edge,
        'n_fail_fallback': n_fail_fallback,
        'max_failures_per_phase': max_failures,
        'n_padded_none': n_padded,
        'stopped_by_fail_limit_edge': n_fail_edge > max_failures and n_success_edge < num_samples,
        'used_fallback_phase': n_success_fallback > 0 or n_fail_fallback > 0,
        'stopped_by_fail_limit_fallback': (
            n_success < num_samples and n_fail_fallback > max_failures
        ),
        'num_batches': batch_idx,
    }
    pv_records = list(getattr(model, '_pv_records', None) or [])
    if pv_records:
        before = [float(row['loss_before']) for row in pv_records]
        after = [float(row['loss_after']) for row in pv_records]
        sampling_stats['pv_n'] = len(pv_records)
        sampling_stats['pv_n_improved'] = sum(bool(row.get('improved')) for row in pv_records)
        sampling_stats['pv_loss_before_mean'] = sum(before) / len(before)
        sampling_stats['pv_loss_after_mean'] = sum(after) / len(after)
        sampling_stats['pv_records'] = pv_records

    return (
        all_pred_pos, all_pred_v, all_pred_exp, all_pred_pos_traj, all_pred_v_traj,
        all_pred_exp_traj, all_pred_v0_traj, all_pred_vt_traj, all_pred_exp_atom_traj,
        time_list, all_gen_mols, sampling_stats,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='安全版两阶段采样：edge 用 capped fix_aromatic，可选关闭 fallback'
    )
    parser.add_argument('--config', type=str, default='./configs/sampling_guide.yml')
    parser.add_argument('-i', '--data_id', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=5)
    parser.add_argument('--noise', action='store_true')
    parser.add_argument('--v_grad_w', type=float, default=0.0)
    parser.add_argument('--edge_grad_w', type=float, default=0.0,
                        help='键类型亲和力引导，用法同 --v_grad_w。guide_bond / VP 变体直接加到键采样；guide_bond_guide 还需 --bond_guide_mode type。默认 0 关闭。')
    parser.add_argument('--bond_guide_mode', type=str, default='length',
                        choices=['length', 'type', 'none'],
                        help='键引导：length=成键键长1~3Å(默认); type=亲和力偏置键类型; none=关闭')
    parser.add_argument('--bond_len_grad_w', type=float, default=1.0,
                        help='键长 atom_prox 引导系数（bond_guide_mode=length）')
    parser.add_argument('--bond_len_min_d', type=float, default=1.0,
                        help='成键最小距离 Å')
    parser.add_argument('--bond_len_max_d', type=float, default=3.0,
                        help='成键最大距离 Å')

    parser.add_argument('--clash_grad_w', type=float, default=1.0,
                        help='配体–蛋白 soft-sphere 碰撞引导强度；0 关闭')
    parser.add_argument('--burial_grad_w', type=float, default=0.1,
                        help='埋藏引导强度：配体原子距蛋白过远惩罚；0 关闭')
    parser.add_argument('--clash_cutoff', type=float, default=6.0,
                        help='碰撞 LJ 成对距离 cutoff (Å)')
    parser.add_argument('--burial_r_max', type=float, default=5.0,
                        help='埋藏：最近蛋白距离超过该值(Å)开始惩罚')
    parser.add_argument('--clash_grad_clip', type=float, default=5.0,
                        help='碰撞/埋藏引导梯度 RMS 裁剪；0 关闭')
    parser.add_argument('--no_clash_hard_project', action='store_true', default=False,
                        help='关闭每步硬推出穿模原子（默认 clash/burial 开时会硬推）')
    parser.add_argument('--esp_dir', type=str, default=None,
                        help='APBS 预处理网格目录（npz）；配合 --esp_grad_w 开启静电引导')
    parser.add_argument('--esp_grad_w', type=float, default=0.0,
                        help='静电互补引导强度（最小化 sum q*phi）；0 关闭')
    parser.add_argument('--ed_dir', type=str, default=None,
                        help='Pocket2ED 预处理网格目录（npz）；配合 --ed_grad_w 开启电子云引导')
    parser.add_argument('--ed_grad_w', type=float, default=0.0,
                        help='电子云占有引导强度（最小化 -mean rho）；0 关闭')
    parser.add_argument('--side_grad_w', type=float, default=None,
                        help='空腔半空间软引导强度；None 用模型默认（cavity_side=20）')
    parser.add_argument('--side_margin', type=float, default=None,
                        help='半空间 margin (Å)：要求 s_i>=margin；None 用模型默认')
    parser.add_argument('--side_hard_project', action='store_true', default=False,
                        help='采样终态硬投影到空腔侧')
    parser.add_argument('--no_side_hard_project', action='store_true', default=False,
                        help='关闭终态硬投影（覆盖模型默认）')
    parser.add_argument('--side_flip_molecule', action='store_true', default=False,
                        help='mean(s)<0 时整分子反射到空腔侧')
    parser.add_argument('--no_side_flip_molecule', action='store_true', default=False,
                        help='关闭整分子反射')
    parser.add_argument('--side_project_every_step', action='store_true', default=False,
                        help='每步硬投影（较强）')
    parser.add_argument('--pos_grad_w', type=float, default=350.0)
    parser.add_argument(
        '--center_grad_w', type=float, default=0.0,
        help='位点中心引导强度（采样期 ‖COM−site‖）；0 关闭。需挂载 site_prox_model 或 _guide_site_centers',
    )
    parser.add_argument('--result_path', type=str, default='./results/bond_lj')
    parser.add_argument('--start', type=int, default=0, help='start pdb index')
    parser.add_argument('--end', type=int, default=99, help='end pdb index')
    parser.add_argument(
        '--model_variant', type=str, default='guide_bond_subgraph_geo_fill_hg',
        choices=list(MODEL_VARIANTS.keys()),
        help='guide_bond | guide_bond1 | ... | guide_bond7 | bond_lj | ...（需与训练 ckpt 一致）',
    )
    parser.add_argument(
        '--max_fail_multiplier',
        type=float,
        default=2.0,
        help='每个重建阶段失败上限 = num_samples * 该倍数',
    )
    parser.add_argument(
        '--allow_fragment',
        action='store_true',
        help='允许 SMILES 含 . 的多片段分子计入成功数',
    )
    parser.add_argument('--no_save_sdf', action='store_true', default=False, help='不写出 SDF 文件')
    parser.add_argument(
        '--max_strict_atoms', type=int, default=8,
        help='fix_aromatic(strict) 参与子集枚举的 N/S 原子数上限',
    )
    parser.add_argument(
        '--max_recon_permutations', type=int, default=256,
        help='fix_aromatic 最多尝试的 perm 组数',
    )
    parser.add_argument(
        '--max_recon_actions', type=int, default=64,
        help='每组 perm 最多尝试的 (H/charge) 动作数',
    )
    parser.add_argument(
        '--skip_strict_aromatic_fix', action='store_true',
        help='跳过 fix_aromatic(strict=True)，更快；难修分子直接失败',
    )
    parser.add_argument(
        '--no_fallback', action='store_true',
        help='edge 阶段结束后不再进入 OpenBabel fallback',
    )
    args = parser.parse_args()

    _SAFE_RECON_KWARGS.update({
        'max_strict_atoms': args.max_strict_atoms,
        'max_permutations': args.max_recon_permutations,
        'max_actions_per_perm': args.max_recon_actions,
        'skip_strict_aromatic_fix': bool(args.skip_strict_aromatic_fix),
    })

    config = misc.load_config(args.config)
    misc.seed_all(config.sample.seed)

    num_samples = config.sample.num_samples
    max_fail_per_phase = int(num_samples * args.max_fail_multiplier)
    result_path = args.result_path or (
        config.model.checkpoint[:-3] + f'_{num_samples}_{args.model_variant}'
    )
    os.makedirs(result_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
    shutil.copytree('./models', os.path.join(result_path, 'models'), dirs_exist_ok=True)
    shutil.copytree('./scripts', os.path.join(result_path, 'scripts'), dirs_exist_ok=True)
    shutil.copytree('./utils', os.path.join(result_path, 'utils'), dirs_exist_ok=True)
    logger = misc.get_logger('sampling_bond_lj_safe', log_dir=result_path)
    logger.info(config)
    logger.info(f'safe_recon_kwargs={_SAFE_RECON_KWARGS}')

    ckpt = torch.load(config.model.checkpoint, map_location=args.device)
    logger.info(f'Training Config: {ckpt["config"]}')
    logger.info(f'args: {args}')

    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = ckpt['config'].data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform = Compose([
        protein_featurizer,
        ligand_featurizer,
        bond_featurizer,
    ])

    _, subsets = get_dataset(config=ckpt['config'].data, transform=transform)
    test_set = subsets['test']
    logger.info(f'Successfully load the dataset (size: {len(test_set)})!')

    ScorePosNet3D_guided_flow = build_model_class(args.model_variant)
    logger.info(f'model_variant={args.model_variant} -> {MODEL_VARIANTS[args.model_variant]}')

    esp_cache = None
    # 有 esp_dir 就加载：vote_site 定心需要网格；esp_grad_w 只控制逐步引导强度
    if args.esp_dir:
        from utils.esp_complementarity import ESPGridCache
        if not os.path.isdir(args.esp_dir):
            logger.warning(f'esp_dir 不存在: {args.esp_dir}，ESP 定心/引导不可用')
        else:
            esp_cache = ESPGridCache(args.esp_dir)
            logger.info(
                f'ESP cache ON: dir={args.esp_dir} esp_grad_w={args.esp_grad_w} '
                f'(grad 仅影响逐步静电引导；定心用 |φ| 加权)'
            )
    elif float(args.esp_grad_w) != 0.0:
        logger.warning('esp_grad_w!=0 但未提供 --esp_dir，静电引导关闭')

    ed_cache = None
    if args.ed_dir:
        from utils.ed_occupancy import EDGridCache
        if not os.path.isdir(args.ed_dir):
            logger.warning(f'ed_dir 不存在: {args.ed_dir}，电子云引导不可用')
        else:
            ed_cache = EDGridCache(args.ed_dir)
            logger.info(
                f'ED cache ON: dir={args.ed_dir} ed_grad_w={args.ed_grad_w} '
                f'(拉原子进入 Pocket2ED 配体密度)'
            )
    elif float(args.ed_grad_w) != 0.0:
        logger.warning('ed_grad_w!=0 但未提供 --ed_dir，电子云引导关闭')

    new_state_dict = {k.replace('module.', ''): v for k, v in ckpt['model'].items()}
    model = ScorePosNet3D_guided_flow(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ligand_edge_feature_dim=bond_featurizer.feature_dim,
    ).to(args.device)
    model.load_state_dict(new_state_dict)
    model.center_grad_w = float(getattr(args, 'center_grad_w', 0.0) or 0.0)
    logger.info(f'Successfully load the model! {config.model.checkpoint}')
    if model.center_grad_w != 0.0:
        logger.info(f'center_prox ON: center_grad_w={model.center_grad_w}')

    ligand_atom_mode = getattr(ckpt['config'].data.transform, 'ligand_atom_mode', 'add_aromatic')

    logger.info(
        f'**************Start sampling ({args.model_variant}) PDB {args.start}..{args.end}, '
        f'target={num_samples}, max_fail/phase={max_fail_per_phase}**************'
    )

    for i in range(args.start, args.end + 1):
        skip_raw = os.environ.get('PAFLOW_SKIP_INDICES', '')
        if skip_raw and i in {int(x) for x in skip_raw.split(',') if x.strip()}:
            logger.info(f'skip pocket {i}')
            continue
        if os.environ.get('PAFLOW_SKIP_EXISTING') == '1':
            done_pt = os.path.join(result_path, f'result_{i}.pt')
            if os.path.isfile(done_pt):
                logger.info(f'skip existing result_{i}.pt')
                continue
        data = test_set[i]
        pocket_info = None
        if config.sample.sample_num_atoms == 'predict':
            dataset_path = './data/atom_num_dataset.pkl'
            with open(dataset_path, 'rb') as f:
                atom_num_dataset = pickle.load(f)
            test_set_info = atom_num_dataset['test']
            key = data['ligand_filename'][0:-4]
            if key not in test_set_info:
                logger.warning(f"Key '{key}' not found in test_set_info, skip PDB index {i}.")
                continue
            item = test_set_info[key]
            pocket_info = torch.tensor([
                item['pocket_atom_num'], item['volume'], item['area'], item['pocket_size']
            ]).float().to(args.device).unsqueeze(0)

        (
            pred_pos, pred_v, pred_exp, pred_pos_traj, pred_v_traj, pred_exp_traj,
            pred_v0_traj, pred_vt_traj, pred_exp_atom_traj, time_list, gen_mols,
            sampling_stats,
        ) = sample_diffusion_ligand_plus_plus(
            model, data, num_samples,
            batch_size=args.batch_size, device=args.device,
            num_steps=config.sample.num_steps,
            pos_only=config.sample.pos_only,
            center_pos_mode=config.sample.center_pos_mode,
            sample_num_atoms=config.sample.sample_num_atoms,
            noise=args.noise,
            pocket_info=pocket_info,
            atom_predictor_ckpt=config.model.atom_predictor_ckpt
            if config.sample.sample_num_atoms == 'predict' else None,
            atom_num_std=config.sample.num_atoms_std
            if config.sample.sample_num_atoms == 'predict' else None,
            pos_grad_w=args.pos_grad_w,
            v_grad_w=args.v_grad_w,
            edge_grad_w=args.edge_grad_w,
            bond_guide_mode=args.bond_guide_mode,
            bond_len_grad_w=args.bond_len_grad_w,
            bond_len_min_d=args.bond_len_min_d,
            bond_len_max_d=args.bond_len_max_d,
            clash_grad_w=args.clash_grad_w,
            burial_grad_w=args.burial_grad_w,
            clash_cutoff=args.clash_cutoff,
            burial_r_max=args.burial_r_max,
            clash_grad_clip=args.clash_grad_clip,
            clash_hard_project=(False if args.no_clash_hard_project else None),
            max_fail_multiplier=args.max_fail_multiplier,
            require_connected=not args.allow_fragment,
            no_fallback=bool(args.no_fallback),
            esp_cache=esp_cache,
            esp_grad_w=args.esp_grad_w,
            ed_cache=ed_cache,
            ed_grad_w=args.ed_grad_w,
            ligand_atom_mode=ligand_atom_mode,
            side_grad_w=args.side_grad_w,
            side_margin=args.side_margin,
            side_hard_project=(
                False if args.no_side_hard_project else
                (True if args.side_hard_project else None)
            ),
            side_flip_molecule=(
                False if args.no_side_flip_molecule else
                (True if args.side_flip_molecule else None)
            ),
            side_project_every_step=(True if args.side_project_every_step else None),
        )

        result = {
            'data': data,
            'pred_ligand_pos': pred_pos,
            'pred_ligand_v': pred_v,
            'pred_exp': pred_exp,
            'pred_ligand_pos_traj': pred_pos_traj,
            'pred_ligand_v_traj': pred_v_traj,
            'pred_exp_traj': pred_exp_traj,
            'pred_exp_atom_traj': pred_exp_atom_traj,
            'time': time_list,
            'gen_mols': gen_mols,
            'mols': gen_mols,
            'sampling_stats': sampling_stats,
        }
        kept_occ = list(getattr(model, '_mode_kept_occupancy', None) or [])
        if kept_occ:
            from utils.mode_paflow import pocket_mode_summary
            result['mode_occupancy'] = kept_occ
            result['mode_hotspot_cutoff'] = float(getattr(model, 'hotspot_cutoff', 4.0) or 4.0)
            result['mode_summary'] = pocket_mode_summary(gen_mols, kept_occ)
            logger.info(
                'PDB index %s mode: n=%s modes=%s hamming=%.3f scaffold=%.3f'
                % (
                    i,
                    result['mode_summary']['n'],
                    result['mode_summary']['n_modes'],
                    result['mode_summary']['mean_hamming'],
                    result['mode_summary']['mean_scaffold_distance'],
                )
            )
        logger.info(
            f'PDB index {i}: total={sampling_stats["n_success"]}/{num_samples}, '
            f'edge={sampling_stats["n_success_edge"]} (fail={sampling_stats["n_fail_edge"]}), '
            f'fallback={sampling_stats["n_success_fallback"]} (fail={sampling_stats["n_fail_fallback"]}), '
            f'padded_none={sampling_stats["n_padded_none"]}'
        )
        if sampling_stats.get('pv_n'):
            logger.info(
                'PDB index %s pv: n=%s improved=%s loss %.3f->%.3f'
                % (
                    i,
                    sampling_stats['pv_n'],
                    sampling_stats['pv_n_improved'],
                    sampling_stats['pv_loss_before_mean'],
                    sampling_stats['pv_loss_after_mean'],
                )
            )
        torch.save(result, os.path.join(result_path, f'result_{i}.pt'))

        if not args.no_save_sdf:
            sdf_dir = os.path.join(result_path, f'sdf_{i}')
            if os.path.exists(sdf_dir):
                shutil.rmtree(sdf_dir)
            os.makedirs(sdf_dir, exist_ok=True)
            shutil.copyfile(args.config, os.path.join(sdf_dir, 'sample.yml'))
            n_sdf_saved = 0
            for idx, mol in enumerate(gen_mols):
                if mol is None:
                    continue
                smiles = Chem.MolToSmiles(mol)
                mol.SetProp('_Name', f'sample_{idx:03d}')
                mol.SetProp('SMILES', smiles)
                mol.SetProp('sample_idx', str(idx))
                w = Chem.SDWriter(os.path.join(sdf_dir, f'{idx:03d}.sdf'))
                w.write(mol)
                w.close()
                n_sdf_saved += 1
            logger.info(
                f'PDB index {i}: SDF saved {n_sdf_saved}/{len(gen_mols)} under {sdf_dir}'
            )

    logger.info(f'All results (.pt) are under {result_path}')
