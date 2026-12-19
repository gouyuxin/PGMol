"""
同分子级联重建采样（bond_lj / phore4）：

对每个采样分子：
  1) 先用 reconstruct_from_generated_with_edges 重建
  2) 失败再用 reconstruct.reconstruct_from_generated 重建
  3) 任一成功即计入成功；两者都失败才计一次重建失败

与 sample_flow_VP_guide_bond_lj.py 的两阶段全局切换不同：
  旧版会先整阶段只用 edge，失败次数打满后再换一批分子做 openbabel；
  本脚本对同一分子就地 fallback，不浪费已采样坐标。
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
    reconstruct_from_generated_with_edges,
    MolReconsError,
)
from models.common import add_batch_global_protein_residue_id
from utils import reconstruct
from rdkit import Chem


MODEL_VARIANTS = {
    'guide_bond': 'models.molopt_score_model_guide_bond',
    'guide_bond_guide': 'models.molopt_score_model_guide_bond_guide',
    'guide_bond_vp': 'models.molopt_score_model_guide_bond_vp',
    'guide_bond_vp_absorb': 'models.molopt_score_model_guide_bond_vp_absorb',
    'guide_bond_side': 'models.molopt_score_model_guide_bond_side',
    'bond_lj': 'models.molopt_score_model_guide_bond_lj',
    'bond_lj_side': 'models.molopt_score_model_guide_bond_lj_side',
    'bond_lj_1': 'models.molopt_score_model_guide_bond_lj_1',
    'bond_lj_1_pair_bias': 'models.molopt_score_model_guide_bond_lj_1_pair_bias',
    'bond_vote1': 'models.molopt_score_model_guide_bond_vote1',
    'bond_vote2': 'models.molopt_score_model_guide_bond_vote2',
    'bond_vote3': 'models.molopt_score_model_guide_bond_vote3',
    'bond_vote4': 'models.molopt_score_model_guide_bond_vote4',
}


def build_model_class(variant: str):
    if variant not in MODEL_VARIANTS:
        raise ValueError(f'Unknown --model_variant={variant}, choose from {list(MODEL_VARIANTS)}')
    mod = importlib.import_module(MODEL_VARIANTS[variant])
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


def _check_connected(mol, tag, verbose=True, require_connected=True):
    """返回 mol；若要求连通且 SMILES 含 '.'，视为失败并返回 None。"""
    if mol is None:
        return None
    smiles = Chem.MolToSmiles(mol)
    if require_connected and '.' in smiles:
        if verbose:
            print(f'[{tag}/fragment] {smiles}')
        return None
    if verbose:
        print(f'[{tag}] {smiles}')
    return mol


def reconstruct_mol_with_edges(output_mol, verbose=True, require_connected=True):
    mol_info = decode_data_discrete_ligand(
        pred_info=output_mol['pred'],
        edge_index=output_mol['edge_index'],
        include_bond=True,
        ligand_atom_mode='add_aromatic',
        num_bond_classes=len(utils_data.BOND_TYPES),
    )
    try:
        mol = reconstruct_from_generated_with_edges(mol_info, add_edge='predicted')
        return _check_connected(mol, 'edge', verbose=verbose, require_connected=require_connected)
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
        return _check_connected(mol, 'fallback', verbose=verbose, require_connected=require_connected)
    except reconstruct.MolReconsError:
        if verbose:
            print('[fallback] MolReconsError')
        return None


def reconstruct_mol_cascade(output_mol, verbose=True, require_connected=True):
    """同一分子：edge → openbabel；返回 (mol, method)。

    method: 'edge' | 'fallback' | None（两者都失败）
    """
    mol = reconstruct_mol_with_edges(
        output_mol, verbose=verbose, require_connected=require_connected)
    if mol is not None:
        return mol, 'edge'

    mol = reconstruct_mol_with_openbabel(
        output_mol, verbose=verbose, require_connected=require_connected)
    if mol is not None:
        return mol, 'fallback'

    return None, None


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
    }
    return batch, batch_data


def sample_diffusion_ligand_cascade(
    model, data, num_samples, batch_size=16, device='cuda:0',
    num_steps=None, pos_only=False, center_pos_mode='protein',
    sample_num_atoms='prior', noise=False, pocket_info=None,
    atom_predictor_ckpt=None, atom_num_std=None,
    pos_grad_w=1.0, v_grad_w=0.0, edge_grad_w=0.0,
    bond_guide_mode='length', bond_len_grad_w=1.0,
    bond_len_min_d=1.0, bond_len_max_d=3.0,
    clash_grad_w=1.0, burial_grad_w=0.1, clash_cutoff=6.0, burial_r_max=5.0, clash_grad_clip=5.0, max_fail_multiplier=2.0,
    require_connected=True, verbose_recon=True,
):
    """持续采样直到成功 num_samples，或累计「双重建都失败」超过上限。"""
    max_failures = int(num_samples * max_fail_multiplier)

    all_pred_pos, all_pred_v, all_pred_exp = [], [], []
    all_pred_pos_traj, all_pred_v_traj, all_pred_exp_traj, all_pred_exp_atom_traj = [], [], [], []
    all_pred_v0_traj, all_pred_vt_traj = [], []
    all_gen_mols = []
    recon_methods = []  # 与 all_gen_mols 对齐：'edge' | 'fallback'
    time_list = []
    n_success = 0
    n_success_edge = 0
    n_success_fallback = 0
    n_fail = 0  # 仅两者都失败时 +1
    current_i = 0
    batch_idx = 0

    pred_lists = (
        all_pred_pos, all_pred_v, all_pred_exp,
        all_pred_pos_traj, all_pred_v_traj, all_pred_exp_traj,
        all_pred_v0_traj, all_pred_vt_traj, all_pred_exp_atom_traj,
    )

    pbar = tqdm(total=num_samples, desc='complete mol [cascade]')
    while n_success < num_samples and n_fail <= max_failures:
        t1 = time.time()
        with torch.no_grad():
            _, batch_data = _run_sampling_batch(
                model, data, batch_size, device, current_i,
                num_steps, pos_only, center_pos_mode, sample_num_atoms, noise,
                pocket_info, atom_predictor_ckpt, atom_num_std, pos_grad_w, v_grad_w, edge_grad_w,
                bond_guide_mode, bond_len_grad_w, bond_len_min_d, bond_len_max_d,
        clash_grad_w, burial_grad_w, clash_cutoff, burial_r_max, clash_grad_clip,
            )
            if len(batch_data['exp_traj']) > 0:
                all_pred_exp_traj += batch_data['exp_traj']

            for k, output_mol in enumerate(batch_data['outputs_list']):
                if n_success >= num_samples or n_fail > max_failures:
                    break
                mol, method = reconstruct_mol_cascade(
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
                    recon_methods.append(method)
                    n_success += 1
                    if method == 'edge':
                        n_success_edge += 1
                    else:
                        n_success_fallback += 1
                    pbar.update(1)
                else:
                    n_fail += 1

        time_list.append(time.time() - t1)
        current_i += batch_size
        batch_idx += 1
    pbar.close()

    all_gen_mols = pad_mols_to_num_samples(all_gen_mols, num_samples)
    while len(recon_methods) < num_samples:
        recon_methods.append(None)
    recon_methods = recon_methods[:num_samples]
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
        'n_fail_both': n_fail,
        'max_failures': max_failures,
        'n_padded_none': n_padded,
        'stopped_by_fail_limit': n_fail > max_failures and n_success < num_samples,
        'num_batches': batch_idx,
        'recon_methods': recon_methods,
        'mode': 'per_mol_cascade',
    }

    return (
        all_pred_pos, all_pred_v, all_pred_exp, all_pred_pos_traj, all_pred_v_traj,
        all_pred_exp_traj, all_pred_v0_traj, all_pred_vt_traj, all_pred_exp_atom_traj,
        time_list, all_gen_mols, sampling_stats,
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='同分子级联重建采样：edge → openbabel，任一成功即计数'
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
                        help='配体–蛋白 soft-sphere 碰撞引导强度；0 关闭（需 phore4_20_clash_burial_guide）')
    parser.add_argument('--burial_grad_w', type=float, default=0.1,
                        help='埋藏引导强度：配体原子距蛋白过远惩罚；0 关闭')
    parser.add_argument('--clash_cutoff', type=float, default=6.0,
                        help='碰撞 LJ 成对距离 cutoff (Å)')
    parser.add_argument('--burial_r_max', type=float, default=5.0,
                        help='埋藏：最近蛋白距离超过该值(Å)开始惩罚')
    parser.add_argument('--clash_grad_clip', type=float, default=5.0,
                        help='碰撞/埋藏引导梯度 RMS 裁剪；0 关闭')
    parser.add_argument('--pos_grad_w', type=float, default=350.0)
    parser.add_argument('--result_path', type=str, default='./results/bond_lj_cascade')
    parser.add_argument('--start', type=int, default=0, help='start pdb index')
    parser.add_argument('--end', type=int, default=99, help='end pdb index')
    parser.add_argument(
        '--model_variant', type=str, default='phore4_7',
        choices=list(MODEL_VARIANTS.keys()),
        help='guide_bond | guide_bond_side | bond_lj | bond_lj_side | phore4_3..38（需与训练 ckpt 一致）',
    )
    parser.add_argument(
        '--max_fail_multiplier',
        type=float,
        default=2.0,
        help='双重建都失败的次数上限 = num_samples * 该倍数',
    )
    parser.add_argument(
        '--allow_fragment',
        action='store_true',
        help='允许 SMILES 含 . 的多片段分子计入成功数',
    )
    parser.add_argument('--no_save_sdf', action='store_true', default=False, help='不写出 SDF 文件')
    args = parser.parse_args()

    config = misc.load_config(args.config)
    misc.seed_all(config.sample.seed)

    num_samples = config.sample.num_samples
    max_fail = int(num_samples * args.max_fail_multiplier)
    result_path = args.result_path or (
        config.model.checkpoint[:-3] + f'_{num_samples}_{args.model_variant}_cascade'
    )
    os.makedirs(result_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
    shutil.copytree('./models', os.path.join(result_path, 'models'), dirs_exist_ok=True)
    shutil.copytree('./scripts', os.path.join(result_path, 'scripts'), dirs_exist_ok=True)
    shutil.copytree('./utils', os.path.join(result_path, 'utils'), dirs_exist_ok=True)
    logger = misc.get_logger('sampling_bond_lj_cascade', log_dir=result_path)
    logger.info(config)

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
    new_state_dict = {k.replace('module.', ''): v for k, v in ckpt['model'].items()}
    model = ScorePosNet3D_guided_flow(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ligand_edge_feature_dim=bond_featurizer.feature_dim,
    ).to(args.device)
    model.load_state_dict(new_state_dict)
    logger.info(f'Successfully load the model! {config.model.checkpoint}')

    logger.info(
        f'**************Start cascade sampling ({args.model_variant}) '
        f'PDB {args.start}..{args.end}, target={num_samples}, '
        f'max_fail_both={max_fail}**************'
    )

    for i in range(args.start, args.end + 1):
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
        ) = sample_diffusion_ligand_cascade(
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
            max_fail_multiplier=args.max_fail_multiplier,
            require_connected=not args.allow_fragment,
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
        logger.info(
            f'PDB index {i}: total={sampling_stats["n_success"]}/{num_samples}, '
            f'edge={sampling_stats["n_success_edge"]}, '
            f'fallback={sampling_stats["n_success_fallback"]}, '
            f'fail_both={sampling_stats["n_fail_both"]}, '
            f'padded_none={sampling_stats["n_padded_none"]}'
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
                method = sampling_stats['recon_methods'][idx]
                mol.SetProp('_Name', f'sample_{idx:03d}')
                mol.SetProp('SMILES', smiles)
                mol.SetProp('sample_idx', str(idx))
                if method is not None:
                    mol.SetProp('recon_method', method)
                w = Chem.SDWriter(os.path.join(sdf_dir, f'{idx:03d}.sdf'))
                w.write(mol)
                w.close()
                n_sdf_saved += 1
            logger.info(
                f'PDB index {i}: SDF saved {n_sdf_saved}/{len(gen_mols)} under {sdf_dir}'
            )

    logger.info(f'All results (.pt) are under {result_path}')
