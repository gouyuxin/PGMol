"""MMFF94 能量引导采样：E = MMFF94(X) + E_vdW(X,Y) + E_Q(X,Y)。

复用 sample_flow_VP_guide_bond_lj_safe 的重建与循环，只打开
sample_guided_flow_VP_mmff。不重训。

  python scripts/sample_flow_VP_guide_bond_mmff.py \\
    --config configs/sampling_guide.yml \\
    --model_variant guide_bond1 \\
    --mmff_grad_w 1.0 --pos_grad_w 350 \\
    --start 61 --end 61 \\
    --result_path ./results/bond_mmff
"""
import argparse
import os
import pickle
import shutil
import sys

import torch
from torch_geometric.transforms import Compose
from rdkit import Chem

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import utils.misc as misc
import utils.transforms as trans
from datasets import get_dataset
from utils.esm_pocket import AttachESMPocket, peek_esm_dim

from sample_flow_VP_guide_bond_lj_safe import (
    MODEL_VARIANTS,
    _SAFE_RECON_KWARGS,
    build_model_class,
    sample_diffusion_ligand_plus_plus,
)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='MMFF94 能量引导采样 E=MMFF94(X)+EvdW+EQ（基于 lj_safe 重建）'
    )
    parser.add_argument('--config', type=str, default='./configs/sampling_guide.yml')
    parser.add_argument('-i', '--data_id', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=5)
    parser.add_argument('--noise', action='store_true')
    parser.add_argument('--v_grad_w', type=float, default=0.0)
    parser.add_argument('--edge_grad_w', type=float, default=0.0)
    parser.add_argument('--bond_guide_mode', type=str, default='length',
                        choices=['length', 'type', 'none'])
    parser.add_argument('--bond_len_grad_w', type=float, default=1.0)
    parser.add_argument('--bond_len_min_d', type=float, default=1.0)
    parser.add_argument('--bond_len_max_d', type=float, default=3.0)
    parser.add_argument('--clash_grad_w', type=float, default=0.0,
                        help='与 MMFF 重叠，默认关；需要时可再开 soft-sphere')
    parser.add_argument('--burial_grad_w', type=float, default=0.0)
    parser.add_argument('--clash_cutoff', type=float, default=6.0)
    parser.add_argument('--burial_r_max', type=float, default=5.0)
    parser.add_argument('--clash_grad_clip', type=float, default=5.0)
    parser.add_argument('--pos_grad_w', type=float, default=350.0)
    parser.add_argument('--mmff_grad_w', type=float, default=1.0,
                        help='λ：ODE 步减去 λ∇E；0 关闭')
    parser.add_argument('--mmff_intra_w', type=float, default=1.0,
                        help='分子内 MMFF94(X) 权重（键/角/扭转）')
    parser.add_argument('--mmff_vdw_w', type=float, default=1.0,
                        help='分子内+分子间 vdW 权重')
    parser.add_argument('--mmff_elec_w', type=float, default=1.0,
                        help='分子内+分子间静电权重')
    parser.add_argument('--mmff_cutoff', type=float, default=12.0,
                        help='配体–口袋非键 cutoff (Å)')
    parser.add_argument('--mmff_grad_clip', type=float, default=5.0)
    parser.add_argument('--mmff_target', type=str, default='pred',
                        choices=['pred', 'xt'],
                        help='pred=在预测干净构象 x1 上算 E（论文）；xt=在当前噪声坐标')
    parser.add_argument('--mmff_start_step', type=int, default=0,
                        help='从第几步开始加 MMFF 引导（0=全程）')
    parser.add_argument('--result_path', type=str, default='./results/bond_mmff')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--end', type=int, default=99)
    parser.add_argument('--model_variant', type=str, default='guide_bond1',
                        choices=list(MODEL_VARIANTS.keys()))
    parser.add_argument('--max_fail_multiplier', type=float, default=2.0)
    parser.add_argument('--allow_fragment', action='store_true')
    parser.add_argument('--no_save_sdf', action='store_true', default=False)
    parser.add_argument('--max_strict_atoms', type=int, default=8)
    parser.add_argument('--max_recon_permutations', type=int, default=256)
    parser.add_argument('--max_recon_actions', type=int, default=64)
    parser.add_argument('--skip_strict_aromatic_fix', action='store_true')
    parser.add_argument('--no_fallback', action='store_true')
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
    result_path = args.result_path or (
        config.model.checkpoint[:-3] + f'_{num_samples}_{args.model_variant}_mmff'
    )
    os.makedirs(result_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
    logger = misc.get_logger('sampling_bond_mmff', log_dir=result_path)
    logger.info(config)
    logger.info(f'args: {args}')

    ckpt = torch.load(config.model.checkpoint, map_location=args.device)
    logger.info(f'Training Config: {ckpt["config"]}')

    data_cfg = ckpt['config'].data
    esm_cache = getattr(data_cfg, 'esm_cache', None) or ''
    esm_dim = peek_esm_dim(esm_cache)
    protein_featurizer = trans.FeaturizeProteinAtom(esm_dim=esm_dim)
    ligand_atom_mode = data_cfg.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform_list = [protein_featurizer, ligand_featurizer, bond_featurizer]
    if esm_dim:
        transform_list.append(AttachESMPocket(esm_cache, pocket_root=data_cfg.path))
        logger.info(f'ESM pocket cache: {esm_cache} dim={esm_dim}')
    transform = Compose(transform_list)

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
    if not hasattr(model, 'sample_guided_flow_VP_mmff'):
        raise RuntimeError(
            f'{args.model_variant} 没有 sample_guided_flow_VP_mmff；'
            '请确认它继承 models.molopt_score_model_guide_bond.ScorePosNet3D_guided_flow'
        )

    extra_sample_kwargs = {
        'mmff_grad_w': args.mmff_grad_w,
        'mmff_intra_w': args.mmff_intra_w,
        'mmff_vdw_w': args.mmff_vdw_w,
        'mmff_elec_w': args.mmff_elec_w,
        'mmff_cutoff': args.mmff_cutoff,
        'mmff_grad_clip': args.mmff_grad_clip,
        'mmff_target': args.mmff_target,
        'mmff_start_step': args.mmff_start_step,
    }
    logger.info(f'MMFF guidance: {extra_sample_kwargs}')
    logger.info(
        f'**************Start sampling MMFF ({args.model_variant}) '
        f'PDB {args.start}..{args.end}**************'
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
                logger.warning(f"Key '{key}' not found, skip PDB index {i}.")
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
            max_fail_multiplier=args.max_fail_multiplier,
            require_connected=not args.allow_fragment,
            no_fallback=bool(args.no_fallback),
            extra_sample_kwargs=extra_sample_kwargs,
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
            'mmff': extra_sample_kwargs,
        }
        logger.info(
            f'PDB index {i}: total={sampling_stats["n_success"]}/{num_samples}, '
            f'edge={sampling_stats["n_success_edge"]} (fail={sampling_stats["n_fail_edge"]}), '
            f'fallback={sampling_stats["n_success_fallback"]} (fail={sampling_stats["n_fail_fallback"]}), '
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
