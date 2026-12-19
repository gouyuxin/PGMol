import argparse
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from rdkit import Chem
from rdkit import RDLogger
import torch
from tqdm.auto import tqdm
from glob import glob
from collections import Counter

from utils.evaluation import eval_atom_type, scoring_func, analyze, eval_bond_length
from utils import misc, reconstruct, transforms
from utils.data import PDBProtein
from utils.evaluation.docking_qvina import QVinaDockingTask
from utils.evaluation.docking_vina import VinaDockingTask


def print_dict(d, logger):
    for k, v in d.items():
        if v is not None:
            logger.info(f'{k}:\t{v:.4f}')
        else:
            logger.info(f'{k}:\tNone')


def print_ring_ratio(all_ring_sizes, logger):
    for ring_size in range(3, 10):
        n_mol = 0
        for counter in all_ring_sizes:
            if ring_size in counter:
                n_mol += 1
        logger.info(f'ring size: {ring_size} ratio: {n_mol / len(all_ring_sizes):.3f}')


def safe_docking_run(vina_task, mode, exhaustiveness, logger, max_retries=2):
    """安全运行docking任务，包含错误处理和重试机制"""
    for attempt in range(max_retries):
        try:
            if mode == 'score_only':
                return vina_task.run(mode='score_only', exhaustiveness=exhaustiveness)
            elif mode == 'minimize':
                return vina_task.run(mode='minimize', exhaustiveness=exhaustiveness)
            elif mode == 'dock':
                return vina_task.run(mode='dock', exhaustiveness=exhaustiveness)
        except Exception as e:
            logger.warning(f"Docking attempt {attempt + 1} failed for {mode}: {str(e)}")
            if attempt == max_retries - 1:  # 最后一次尝试也失败
                raise e
            # 可以在这里添加一些延迟或清理操作
            import time
            time.sleep(1)
    return None


def validate_mol_geometry(mol):
    """验证分子几何结构是否合理"""
    try:
        # 检查分子是否有原子
        if mol.GetNumAtoms() == 0:
            return False, "No atoms in molecule"
        
        # 检查键长是否合理
        conf = mol.GetConformer()
        for bond in mol.GetBonds():
            begin_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            begin_pos = conf.GetAtomPosition(begin_idx)
            end_pos = conf.GetAtomPosition(end_idx)
            distance = np.linalg.norm([
                begin_pos.x - end_pos.x,
                begin_pos.y - end_pos.y, 
                begin_pos.z - end_pos.z
            ])
            
            # 键长应该在合理范围内 (0.5-3.0 Å)
            if distance < 0.5 or distance > 3.0:
                return False, f"Unreasonable bond length: {distance:.3f}"
        
        return True, "Valid"
    except Exception as e:
        return False, f"Validation error: {str(e)}"


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('sample_path', type=str)
    parser.add_argument('--verbose', type=eval, default=False)
    parser.add_argument('--eval_step', type=int, default=-1)
    parser.add_argument('--eval_num_examples', type=int, default=None)
    parser.add_argument('--save', type=eval, default=True)
    parser.add_argument('--protein_root', type=str, default='./data/test_set')
    parser.add_argument('--atom_enc_mode', type=str, default='add_aromatic')
    parser.add_argument('--docking_mode', type=str, choices=['qvina', 'vina_score', 'vina_dock', 'none'], default='vina_dock')
    parser.add_argument('--exhaustiveness', type=int, default=16)
    parser.add_argument('--skip_docking_failures', type=eval, default=True, help='Skip samples that fail docking instead of crashing')
    args = parser.parse_args()

    result_path = os.path.join(args.sample_path, 'eval_results')
    os.makedirs(result_path, exist_ok=True)
    logger = misc.get_logger('evaluate', log_dir=result_path)
    if not args.verbose:
        RDLogger.DisableLog('rdApp.*')

    # Load generated data
    results_fn_list = glob(os.path.join(args.sample_path, '*result_*.pt'))
    results_fn_list = sorted(results_fn_list, key=lambda x: int(os.path.basename(x)[:-3].split('_')[-1]))
    if args.eval_num_examples is not None:
        results_fn_list = results_fn_list[:args.eval_num_examples]
    num_examples = len(results_fn_list)
    logger.info(f'Load generated data done! {num_examples} examples in total.')

    num_samples = 0
    all_mol_stable, all_atom_stable, all_n_atom = 0, 0, 0
    n_recon_success, n_eval_success, n_complete = 0, 0, 0
    n_docking_failed = 0
    results = []
    all_pair_dist, all_bond_dist = [], []
    all_atom_types = Counter()
    success_pair_dist, success_atom_types = [], Counter()
    
    for example_idx, r_name in enumerate(tqdm(results_fn_list, desc='Eval')):
        r = torch.load(r_name)
        all_pred_ligand_pos = r['pred_ligand_pos_traj']
        all_pred_ligand_v = r['pred_ligand_v_traj']
        num_samples += len(all_pred_ligand_pos)

        for sample_idx, (pred_pos, pred_v) in enumerate(zip(all_pred_ligand_pos, all_pred_ligand_v)):
            pred_pos, pred_v = pred_pos[args.eval_step], pred_v[args.eval_step]

            # stability check
            pred_atom_type = transforms.get_atomic_number_from_index(pred_v, mode=args.atom_enc_mode)
            all_atom_types += Counter(pred_atom_type)
            r_stable = analyze.check_stability(pred_pos, pred_atom_type)
            all_mol_stable += r_stable[0]
            all_atom_stable += r_stable[1]
            all_n_atom += r_stable[2]

            pair_dist = eval_bond_length.pair_distance_from_pos_v(pred_pos, pred_atom_type)
            all_pair_dist += pair_dist

            # reconstruction
            try:
                pred_aromatic = transforms.is_aromatic_from_index(pred_v, mode=args.atom_enc_mode)
                mol = reconstruct.reconstruct_from_generated(pred_pos, pred_atom_type, pred_aromatic)
                smiles = Chem.MolToSmiles(mol)
            except reconstruct.MolReconsError:
                if args.verbose:
                    logger.warning('Reconstruct failed %s' % f'{example_idx}_{sample_idx}')
                continue
            n_recon_success += 1

            if '.' in smiles:
                continue
            n_complete += 1

            # 验证分子几何结构
            is_valid, valid_msg = validate_mol_geometry(mol)
            if not is_valid:
                if args.verbose:
                    logger.warning(f'Invalid molecule geometry {example_idx}_{sample_idx}: {valid_msg}')
                continue

            # chemical and docking check
            try:
                chem_results = scoring_func.get_chem(mol)
                vina_results = None
                
                if args.docking_mode == 'qvina':
                    vina_task = QVinaDockingTask.from_generated_mol(
                        mol, r['data'].ligand_filename, protein_root=args.protein_root)
                    vina_results = safe_docking_run(vina_task, 'dock', args.exhaustiveness, logger)
                    
                elif args.docking_mode in ['vina_score', 'vina_dock']:
                    vina_task = VinaDockingTask.from_generated_mol(
                        mol, r['data'].ligand_filename, protein_root=args.protein_root)
                    
                    # 使用安全的docking运行
                    try:
                        score_only_results = safe_docking_run(vina_task, 'score_only', args.exhaustiveness, logger)
                    except Exception as e:
                        if args.skip_docking_failures:
                            logger.warning(f"Skipping docking for {example_idx}_{sample_idx} due to error: {str(e)}")
                            n_docking_failed += 1
                            continue
                        else:
                            raise e
                    
                    minimize_results = safe_docking_run(vina_task, 'minimize', args.exhaustiveness, logger)
                    vina_results = {
                        'score_only': score_only_results,
                        'minimize': minimize_results
                    }
                    
                    if args.docking_mode == 'vina_dock':
                        try:
                            docking_results = safe_docking_run(vina_task, 'dock', args.exhaustiveness, logger)
                            vina_results['dock'] = docking_results
                        except Exception as e:
                            if args.skip_docking_failures:
                                logger.warning(f"Skipping docking for {example_idx}_{sample_idx} due to error: {str(e)}")
                                n_docking_failed += 1
                                vina_results['dock'] = None
                            else:
                                raise e

                n_eval_success += 1

            except Exception as e:
                if args.verbose:
                    logger.warning('Evaluation failed for %s: %s' % (f'{example_idx}_{sample_idx}', str(e)))
                if args.skip_docking_failures:
                    n_docking_failed += 1
                    continue
                else:
                    raise e

            # 现在只考虑完整的分子作为成功
            bond_dist = eval_bond_length.bond_distance_from_mol(mol)
            all_bond_dist += bond_dist

            success_pair_dist += pair_dist
            success_atom_types += Counter(pred_atom_type)

            results.append({
                'mol': mol,
                'smiles': smiles,
                'ligand_filename': r['data'].ligand_filename,
                'pred_pos': pred_pos,
                'pred_v': pred_v,
                'chem_results': chem_results,
                'vina': vina_results
            })
    
    logger.info(f'Evaluate done! {num_samples} samples in total.')
    if n_docking_failed > 0:
        logger.info(f'Skipped {n_docking_failed} samples due to docking failures.')

    # 其余统计代码保持不变...
    fraction_mol_stable = all_mol_stable / num_samples
    fraction_atm_stable = all_atom_stable / all_n_atom
    fraction_recon = n_recon_success / num_samples
    fraction_eval = n_eval_success / num_samples
    fraction_complete = n_complete / num_samples
    validity_dict = {
        'mol_stable': fraction_mol_stable,
        'atm_stable': fraction_atm_stable,
        'recon_success': fraction_recon,
        'eval_success': fraction_eval,
        'complete': fraction_complete
    }
    print_dict(validity_dict, logger)

    if len(all_bond_dist) > 0:
        c_bond_length_profile = eval_bond_length.get_bond_length_profile(all_bond_dist)
        c_bond_length_dict = eval_bond_length.eval_bond_length_profile(c_bond_length_profile)
        logger.info('JS bond distances of complete mols: ')
        print_dict(c_bond_length_dict, logger)

    if len(success_pair_dist) > 0:
        success_pair_length_profile = eval_bond_length.get_pair_length_profile(success_pair_dist)
        success_js_metrics = eval_bond_length.eval_pair_length_profile(success_pair_length_profile)
        print_dict(success_js_metrics, logger)

    if len(success_atom_types) > 0:
        atom_type_js = eval_atom_type.eval_atom_type_distribution(success_atom_types)
        logger.info('Atom type JS: %.4f' % atom_type_js)

    if args.save and len(success_pair_dist) > 0:
        eval_bond_length.plot_distance_hist(success_pair_length_profile,
                                            metrics=success_js_metrics,
                                            save_path=os.path.join(result_path, f'pair_dist_hist_{args.eval_step}.png'))

    logger.info('Number of reconstructed mols: %d, complete mols: %d, evaluated mols: %d' % (
        n_recon_success, n_complete, len(results)))

    if len(results) > 0:
        qed = [r['chem_results']['qed'] for r in results]
        sa = [r['chem_results']['sa'] for r in results]
        logger.info('QED:   Mean: %.3f Median: %.3f' % (np.mean(qed), np.median(qed)))
        logger.info('SA:    Mean: %.3f Median: %.3f' % (np.mean(sa), np.median(sa)))
        
        if args.docking_mode == 'qvina':
            vina = [r['vina'][0]['affinity'] for r in results if r['vina'] is not None]
            if vina:
                logger.info('Vina:  Mean: %.3f Median: %.3f' % (np.mean(vina), np.median(vina)))
        elif args.docking_mode in ['vina_dock', 'vina_score']:
            vina_score_only = [r['vina']['score_only'][0]['affinity'] for r in results if r['vina'] and r['vina']['score_only']]
            vina_min = [r['vina']['minimize'][0]['affinity'] for r in results if r['vina'] and r['vina']['minimize']]
            if vina_score_only:
                logger.info('Vina Score:  Mean: %.3f Median: %.3f' % (np.mean(vina_score_only), np.median(vina_score_only)))
            if vina_min:
                logger.info('Vina Min  :  Mean: %.3f Median: %.3f' % (np.mean(vina_min), np.median(vina_min)))
            if args.docking_mode == 'vina_dock':
                vina_dock = [r['vina']['dock'][0]['affinity'] for r in results if r['vina'] and r['vina'].get('dock')]
                if vina_dock:
                    logger.info('Vina Dock :  Mean: %.3f Median: %.3f' % (np.mean(vina_dock), np.median(vina_dock)))

        # check ring distribution
        ring_sizes = [r['chem_results']['ring_size'] for r in results]
        if ring_sizes:
            print_ring_ratio(ring_sizes, logger)

    if args.save:
        torch.save({
            'stability': validity_dict,
            'bond_length': all_bond_dist,
            'all_results': results
        }, os.path.join(result_path, f'metrics_{args.eval_step}.pt'))