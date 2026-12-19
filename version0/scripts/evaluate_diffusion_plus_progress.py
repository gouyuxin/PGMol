"""
基于 evaluate_diffusion_plus.py，额外在每处理完一组（一个 result_*.pt）后打印：
1. 当前组的评估指标
2. 截至当前所有已处理组的累计平均指标
"""
import argparse
import copy
import os
import sys
sys.path.append(os.path.abspath('./'))

import numpy as np
from rdkit import Chem
from rdkit import RDLogger
import torch
from tqdm.auto import tqdm
from glob import glob
from collections import Counter

from utils.evaluation import eval_atom_type, scoring_func, analyze, eval_bond_length
from utils import misc, reconstruct, transforms
from utils.evaluation.docking_qvina import QVinaDockingTask
from utils.evaluation.docking_vina import VinaDockingTask

from utils.lh_eval import eval_result, load_saved_results, compute_topk_metrics
import pickle


def _normalize_pos_traj(traj_list):
    """只保留合法的轨迹 ndarray，兼容旧版 all_step_pos += stack 导致的重复项。"""
    normalized = []
    for item in traj_list:
        if isinstance(item, np.ndarray) and item.ndim >= 2:
            normalized.append(item)
        elif isinstance(item, (list, tuple)) and len(item) > 0:
            try:
                normalized.append(np.stack(item))
            except (ValueError, TypeError):
                pass
    return normalized if normalized else list(traj_list)


def _broadcast_pred_exp(pred_exp, num_samples):
    if pred_exp is None:
        return [None] * num_samples
    if isinstance(pred_exp, list):
        if len(pred_exp) == num_samples:
            return pred_exp
        if len(pred_exp) == 1:
            return pred_exp * num_samples
    arr = np.asarray(pred_exp, dtype=object)
    if arr.ndim == 0:
        return [pred_exp] * num_samples
    if len(arr) == num_samples:
        return list(arr)
    if len(arr) == 1:
        return [arr[0]] * num_samples
    return [None] * num_samples


def _align_exp_atom_traj(exp_atom_traj, num_samples):
    if not exp_atom_traj:
        return [None] * num_samples
    if len(exp_atom_traj) >= num_samples:
        return list(exp_atom_traj[:num_samples])
    return list(exp_atom_traj) + [None] * (num_samples - len(exp_atom_traj))


def _get_atom_exp(mol, pred_exp_atom_weight=None):
    atom_exp = {}
    if mol is None:
        return atom_exp
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        if atom.HasProp('_affinity_weight'):
            atom_exp[idx] = float(atom.GetProp('_affinity_weight'))
        elif pred_exp_atom_weight is not None and idx < len(pred_exp_atom_weight):
            atom_exp[idx] = float(pred_exp_atom_weight[idx])
    return atom_exp


def _prepare_eval_samples(r):
    gen_mols = r.get('gen_mols', [])
    num_samples = len(gen_mols)
    if num_samples == 0:
        return []

    pos_traj = _normalize_pos_traj(r.get('pred_ligand_pos_traj', []))
    v_traj = list(r.get('pred_ligand_v_traj', []))
    if len(pos_traj) > num_samples:
        pos_traj = pos_traj[-num_samples:]
    if len(pos_traj) < num_samples:
        pos_traj = pos_traj + [None] * (num_samples - len(pos_traj))
    else:
        pos_traj = pos_traj[:num_samples]
    if len(v_traj) < num_samples:
        v_traj = v_traj + [None] * (num_samples - len(v_traj))
    else:
        v_traj = v_traj[:num_samples]

    pred_exp_list = _broadcast_pred_exp(r.get('pred_exp'), num_samples)
    exp_atom_traj = _align_exp_atom_traj(r.get('pred_exp_atom_traj', []), num_samples)

    return [
        (pos_traj[i], v_traj[i], pred_exp_list[i], exp_atom_traj[i], gen_mols[i])
        for i in range(num_samples)
    ]


def _result_pdb_index(path):
    return int(os.path.basename(path)[:-3].split('_')[-1])


def _vina_pdb_index(path):
    return int(os.path.basename(path)[4:-4])


def _eval_labeled(label, logger, args, save, **kwargs):
    """打印带标题的评估结果；中间过程默认不写盘，避免覆盖最终 metrics。"""
    logger.info('=' * 60)
    logger.info(label)
    logger.info('=' * 60)
    eval_args = copy.copy(args)
    eval_args.save = save
    eval_result(logger=logger, args=eval_args, **kwargs)


def _run_from_saved(args, result_path, logger):
    """直接从已保存的 metrics / processed_results 计算 Top-k 等指标。"""
    eval_results_dir = args.from_saved
    if not os.path.isdir(eval_results_dir):
        eval_results_dir = os.path.join(args.sample_path, 'eval_results')
    logger.info('Loading saved results from %s', eval_results_dir)
    results, source_path = load_saved_results(eval_results_dir, eval_step=args.eval_step)
    logger.info('Loaded %d molecules from %s', len(results) if not results or not isinstance(results[0], list) else sum(len(p) for p in results), source_path)

    logger.info('=' * 60)
    logger.info('[From saved] Top-k metrics')
    logger.info('=' * 60)
    compute_topk_metrics(results, args.docking_mode, topks=(1, 5, 10, 20), logger=logger)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval_pdbbind', action='store_true')
    parser.add_argument('--sample_path', type=str, default='/home/gouyuxin/PAFlow/results/bond_plus_plus_100')
    parser.add_argument('--verbose', type=eval, default=True)
    parser.add_argument('--eval_step', type=int, default=-1)
    parser.add_argument('--eval_num_examples', type=int, default=None)
    parser.add_argument('--start', type=int, default=0, help='start pdb index (inclusive)')
    parser.add_argument('--end', type=int, default=99, help='end pdb index (inclusive)')
    parser.add_argument('--save', type=eval, default=True)
    parser.add_argument('--protein_root', type=str, default='./data/test_set/')
    parser.add_argument('--atom_enc_mode', type=str, default='add_aromatic')
    parser.add_argument(
        '--docking_mode', type=str, default='vina_dock',
        choices=['qvina', 'vina_score', 'vina_dock', 'none'],
    )
    parser.add_argument('--exhaustiveness', type=int, default=16)
    parser.add_argument(
        '--from_saved', type=str, default=None,
        help='直接从 eval_results 目录读取 metrics_*.pt 或 processed_results.pt 并计算 Top-1；'
             '可传目录路径，或留空时从 sample_path/eval_results 读取',
    )
    parser.add_argument(
        '--skip_existing', action='store_true',
        help='若 sample_path 下已有 vina{idx}.pkl（及 ideally processed_count{idx}.pkl），'
             '则跳过该 PDB 的 chem/docking，直接读缓存继续评估未完成的 index',
    )
    args = parser.parse_args()

    result_path = os.path.join(args.sample_path, 'eval_results')
    os.makedirs(result_path, exist_ok=True)
    logger = misc.get_logger('evaluate_progress', log_dir=result_path)
    if not args.verbose:
        RDLogger.DisableLog('rdApp.*')

    if args.from_saved is not None:
        _run_from_saved(args, result_path, logger)
        return

    results_fn_list = glob(os.path.join(args.sample_path, '*result_*.pt'))
    results_fn_list = sorted(results_fn_list, key=_result_pdb_index)
    results_fn_list = [
        fn for fn in results_fn_list
        if args.start <= _result_pdb_index(fn) <= args.end
    ]
    if args.eval_num_examples is not None:
        results_fn_list = results_fn_list[:args.eval_num_examples]
    num_examples = len(results_fn_list)
    logger.info(
        f'Load generated data done! {num_examples} examples in total '
        f'(pdb index {args.start}~{args.end}).'
    )

    num_samples = 0
    all_mol_stable, all_atom_stable, all_n_atom = 0, 0, 0
    n_recon_success, n_eval_success, n_complete = 0, 0, 0
    results = []
    all_pair_dist, all_bond_dist = [], []
    all_atom_types = Counter()
    success_pair_dist, success_atom_types = [], Counter()

    num_samples_single = 0
    all_mol_stable_single, all_atom_stable_single, all_n_atom_single = 0, 0, 0
    n_recon_success_single, n_eval_success_single, n_complete_single = 0, 0, 0
    all_pair_dist_single, all_bond_dist_single = [], []
    all_atom_types_single = Counter()
    success_pair_dist_single, success_atom_types_single = [], Counter()

    all_results_cumulative = []
    groups_processed = 0
    first_pdb_idx = None

    cache_dir = os.path.abspath(args.sample_path)
    os.makedirs(cache_dir, exist_ok=True)

    processed_count = -1
    resume_from = 0
    processed_count_path = os.path.join(cache_dir, f'processed_count{resume_from - 1}.pkl')

    if resume_from > 0:
        processed_metric = pickle.load(open(processed_count_path, "rb"))
        all_mol_stable = processed_metric["all_mol_stable"]
        all_atom_stable = processed_metric["all_atom_stable"]
        all_n_atom = processed_metric["all_n_atom"]
        n_recon_success = processed_metric["n_recon_success"]
        n_eval_success = processed_metric["n_eval_success"]
        n_complete = processed_metric["n_complete"]
        num_samples = processed_metric["num_samples"]
        all_pair_dist = processed_metric["all_pair_dist"]
        all_bond_dist = processed_metric["all_bond_dist"]
        all_atom_types = processed_metric["all_atom_types"]
        success_pair_dist = processed_metric["success_pair_dist"]
        success_atom_types = processed_metric["success_atom_types"]
        processed_count = processed_metric["processed_count"]

        logger.info(f"resume from pdb index {resume_from}")
        results_fn_list = [
            fn for fn in results_fn_list if _result_pdb_index(fn) >= resume_from
        ]

        resumed_vina_list = sorted(
            [
                fn for fn in glob(os.path.join(cache_dir, 'vina*.pkl'))
                if args.start <= _vina_pdb_index(fn) < resume_from
            ],
            key=_vina_pdb_index,
        )
        for fn in resumed_vina_list:
            with open(fn, 'rb') as f:
                all_results_cumulative.extend(pickle.load(f))
        if resumed_vina_list:
            first_pdb_idx = _vina_pdb_index(resumed_vina_list[0])
            groups_processed = len(resumed_vina_list)

    for r_name in tqdm(results_fn_list, desc='Eval'):
        pdb_idx = _result_pdb_index(r_name)
        logger.info(f'Evaluate {r_name} (pdb index {pdb_idx})**********************')

        processed_count_path = os.path.join(cache_dir, f'processed_count{pdb_idx}.pkl')
        vina_pkl_path = os.path.join(cache_dir, f'vina{pdb_idx}.pkl')

        # 已有 vina 缓存：跳过耗时评估，直接读结果
        if args.skip_existing and os.path.isfile(vina_pkl_path):
            with open(vina_pkl_path, 'rb') as f:
                results = pickle.load(f)
            if os.path.isfile(processed_count_path):
                with open(processed_count_path, 'rb') as f:
                    cached = pickle.load(f)
                all_mol_stable = cached['all_mol_stable']
                all_atom_stable = cached['all_atom_stable']
                all_n_atom = cached['all_n_atom']
                n_recon_success = cached['n_recon_success']
                n_eval_success = cached['n_eval_success']
                n_complete = cached['n_complete']
                num_samples = cached['num_samples']
                all_pair_dist = cached['all_pair_dist']
                all_bond_dist = cached['all_bond_dist']
                all_atom_types = cached['all_atom_types']
                success_pair_dist = cached['success_pair_dist']
                success_atom_types = cached['success_atom_types']
                processed_count = cached.get('processed_count', processed_count)
            else:
                logger.warning(
                    f'Found {vina_pkl_path} but missing {processed_count_path}; '
                    f'only reuse vina molecules, cumulative metrics may be incomplete.'
                )

            groups_processed += 1
            if first_pdb_idx is None:
                first_pdb_idx = pdb_idx

            logger.info(
                f'[Skip existing] pdb {pdb_idx}: loaded {len(results)} mols from {vina_pkl_path}'
            )
            all_results_cumulative.extend(results)

            if num_samples > 0:
                _eval_labeled(
                    f'[Running average] pdb {first_pdb_idx}~{pdb_idx} '
                    f'({groups_processed} groups, {num_samples} samples) [cached]',
                    logger, args, save=False,
                    all_mol_stable=all_mol_stable,
                    all_atom_stable=all_atom_stable,
                    n_recon_success=n_recon_success,
                    n_eval_success=n_eval_success,
                    n_complete=n_complete,
                    num_samples=num_samples,
                    all_n_atom=all_n_atom,
                    all_bond_dist=all_bond_dist,
                    success_pair_dist=success_pair_dist,
                    success_atom_types=success_atom_types,
                    results=all_results_cumulative,
                    result_path=result_path,
                )

            results = []
            num_samples_single = 0
            all_mol_stable_single, all_atom_stable_single, all_n_atom_single = 0, 0, 0
            n_recon_success_single, n_eval_success_single, n_complete_single = 0, 0, 0
            all_pair_dist_single, all_bond_dist_single = [], []
            all_atom_types_single = Counter()
            success_pair_dist_single, success_atom_types_single = [], Counter()
            continue

        r = torch.load(r_name)
        eval_samples = _prepare_eval_samples(r)
        num_samples += len(eval_samples)
        num_samples_single += len(eval_samples)

        for sample_idx, (pred_pos, pred_v, pred_exp_score, pred_exp_atom_weight, gen_mol) in enumerate(eval_samples):
            processed_count += 1

            if gen_mol is None:
                if args.verbose:
                    logger.warning('Reconstruct failed (None mol) %s' % f'{pdb_idx}_{sample_idx}')
                continue
            if pred_pos is None or pred_v is None:
                if args.verbose:
                    logger.warning('Missing trajectory %s' % f'{pdb_idx}_{sample_idx}')
                continue

            pred_pos = pred_pos[args.eval_step]
            pred_v = pred_v[args.eval_step]
            pred_exp = pred_exp_score
            if pred_exp_atom_weight is not None:
                pred_exp_atom_weight = pred_exp_atom_weight[args.eval_step]

            pred_atom_type = transforms.get_atomic_number_from_index(pred_v, mode=args.atom_enc_mode)
            all_atom_types += Counter(pred_atom_type)
            all_atom_types_single += Counter(pred_atom_type)

            r_stable = analyze.check_stability(pred_pos, pred_atom_type)
            all_mol_stable += r_stable[0]
            all_atom_stable += r_stable[1]
            all_n_atom += r_stable[2]
            all_mol_stable_single += r_stable[0]
            all_atom_stable_single += r_stable[1]
            all_n_atom_single += r_stable[2]

            pair_dist = eval_bond_length.pair_distance_from_pos_v(pred_pos, pred_atom_type)
            all_pair_dist += pair_dist
            all_pair_dist_single += pair_dist

            try:
                mol = gen_mol
                smiles = Chem.MolToSmiles(mol)
            except (reconstruct.MolReconsError, TypeError, ValueError):
                if args.verbose:
                    logger.warning('Reconstruct failed %s' % f'{pdb_idx}_{sample_idx}')
                continue
            n_recon_success += 1
            n_recon_success_single += 1

            if '.' in smiles:
                continue
            n_complete += 1
            n_complete_single += 1

            try:
                chem_results = scoring_func.get_chem(mol)
                if args.docking_mode == 'qvina':
                    vina_task = QVinaDockingTask.from_generated_mol(
                        mol, r['data'].protein_filename, protein_root=args.protein_root)
                    vina_results = vina_task.run_sync()
                elif args.docking_mode in ['vina_score', 'vina_dock']:
                    if args.eval_pdbbind:
                        logger.info('eval pdbbind')
                        protein_fn = os.path.join(
                            os.path.dirname(r['data'].ligand_filename),
                            os.path.basename(r['data'].ligand_filename)[:4] + '_protein.pdb'
                        )
                    else:
                        logger.info(f'eval other dataset [{sample_idx}]')
                        protein_fn = os.path.join(
                            os.path.dirname(r['data'].ligand_filename),
                            os.path.basename(r['data'].ligand_filename)[:10] + '.pdb'
                        )
                    vina_task = VinaDockingTask.from_generated_mol(
                        mol, protein_fn, protein_root=args.protein_root)
                    score_only_results = vina_task.run(mode='score_only', exhaustiveness=args.exhaustiveness)
                    minimize_results = vina_task.run(mode='minimize', exhaustiveness=args.exhaustiveness)
                    vina_results = {
                        'score_only': score_only_results,
                        'minimize': minimize_results
                    }
                    if args.docking_mode == 'vina_dock':
                        docking_results = vina_task.run(mode='dock', exhaustiveness=args.exhaustiveness)
                        vina_results['dock'] = docking_results
                    sdf_path = os.path.join(result_path, f"sdf_{r_name[:-3].split('_')[-1]}")
                    os.makedirs(sdf_path, exist_ok=True)
                    writer = Chem.SDWriter(os.path.join(sdf_path, f'res_{sample_idx}.sdf'))
                    writer.write(mol)
                    writer.close()
                else:
                    vina_results = None

                n_eval_success += 1
                n_eval_success_single += 1
            except Exception:
                if args.verbose:
                    logger.warning('Evaluation failed for %s' % f'{pdb_idx}_{sample_idx}')
                continue

            bond_dist = eval_bond_length.bond_distance_from_mol(mol)
            all_bond_dist += bond_dist
            all_bond_dist_single += bond_dist

            success_pair_dist += pair_dist
            success_atom_types += Counter(pred_atom_type)
            success_pair_dist_single += pair_dist
            success_atom_types_single += Counter(pred_atom_type)

            mol_params = {
                'mol': mol,
                'smiles': smiles,
                'ligand_filename': r['data'].ligand_filename,
                'pred_pos': pred_pos,
                'pred_v': pred_v,
                'chem_results': chem_results,
                'vina': vina_results,
                'pred_exp': pred_exp,
                'atom_exp': _get_atom_exp(mol, pred_exp_atom_weight),
            }
            results.append(mol_params)

        results_count = {
            'all_mol_stable': all_mol_stable,
            'all_atom_stable': all_atom_stable,
            'all_atom_types': all_atom_types,
            'n_recon_success': n_recon_success,
            'n_eval_success': n_eval_success,
            'n_complete': n_complete,
            'num_samples': num_samples,
            'all_n_atom': all_n_atom,
            'all_pair_dist': all_pair_dist,
            'all_bond_dist': all_bond_dist,
            'success_pair_dist': success_pair_dist,
            'success_atom_types': success_atom_types,
            "processed_count": processed_count
        }

        processed_count_path = os.path.join(cache_dir, f'processed_count{pdb_idx}.pkl')
        vina_pkl_path = os.path.join(cache_dir, f'vina{pdb_idx}.pkl')
        pickle.dump(results_count, open(processed_count_path, 'wb'))
        pickle.dump(results, open(vina_pkl_path, 'wb'))

        groups_processed += 1
        if first_pdb_idx is None:
            first_pdb_idx = pdb_idx

        logger.info('This eval sample is %s' % f'{pdb_idx}')
        if num_samples_single == 0:
            logger.warning('Skip eval metrics for this sample: no samples in result file.')
        else:
            _eval_labeled(
                f'[Current group] pdb index {pdb_idx} ({num_samples_single} samples)',
                logger, args, save=False,
                all_mol_stable=all_mol_stable_single,
                all_atom_stable=all_atom_stable_single,
                n_recon_success=n_recon_success_single,
                n_eval_success=n_eval_success_single,
                n_complete=n_complete_single,
                num_samples=num_samples_single,
                all_n_atom=all_n_atom_single,
                all_bond_dist=all_bond_dist_single,
                success_pair_dist=success_pair_dist_single,
                success_atom_types=success_atom_types_single,
                results=results,
                result_path=result_path,
            )

        all_results_cumulative.extend(results)

        if num_samples > 0:
            _eval_labeled(
                f'[Running average] pdb {first_pdb_idx}~{pdb_idx} '
                f'({groups_processed} groups, {num_samples} samples)',
                logger, args, save=False,
                all_mol_stable=all_mol_stable,
                all_atom_stable=all_atom_stable,
                n_recon_success=n_recon_success,
                n_eval_success=n_eval_success,
                n_complete=n_complete,
                num_samples=num_samples,
                all_n_atom=all_n_atom,
                all_bond_dist=all_bond_dist,
                success_pair_dist=success_pair_dist,
                success_atom_types=success_atom_types,
                results=all_results_cumulative,
                result_path=result_path,
            )
        else:
            logger.warning('Skip running average: no samples evaluated yet.')

        results = []
        num_samples_single = 0
        all_mol_stable_single, all_atom_stable_single, all_n_atom_single = 0, 0, 0
        n_recon_success_single, n_eval_success_single, n_complete_single = 0, 0, 0
        all_pair_dist_single, all_bond_dist_single = [], []
        all_atom_types_single = Counter()
        success_pair_dist_single, success_atom_types_single = [], Counter()

    logger.info('*************** Final summary (all samples) ***************')
    with open(processed_count_path, 'rb') as f:
        all_count = pickle.load(f)
        all_mol_stable = all_count['all_mol_stable']
        all_atom_stable = all_count['all_atom_stable']
        all_n_atom = all_count['all_n_atom']
        n_recon_success = all_count['n_recon_success']
        n_eval_success = all_count['n_eval_success']
        n_complete = all_count['n_complete']
        num_samples = all_count['num_samples']
        all_pair_dist = all_count['all_pair_dist']
        all_bond_dist = all_count['all_bond_dist']
        success_pair_dist = all_count['success_pair_dist']
        success_atom_types = all_count['success_atom_types']

    my_fn_list = sorted(
        [
            fn for fn in glob(os.path.join(cache_dir, 'vina*.pkl'))
            if args.start <= _vina_pdb_index(fn) <= args.end
        ],
        key=_vina_pdb_index,
    )

    results = []
    for fn in my_fn_list:
        with open(fn, 'rb') as f:
            results += pickle.load(f)

    if num_samples == 0:
        logger.warning('Skip final aggregate metrics: no samples evaluated.')
    else:
        _eval_labeled(
            f'[Final aggregate] pdb {args.start}~{args.end} ({num_samples} samples)',
            logger, args, save=args.save,
            all_mol_stable=all_mol_stable,
            all_atom_stable=all_atom_stable,
            n_recon_success=n_recon_success,
            n_eval_success=n_eval_success,
            n_complete=n_complete,
            num_samples=num_samples,
            all_n_atom=all_n_atom,
            all_bond_dist=all_bond_dist,
            success_pair_dist=success_pair_dist,
            success_atom_types=success_atom_types,
            results=results,
            result_path=result_path,
        )


if __name__ == '__main__':
    main()
