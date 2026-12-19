"""
在 evaluate_diffusion.py 之后运行：统计 high affinity (HF) 与 diversity。

从 ./results/vina{idx}.pkl（每个 pocket 一个文件）组装为与 evaluate.py 相同的
List[List[mol_params]] 结构，再计算 HF%% / Diversity 等指标。
"""
import argparse
import os
import pickle
import re
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import torch
from glob import glob
from rdkit import Chem, DataStructs
from tqdm import tqdm


def tanimoto_sim(mol_a, mol_b):
    fp1 = Chem.RDKFingerprint(mol_a)
    fp2 = Chem.RDKFingerprint(mol_b)
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def diversity(mol_list):
    if len(mol_list) < 2:
        return None
    sum_sim = 0.0
    for i in range(len(mol_list)):
        for j in range(i + 1, len(mol_list)):
            sim = tanimoto_sim(mol_list[i], mol_list[j])
            sum_sim += sim * 2
    return 1.0 - sum_sim / (len(mol_list) * (len(mol_list) - 1))


def get_dock_affinity(record):
    """与 evaluate.py 一致，优先使用 vina dock 亲和力。"""
    vina = record.get('vina')
    if vina is None:
        return None
    if 'dock' in vina and vina['dock']:
        return vina['dock'][0]['affinity']
    return None


def load_per_pocket_results(vina_dir):
    """从 vina0.pkl, vina1.pkl, ... 加载每个 pocket 的评估结果列表。"""
    fn_list = glob(os.path.join(vina_dir, 'vina*.pkl'))
    if not fn_list:
        raise FileNotFoundError(f'No vina*.pkl found under {vina_dir}')

    index_to_fn = {}
    for fn in fn_list:
        m = re.search(r'vina(\d+)\.pkl$', os.path.basename(fn))
        if m is None:
            continue
        index_to_fn[int(m.group(1))] = fn

    if not index_to_fn:
        raise FileNotFoundError(f'No valid vina{{idx}}.pkl under {vina_dir}')

    max_idx = max(index_to_fn)
    per_pocket = [[] for _ in range(max_idx + 1)]
    for idx, fn in sorted(index_to_fn.items()):
        with open(fn, 'rb') as f:
            per_pocket[idx] = pickle.load(f)
    return per_pocket


def load_reference_vina(reference_path):
    reference_results = torch.load(reference_path, map_location='cpu')
    if reference_results and isinstance(reference_results[0], list):
        flat_ref = [r for pr in reference_results for r in pr]
    else:
        flat_ref = list(reference_results)
    vina_ref = []
    for r in flat_ref:
        aff = get_dock_affinity(r)
        if aff is not None:
            vina_ref.append(aff)
    return vina_ref


def compute_high_affinity(vina_ref, results, logger, result_txt):
    percentage_good = []
    num_docked = []
    qed_good, sa_good = [], []

    n_pockets = min(len(vina_ref), len(results))
    if len(vina_ref) != len(results):
        logger.warning(
            'Reference pockets (%d) != result pockets (%d), use first %d.',
            len(vina_ref), len(results), n_pockets,
        )

    for i in range(n_pockets):
        if not results[i]:
            continue
        score_ref = vina_ref[i]
        pocket_results = [r for r in results[i] if get_dock_affinity(r) is not None]
        num_docked.append(len(pocket_results))
        if not pocket_results:
            continue

        scores_gen = []
        for docked in pocket_results:
            aff = get_dock_affinity(docked)
            scores_gen.append(aff)
            if aff <= score_ref:
                chem = docked.get('chem_results') or {}
                qed_good.append(chem.get('qed', np.nan))
                sa_good.append(chem.get('sa', np.nan))
        scores_gen = np.array(scores_gen)
        percentage_good.append((scores_gen <= score_ref).mean())

    if len(percentage_good) == 0:
        logger.warning('Skip high affinity: no docked pockets with valid reference.')
        with open(result_txt, 'a') as f:
            f.write('[HF%%] skipped: no valid pockets\n')
        return

    percentage_good = np.array(percentage_good)
    lines = [
        '[HF%%]  Avg: %.2f%% | Med: %.2f%%' % (
            np.mean(percentage_good) * 100, np.median(percentage_good) * 100),
        '[HF-QED]  Avg: %.4f | Med: %.4f' % (
            np.mean(qed_good) * 100 if qed_good else float('nan'),
            np.median(qed_good) * 100 if qed_good else float('nan')),
        '[HF-SA]   Avg: %.4f | Med: %.4f' % (
            np.mean(sa_good) * 100 if sa_good else float('nan'),
            np.median(sa_good) * 100 if sa_good else float('nan')),
        '[Success%%] %.2f%%' % (np.mean(percentage_good > 0) * 100),
    ]
    for line in lines:
        logger.info(line)
    with open(result_txt, 'a') as f:
        for line in lines:
            f.write(line + '\n')


def print_diversity(results, logger, result_txt):
    div_list = []
    for result in tqdm(results, desc='Diversity'):
        if not result:
            continue
        mol_list = [r['mol'] for r in result if r.get('mol') is not None]
        if len(mol_list) < 2:
            continue
        div = diversity(mol_list)
        if div is not None:
            div_list.append(div)

    if not div_list:
        logger.warning('Skip diversity: need >=2 mols per pocket.')
        with open(result_txt, 'a') as f:
            f.write('[Diversity] skipped: insufficient molecules\n')
        return

    line = '[Diversity] Avg: %.4f | Med: %.4f' % (np.mean(div_list), np.median(div_list))
    logger.info(line)
    with open(result_txt, 'a') as f:
        f.write(line + '\n')


def summarize_flat_vina(results_flat, logger, result_txt, docking_mode='vina_dock'):
    """汇总所有成功分子的 Vina / QED / SA（与 evaluate.py 前半段一致）。"""
    vina_scores_list, vina_dock_list, vina_min_list = [], [], []
    qed_list, sa_list, logp_list, lipinski_list = [], [], [], []

    for r in results_flat:
        vina = r.get('vina')
        if vina is None:
            continue
        if vina.get('score_only'):
            vina_scores_list.append(vina['score_only'][0]['affinity'])
        if vina.get('dock'):
            vina_dock_list.append(vina['dock'][0]['affinity'])
        if vina.get('minimize'):
            vina_min_list.append(vina['minimize'][0]['affinity'])
        chem = r.get('chem_results') or {}
        qed_list.append(chem.get('qed', np.nan))
        sa_list.append(chem.get('sa', np.nan))
        logp_list.append(chem.get('logp', np.nan))
        lipinski_list.append(chem.get('lipinski', np.nan))

    if not vina_dock_list:
        logger.warning('No docked molecules for flat summary.')
        return

    lines = [
        'vina_scores: mean: %.4f median: %.4f' % (
            np.mean(vina_scores_list), np.median(vina_scores_list)),
        'vina_dock: mean: %.4f median: %.4f' % (
            np.mean(vina_dock_list), np.median(vina_dock_list)),
        'vina_min: mean: %.4f median: %.4f' % (
            np.mean(vina_min_list), np.median(vina_min_list)),
        'qed: mean: %.4f median: %.4f' % (np.mean(qed_list), np.median(qed_list)),
        'sa: mean: %.4f median: %.4f' % (np.mean(sa_list), np.median(sa_list)),
        'logp: mean: %.4f median: %.4f' % (np.mean(logp_list), np.median(logp_list)),
        'lipinski: mean: %.4f median: %.4f' % (
            np.mean(lipinski_list), np.median(lipinski_list)),
        'LogP Ratio: %.3f' % (
            sum(1 for x in logp_list if -0.4 <= x <= 5.6) / len(logp_list)),
    ]
    for line in lines:
        logger.info(line)
    with open(result_txt, 'w') as f:
        for line in lines:
            f.write(line + '\n')

    from utils.lh_eval import compute_topk_metrics
    logger.info('=' * 60)
    logger.info('Top-k per pocket')
    logger.info('=' * 60)
    summary = compute_topk_metrics(
        results_flat, docking_mode, topks=(1, 5, 10, 20), logger=logger)
    with open(result_txt, 'a') as f:
        f.write('\n--- Top-k per pocket ---\n')
        f.write('n_pockets: %d\n' % summary.get('n_pockets', 0))
        for name, metric_summary in summary.items():
            if name in ('n_pockets', 'topks') or not isinstance(metric_summary, dict):
                continue
            f.write('[%s]\n' % name)
            for k in sorted(metric_summary):
                stats = metric_summary[k]
                f.write('  Top-%d: mean: %.4f median: %.4f (%d pockets)\n' % (
                    k, stats['mean'], stats['median'], stats['n_pockets']))


def main():
    parser = argparse.ArgumentParser(
        description='Post-evaluate: high affinity & diversity after evaluate_diffusion',
    )
    parser.add_argument(
        '--sample_path', type=str, required=True,
        help='采样结果目录，如 ./results/temp4',
    )
    parser.add_argument(
        '--vina_dir', type=str, default='',
        help='vina*.pkl 目录，默认与 sample_path 相同',
    )
    parser.add_argument(
        '--reference_path', type=str,
        default='/home/gouyuxin/PAFlow/scripts/crossdocked_test_vina_docked.pt',
        help='参考配体 Vina dock 分数（每个 pocket 一个）',
    )
    parser.add_argument(
        '--output_dir', type=str, default='',
        help='输出目录，默认 sample_path/eval_results',
    )
    args = parser.parse_args()

    vina_dir = args.vina_dir or os.path.abspath(args.sample_path)
    output_dir = args.output_dir or os.path.join(args.sample_path, 'eval_results')
    os.makedirs(output_dir, exist_ok=True)

    from utils import misc
    logger = misc.get_logger('eval_post', log_dir=output_dir)

    logger.info('Loading per-pocket results from %s', vina_dir)
    per_pocket = load_per_pocket_results(vina_dir)
    n_nonempty = sum(1 for p in per_pocket if p)
    logger.info('Loaded %d pockets (%d non-empty)', len(per_pocket), n_nonempty)

    processed_pt = os.path.join(output_dir, 'processed_results.pt')
    torch.save(per_pocket, processed_pt)
    logger.info('Saved %s', processed_pt)

    result_txt = os.path.join(output_dir, 'results_hf_div.txt')
    results_flat = [r for pocket in per_pocket for r in pocket]
    summarize_flat_vina(results_flat, logger, result_txt)

    if not os.path.isfile(args.reference_path):
        logger.error('Reference file not found: %s', args.reference_path)
        logger.error('Skip high affinity. Set --reference_path to crossdocked_test_vina_docked.pt')
    else:
        vina_ref = load_reference_vina(args.reference_path)
        logger.info('Reference pockets with dock score: %d', len(vina_ref))
        compute_high_affinity(vina_ref, per_pocket, logger, result_txt)

    print_diversity(per_pocket, logger, result_txt)
    logger.info('Done. See %s', result_txt)


if __name__ == '__main__':
    main()
