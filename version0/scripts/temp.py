import torch
import numpy as np
from rdkit import Chem, DataStructs
from tqdm import tqdm
import matplotlib.pyplot as plt

############################################
# 基础工具函数
############################################

def mol_centroid(mol, conf_id=0):
    conf = mol.GetConformer(conf_id)
    coords = np.array(
        [list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    )
    return coords.mean(axis=0)

def centroid_distance(mol1, mol2):
    c1 = mol_centroid(mol1)
    c2 = mol_centroid(mol2)
    return np.linalg.norm(c1 - c2)

def tanimoto_sim(mol, ref):
    fp1 = Chem.RDKFingerprint(ref)
    fp2 = Chem.RDKFingerprint(mol)
    return DataStructs.TanimotoSimilarity(fp1, fp2)

def diversity(mol_list):
    sum_sim = 0
    for i in range(len(mol_list)):
        for j in range(i + 1, len(mol_list)):
            sim = tanimoto_sim(mol_list[i], mol_list[j])
            sum_sim += sim * 2
    return 1 - sum_sim / (len(mol_list) * (len(mol_list) - 1))


############################################
# 原有 HF 统计
############################################

def compute_high_affinity(vina_ref, results, result_txt):
    percentage_good = []
    num_docked = []
    qed_good, sa_good = [], []

    for i in range(len(results)):
        if results[i] == []:
            continue

        score_ref = vina_ref[i]
        pocket_results = [r for r in results[i] if r['vina'] is not None]
        num_docked.append(len(pocket_results))

        scores_gen = []
        for docked in pocket_results:
            aff = docked['vina']['dock'][0]['affinity']
            scores_gen.append(aff)
            if aff <= score_ref:
                qed_good.append(docked['chem_results']['qed'])
                sa_good.append(docked['chem_results']['sa'])

        scores_gen = np.array(scores_gen)
        percentage_good.append((scores_gen <= score_ref).mean())

    percentage_good = np.array(percentage_good)

    print('[HF%%] Avg: %.2f%% | Med: %.2f%%'
          % (percentage_good.mean() * 100, np.median(percentage_good) * 100))
    print('[HF-QED] Avg: %.4f | Med: %.4f'
          % (np.mean(qed_good), np.median(qed_good)))
    print('[HF-SA] Avg: %.4f | Med: %.4f'
          % (np.mean(sa_good), np.median(sa_good)))
    print('[Success%%] %.2f%%'
          % (np.mean(percentage_good > 0) * 100))

    with open(result_txt, "a") as f:
        f.write('[HF%%] Avg: %.2f%% | Med: %.2f%%\n'
                % (percentage_good.mean() * 100, np.median(percentage_good) * 100))
        f.write('[HF-QED] Avg: %.4f | Med: %.4f\n'
                % (np.mean(qed_good), np.median(qed_good)))
        f.write('[HF-SA] Avg: %.4f | Med: %.4f\n'
                % (np.mean(sa_good), np.median(sa_good)))
        f.write('[Success%%] %.2f%%\n'
                % (np.mean(percentage_good > 0) * 100))


############################################
# 质心距离 + 亲和力统计（新增）
############################################

def compute_centroid_affinity(results, reference_results, result_txt):
    dist_list = []
    gen_aff_list = []
    ref_aff_list = []

    for i in range(len(results)):
        if results[i] == []:
            continue

        ref = reference_results[i]
        ref_mol = ref['mol']
        ref_aff = ref['vina']['dock'][0]['affinity']

        for r in results[i]:
            if r['vina'] is None:
                continue

            gen_mol = r['mol']
            gen_aff = r['vina']['dock'][0]['affinity']

            try:
                dist = centroid_distance(gen_mol, ref_mol)
            except:
                continue

            dist_list.append(dist)
            gen_aff_list.append(gen_aff)
            ref_aff_list.append(ref_aff)

    dist = np.array(dist_list)
    gen_aff = np.array(gen_aff_list)
    ref_aff = np.array(ref_aff_list)

    print('[Centroid Distance] Mean: %.3f Å | Med: %.3f Å'
          % (dist.mean(), np.median(dist)))
    print('[Gen Affinity] Mean: %.3f | Med: %.3f'
          % (gen_aff.mean(), np.median(gen_aff)))
    print('[Ref Affinity] Mean: %.3f | Med: %.3f'
          % (ref_aff.mean(), np.median(ref_aff)))

    corr = np.corrcoef(dist, gen_aff)[0, 1]
    print('[Distance–Affinity Corr] %.3f' % corr)

    with open(result_txt, "a") as f:
        f.write('[Centroid Distance] Mean: %.3f Å | Med: %.3f Å\n'
                % (dist.mean(), np.median(dist)))
        f.write('[Gen Affinity] Mean: %.3f | Med: %.3f\n'
                % (gen_aff.mean(), np.median(gen_aff)))
        f.write('[Ref Affinity] Mean: %.3f | Med: %.3f\n'
                % (ref_aff.mean(), np.median(ref_aff)))
        f.write('[Distance–Affinity Corr] %.3f\n' % corr)

    return dist, gen_aff


def count_affinity_better(results, reference_results):
    a, b = 0, 0

    for i in range(len(results)):
        if results[i] == []:
            continue

        ref_aff = reference_results[i]['vina']['dock'][0]['affinity']

        for r in results[i]:
            if r['vina'] is None:
                continue

            gen_aff = r['vina']['dock'][0]['affinity']

            if gen_aff < ref_aff:
                a += 1
            else:
                b += 1

    return a, b

def count_better_affinity_with_small_shift(
    results,
    reference_results,
    dist_th=1.0
):
    total_better = 0      # A
    better_and_close = 0  # B

    for i in range(len(results)):
        if results[i] == []:
            continue

        ref = reference_results[i]
        ref_mol = ref['mol']
        ref_aff = ref['vina']['dock'][0]['affinity']

        for r in results[i]:
            if r['vina'] is None:
                continue

            gen_aff = r['vina']['dock'][0]['affinity']
            if gen_aff >= ref_aff:
                continue   # 只看生成配体优于参考配体的

            total_better += 1

            gen_mol = r['mol']
            try:
                dist = centroid_distance(gen_mol, ref_mol)
            except:
                continue

            if dist <= dist_th:
                better_and_close += 1

    return total_better, better_and_close


############################################
# 主程序
############################################

results = torch.load(
    '/home/gouyuxin/PAFlow/results/official_100/eval_results/processed_results.pt'
    # '/home/gouyuxin/PAFlow2/results/official_361600/eval_results/processed_results.pt'
)
result_txt = (
    '/home/gouyuxin/PAFlow/results/official_100/eval_results/results.txt'
)

# 基础性质统计
vina_scores_list, vina_dock_list, vina_min_list = [], [], []
qed_list, sa_list, logp_list, lipinski_list = [], [], [], []

for result in results:
    for r in result:
        vina_scores_list.append(r['vina']['score_only'][0]['affinity'])
        vina_dock_list.append(r['vina']['dock'][0]['affinity'])
        vina_min_list.append(r['vina']['minimize'][0]['affinity'])
        qed_list.append(r['chem_results']['qed'])
        sa_list.append(r['chem_results']['sa'])
        logp_list.append(r['chem_results']['logp'])
        lipinski_list.append(r['chem_results']['lipinski'])

with open(result_txt, "w") as f:
    f.write('vina_scores: mean %.4f med %.4f\n'
            % (np.mean(vina_scores_list), np.median(vina_scores_list)))
    f.write('vina_dock: mean %.4f med %.4f\n'
            % (np.mean(vina_dock_list), np.median(vina_dock_list)))
    f.write('vina_min: mean %.4f med %.4f\n'
            % (np.mean(vina_min_list), np.median(vina_min_list)))
    f.write('qed: mean %.4f med %.4f\n'
            % (np.mean(qed_list), np.median(qed_list)))
    f.write('sa: mean %.4f med %.4f\n'
            % (np.mean(sa_list), np.median(sa_list)))
    f.write('logp: mean %.4f med %.4f\n'
            % (np.mean(logp_list), np.median(logp_list)))
    f.write('lipinski: mean %.4f med %.4f\n'
            % (np.mean(lipinski_list), np.median(lipinski_list)))

# 参考配体
reference_path = (
    '/home/gouyuxin/PAFlow/scripts/crossdocked_test_vina_docked.pt'
)
reference_results = torch.load(reference_path)

vina_ref = [
    r['vina']['dock'][0]['affinity'] for r in reference_results
]

compute_high_affinity(vina_ref, results, result_txt)

# Diversity
# div_list = []
# for result in tqdm(results):
#     if result == []:
#         continue
#     mol_list = [r['mol'] for r in result]
#     div_list.append(diversity(mol_list))

# with open(result_txt, "a") as f:
#     f.write('[Diversity] Avg %.4f | Med %.4f\n'
#             % (np.mean(div_list), np.median(div_list)))

# 新增：质心距离分析
dist, gen_aff = compute_centroid_affinity(
    results, reference_results, result_txt
)

a, b = count_affinity_better(results, reference_results)

print(f'[Affinity Compare] a (gen < ref): {a}')
print(f'[Affinity Compare] b (gen >= ref): {b}')
print(f'[Affinity Better Ratio] {a / (a + b):.4f}')
with open(result_txt, "a") as f:
    f.write(f'[Affinity Compare] a (gen < ref): {a}\n')
    f.write(f'[Affinity Compare] b (gen >= ref): {b}\n')
    f.write(f'[Affinity Better Ratio] {a / (a + b):.4f}\n')

A, B = count_better_affinity_with_small_shift(
    results,
    reference_results,
    dist_th=1.0
)

print(f'[Better Affinity] Total: {A}')
print(f'[Better + Centroid ≤ 1Å] Count: {B}')
print(f'[Ratio] {B / A:.4f}' if A > 0 else '[Ratio] N/A')
with open(result_txt, "a") as f:
    f.write(f'[Better Affinity] Total: {A}\n')
    f.write(f'[Better + Centroid ≤ 1Å] Count: {B}\n')
    if A > 0:
        f.write(f'[Ratio] {B / A:.4f}\n')
