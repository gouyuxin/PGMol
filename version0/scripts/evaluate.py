import torch
import os
from glob import glob
import numpy as np
from rdkit import Chem, DataStructs
from tqdm import tqdm

def compute_high_affinity(vina_ref, results):
    percentage_good = []
    num_docked = []
    qed_good, sa_good = [], []
    for i in range(100):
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
    num_docked = np.array(num_docked)

    print('[HF%%]  Avg: %.2f%% | Med: %.2f%% ' % (np.mean(percentage_good)*100, np.median(percentage_good)*100))
    print('[HF-QED]  Avg: %.4f | Med: %.4f ' % (np.mean(qed_good)*100, np.median(qed_good)*100))
    print('[HF-SA]   Avg: %.4f | Med: %.4f ' % (np.mean(sa_good)*100, np.median(sa_good)*100))
    print('[Success%%] %.2f%% ' % (np.mean(percentage_good > 0)*100, ))
    with open(result_txt, "a") as f:
        f.write('[HF%%]  Avg: %.2f%% | Med: %.2f%% \n' % (np.mean(percentage_good)*100, np.median(percentage_good)*100))
        f.write('[HF-QED]  Avg: %.4f | Med: %.4f \n' % (np.mean(qed_good)*100, np.median(qed_good)*100))
        f.write('[HF-SA]   Avg: %.4f | Med: %.4f \n' % (np.mean(sa_good)*100, np.median(sa_good)*100))
        f.write('[Success%%] %.2f%% \n' % (np.mean(percentage_good > 0)*100, ))

def tanimoto_sim(mol, ref):
    fp1 = Chem.RDKFingerprint(ref)
    fp2 = Chem.RDKFingerprint(mol)
    return DataStructs.TanimotoSimilarity(fp1,fp2)

def diversity(mol_list):

    sum_sim = 0
    for i in range(len(mol_list)):
        for j in range(i + 1, len(mol_list)):
            sim = tanimoto_sim(mol_list[i], mol_list[j])
            sum_sim += sim*2

    return 1 - sum_sim / (len(mol_list)*(len(mol_list)-1))

def print_diversity(results):
    div_list = []
    for result in tqdm(results):
        if result==[]:
            continue
        # smiles_list = [r['smiles'] for r in result]
        mol_list = [r['mol'] for r in result]
        div_list.append(diversity(mol_list))
        
    print('[Diversity] Avg: %.4f | Med: %.4f' % (np.mean(div_list), np.median(div_list)))
    with open(result_txt, "a") as f:
        f.write('[Diversity] Avg: %.4f | Med: %.4f\n' % (np.mean(div_list), np.median(div_list)))


results = torch.load('/home/gouyuxin/DMDiff/logs/training_2026_03_13__16_20_30/checkpoints/250700_100/eval_results/processed_results.pt')
result_txt = "/home/gouyuxin/DMDiff/logs/training_2026_03_13__16_20_30/checkpoints/250700_100/eval_results/results.txt"

vina_scores_list, vina_dock_list, vina_min_list = [], [], []
qed_list, sa_list, logp_list, lipinski_list = [], [], [], []
# for result in results:
#     for r in result:
for r in results:
        vina_scores_list.append(r['vina']['score_only'][0]['affinity'])
        vina_dock_list.append(r['vina']['dock'][0]['affinity'])
        vina_min_list.append(r['vina']['minimize'][0]['affinity'])
        qed_list.append(r['chem_results']['qed'])
        sa_list.append(r['chem_results']['sa'])
        logp_list.append(r['chem_results']['logp'])
        lipinski_list.append(r['chem_results']['lipinski'])

print('vina_scores: mean: ', np.mean(vina_scores_list), "median: ", np.median(vina_scores_list))
print('vina_dock: mean: ', np.mean(vina_dock_list), "median: ", np.median(vina_dock_list))
print('vina_min: mean: ', np.mean(vina_min_list), "median: ", np.median(vina_min_list))
print('qed: ', np.mean(qed_list), "median: ", np.median(qed_list))
print('sa: ', np.mean(sa_list), "median: ", np.median(sa_list))
print('logp: ', np.mean(logp_list), "median: ", np.median(logp_list))
print('lipinski: ', np.mean(lipinski_list), "median: ", np.median(lipinski_list))
print('LogP  Ratio: %.3f ' % ((sum(1 for num in logp_list if -0.4 <= num <= 5.6))/len(logp_list)))

with open(result_txt, "w") as f:
    f.write('vina_scores: mean: %.4f median: %.4f\n' % (np.mean(vina_scores_list), np.median(vina_scores_list)))
    f.write('vina_dock: mean: %.4f median: %.4f\n' % (np.mean(vina_dock_list), np.median(vina_dock_list)))
    f.write('vina_min: mean: %.4f median: %.4f\n' % (np.mean(vina_min_list), np.median(vina_min_list)))
    f.write('qed: mean: %.4f median: %.4f\n' % (np.mean(qed_list), np.median(qed_list)))
    f.write('sa: mean: %.4f median: %.4f\n' % (np.mean(sa_list), np.median(sa_list)))
    f.write('logp: mean: %.4f median: %.4f\n' % (np.mean(logp_list), np.median(logp_list)))
    f.write('lipinski: mean: %.4f median: %.4f\n' % (np.mean(lipinski_list), np.median(lipinski_list)))
    f.write('LogP Ratio: %.3f\n' % ((sum(1 for num in logp_list if -0.4 <= num <= 5.6) / len(logp_list))))


reference_path = '/home/gouyuxin/PAFlow/scripts/crossdocked_test_vina_docked.pt'
reference_results = torch.load(reference_path)
reference_results = [[v] for v in reference_results]
flat_ref_docked = [r for pr in reference_results for r in pr]
vina_ref = [r['vina']['dock'][0]['affinity'] for r in flat_ref_docked]
compute_high_affinity(vina_ref, results)
print_diversity(results)