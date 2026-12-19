import argparse
import os
import shutil
import time
import sys
import pickle

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.transforms import Compose
from torch_scatter import scatter_sum, scatter_mean
from tqdm.auto import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.misc as misc
import utils.transforms as trans
import utils.transforms_prop as utils_trans
from datasets import get_dataset
from sample_atom_num import predict_atom_num
from datasets.pl_data import FOLLOW_BATCH
from models.molopt_score_model_guide_bond import ScorePosNet3D_guided_flow, AtomCountPredictor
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


def unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms):
    all_step_v = [[] for _ in range(n_data)]
    for v in ligand_v_traj:  # step_i
        v_array = v.cpu().numpy()
        for k in range(n_data):
            all_step_v[k].append(v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
    all_step_v = [np.stack(step_v) for step_v in all_step_v]  # num_samples * [num_steps, num_atoms_i]
    return all_step_v


def sample_diffusion_ligand(model, data, num_samples, batch_size=16, device='cuda:0',
                            num_steps=None, pos_only=False, center_pos_mode='protein',
                            sample_num_atoms='prior', noise=False, pocket_info=None, 
                            atom_predictor_ckpt=None, atom_num_std = None,
                            pos_grad_w=1.0, v_grad_w=0):    
    all_pred_pos, all_pred_v, all_pred_exp = [], [], []
    all_pred_pos_traj, all_pred_v_traj, all_pred_exp_traj, all_pred_exp_atom_traj = [], [], [], []
    all_pred_v0_traj, all_pred_vt_traj = [], []
    all_pred_edge = []
    all_gen_mols = []
    time_list = []
    num_batch = int(np.ceil(num_samples / batch_size))
    current_i = 0
    for i in tqdm(range(num_batch)):
        n_data = batch_size if i < num_batch - 1 else num_samples - batch_size * (num_batch - 1)
        batch = Batch.from_data_list([data.clone() for _ in range(n_data)], follow_batch=FOLLOW_BATCH).to(device)
        add_batch_global_protein_residue_id(batch)
        # print(batch)
        # print(batch.protein_pos)
        print(batch.protein_filename)
        # print(torch.bincount(batch.ligand_bond_type))
        # print(batch.ligand_bond_index)
        # print(batch.f_edge_attr)
        # print(torch.bincount(batch.f_edge_attr))
        # print(batch.ligand_element)

        t1 = time.time()
        with torch.no_grad():
            batch_protein = batch.protein_element_batch
            if sample_num_atoms == 'prior':
                pocket_size = atom_num.get_space_size(data.protein_pos.detach().cpu().numpy())
                ligand_num_atoms = [atom_num.sample_atom_num(pocket_size).astype(int) for _ in range(n_data)]
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            elif sample_num_atoms == 'range':
                ligand_num_atoms = list(range(current_i + 1, current_i + n_data + 1))
                batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            elif sample_num_atoms == 'ref':
                batch_ligand = batch.ligand_element_batch
                ligand_num_atoms = scatter_sum(torch.ones_like(batch_ligand), batch_ligand, dim=0).tolist()
            elif sample_num_atoms == 'predict':
               ligand_num_atoms = predict_atom_num(pocket_info, device, atom_predictor_ckpt, n_data, atom_num_std)
               batch_ligand = torch.repeat_interleave(torch.arange(n_data), torch.tensor(ligand_num_atoms)).to(device)
            else:
                raise ValueError

            # # init ligand pos
            # center_pos = scatter_mean(batch.protein_pos, batch_protein, dim=0)
            # batch_center_pos = center_pos[batch_ligand]
            # init_ligand_pos = batch_center_pos + torch.randn_like(batch_center_pos)

            # # init ligand v
            # if pos_only:
            #     init_ligand_v = batch.ligand_atom_feature_full
            # else:
            #     init_ligand_v = torch.randint(0, model.num_classes, (len(batch_ligand),)).to(device)  
               
            #     # r = model.sample_guided_flow_VP(
            #     #     protein_pos=batch.protein_pos,
            #     #     protein_v=batch.protein_atom_feature.float(),
            #     #     batch_protein=batch_protein,

            #     #     init_ligand_pos=init_ligand_pos,
            #     #     init_ligand_v=init_ligand_v,
            #     #     batch_ligand=batch_ligand,
            #     #     num_steps=num_steps,
            #     #     pos_only=pos_only,
            #     #     center_pos_mode=center_pos_mode,
            #     #     noise = noise,
            #     #     pos_grad_w = pos_grad_w, 
            #     #     v_grad_w = v_grad_w,
            #     # )
            #     r = model.sample_flow_VP(
            #         protein_pos=batch.protein_pos,
            #         protein_v=batch.protein_atom_feature.float(),
            #         batch_protein=batch_protein,

            #         init_ligand_pos=init_ligand_pos,
            #         init_ligand_v=init_ligand_v,
            #         batch_ligand=batch_ligand,

            #         num_steps=num_steps,
            #         pos_only=pos_only,
            #         center_pos_mode=center_pos_mode,
            #         noise = noise
            #     )
            r = model.sample_guided_flow_VP(
                protein_pos=batch.protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch_protein,

                batch_ligand=batch_ligand,
                ligand_num_atoms=ligand_num_atoms,

                num_steps=num_steps,
                pos_only=pos_only,
                center_pos_mode=center_pos_mode,
                noise = noise,
                pos_grad_w = pos_grad_w, 
                v_grad_w = v_grad_w,
            )

            # ligand_pos, ligand_v, ligand_pos_traj, ligand_v_traj = r['pos'], r['v'], r['pos_traj'], r['v_traj']
            # # ligand_v0_traj, ligand_vt_traj = r['v1_traj'], r['vt_traj']
            # # unbatch pos
            # ligand_cum_atoms = np.cumsum([0] + ligand_num_atoms)
            # ligand_pos_array = ligand_pos.cpu().numpy().astype(np.float64)
            # all_pred_pos += [ligand_pos_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in
            #                  range(n_data)]  # num_samples * [num_atoms_i, 3]

            # all_step_pos = [[] for _ in range(n_data)]
            # for p in ligand_pos_traj:  # step_i
            #     p_array = p.cpu().numpy().astype(np.float64)
            #     for k in range(n_data):
            #         all_step_pos[k].append(p_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
            # all_step_pos = [np.stack(step_pos) for step_pos in
            #                 all_step_pos]  # num_samples * [num_steps, num_atoms_i, 3]
            # all_pred_pos_traj += [p for p in all_step_pos]

            # # unbatch v
            # ligand_v_array = ligand_v.cpu().numpy()
            # all_pred_v += [ligand_v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in range(n_data)]

            # all_step_v = unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms)
            # all_pred_v_traj += [v for v in all_step_v]
            results = {key: [v.cpu() for v in value if v is not None] for key, value in r.items()}
            # for key, value in results.items():
            #     print(key)
            outputs_list = unbatch_data(results, n_data, include_bond=True)
            # print(outputs_list)

            ligand_pos, ligand_v, ligand_pos_traj, ligand_v_traj = r['pos'], r['v'], r['pos_traj'], r['v_traj']
            # print(ligand_pos)
            ligand_v0_traj, ligand_vt_traj = r['v0_traj'], r['vt_traj']
            exp_traj = r['exp_traj']
            exp_atom_traj = r['exp_atom_traj']
            ligand_edge, ligand_edge_traj = r['edge'], r['edge_traj']
            # print(torch.bincount(ligand_edge))
            ligand_num_atoms = r['ligand_num_atoms'].tolist()
            ligand_cum_atoms = np.cumsum([0] + ligand_num_atoms)

            exp_last = exp_traj[-1].cpu().numpy()
            for k in range(n_data):
                sl = slice(ligand_cum_atoms[k], ligand_cum_atoms[k + 1])
                all_pred_exp.append(exp_last[sl] if exp_last.shape[0] == ligand_cum_atoms[-1] else exp_last)
            all_pred_exp_traj += exp_traj

            ligand_pos_array = ligand_pos.cpu().numpy().astype(np.float64)
            all_pred_pos += [
                ligand_pos_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in range(n_data)
            ]

            all_step_pos = [[] for _ in range(n_data)]
            for p in ligand_pos_traj:
                p_array = p.cpu().numpy().astype(np.float64)
                for k in range(n_data):
                    all_step_pos[k].append(p_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]])
            all_step_pos = [np.stack(step_pos) for step_pos in all_step_pos]
            all_pred_pos_traj += [p for p in all_step_pos]

            ligand_v_array = ligand_v.cpu().numpy()
            all_pred_v += [ligand_v_array[ligand_cum_atoms[k]:ligand_cum_atoms[k + 1]] for k in range(n_data)]
            all_step_v = unbatch_v_traj(ligand_v_traj, n_data, ligand_cum_atoms)
            all_pred_v_traj += [v for v in all_step_v]

            all_step_v0 = unbatch_v_traj(ligand_v0_traj, n_data, ligand_cum_atoms)
            all_pred_v0_traj += [v for v in all_step_v0]
            all_step_vt = unbatch_v_traj(ligand_vt_traj, n_data, ligand_cum_atoms)
            all_pred_vt_traj += [v for v in all_step_vt]
            if len(exp_atom_traj) > 0:
                all_step_exp_atom = unbatch_v_traj(exp_atom_traj, n_data, ligand_cum_atoms)
                all_pred_exp_atom_traj += [v for v in all_step_exp_atom]
            

            for output_mol in outputs_list:
                mol_info = decode_data_discrete_ligand(
                    pred_info=output_mol['pred'],
                    edge_index=output_mol['edge_index'],
                    include_bond=True,
                    ligand_atom_mode='add_aromatic',
                    num_bond_classes=len(utils_data.BOND_TYPES),
                )
                mol = None
                try:
                    mol = reconstruct_from_generated_with_edges(mol_info, add_edge='predicted')
                    smiles = Chem.MolToSmiles(mol)
                    print(smiles)
                except MolReconsError:
                    # pred_atom_type = trans.get_atomic_number_from_index(output_mol['pred'][0], mode='add_aromatic')
                    # pred_aromatic = trans.is_aromatic_from_index(output_mol['pred'][0], mode='add_aromatic')
                    # mol = reconstruct.reconstruct_from_generated(output_mol['pred'][1], pred_atom_type, pred_aromatic)
                    # smiles = Chem.MolToSmiles(mol)
                    # print(smiles)
                    pass
                all_gen_mols.append(mol)

        t2 = time.time()
        time_list.append(t2 - t1)
        current_i += n_data
    if len(all_pred_exp) > 0:
        all_pred_exp = np.array(all_pred_exp, dtype=object)
    else:
        all_pred_exp = np.array([], dtype=object)
    if len(all_pred_exp_traj) > 0:
        all_pred_exp_traj = torch.stack(all_pred_exp_traj, dim=0).numpy()
    else:
        all_pred_exp_traj = np.array([], dtype=object)

    return (
        all_pred_pos, all_pred_v, all_pred_exp, all_pred_pos_traj, all_pred_v_traj,
        all_pred_exp_traj, all_pred_v0_traj, all_pred_vt_traj, all_pred_exp_atom_traj,
        time_list, all_gen_mols,
    )
    # return all_pred_pos, all_pred_v, all_pred_pos_traj, all_pred_v_traj, all_pred_v0_traj, all_pred_vt_traj, time_list



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/sampling_guide.yml')
    parser.add_argument('-i', '--data_id', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--batch_size', type=int, default=5)
    parser.add_argument('--noise', action='store_true')
    parser.add_argument('--v_grad_w', type=float, default=0.0)
    parser.add_argument('--pos_grad_w', type=float, default=350.0)
    parser.add_argument('--result_path', type=str, default='./results/bond')
    parser.add_argument('--start', type=int, default=0, help='start pdb index')
    parser.add_argument('--end', type=int, default=99, help='end pdb index')
    parser.add_argument('--no_save_sdf', action='store_true', default=False, help='不写出 SDF 文件')
    parser.add_argument(
        '--save_complete_only',
        action='store_true',
        help='仅保存连通分子 (SMILES 不含 .)；默认保存所有重建成功的分子',
    )
    args = parser.parse_args()

    # Load config
    config = misc.load_config(args.config)
    misc.seed_all(config.sample.seed)

    result_path = args.result_path or (config.model.joint_ckpt[:-3] + '_' + str(config.sample.num_samples))
    os.makedirs(result_path, exist_ok=True)
    shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
    shutil.copytree('./models', os.path.join(result_path, 'models'), dirs_exist_ok=True)
    shutil.copytree('./scripts', os.path.join(result_path, 'scripts'), dirs_exist_ok=True)
    shutil.copytree('./utils', os.path.join(result_path, 'utils'), dirs_exist_ok=True)
    logger = misc.get_logger('sampling', log_dir=result_path)
    logger.info(config)

    # Load checkpoint
    ckpt = torch.load(config.model.checkpoint, map_location=args.device)
    # ckpt['config']['data']['path'] = '/home/gouyuxin/PAFlow2/data/crossdocked_v1.1_rmsd1.0_pocket10'
    # ckpt['config']['data']['split'] = './data/crossdocked_pocket10_pose_split.pt'
    logger.info(f"Training Config: {ckpt['config']}")
    logger.info(f"args: {args}")

    # Transforms
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = ckpt['config'].data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform = Compose([
        protein_featurizer,
        ligand_featurizer,
        bond_featurizer,
    ])

    # Load dataset
    dataset, subsets = get_dataset(
        config=ckpt['config'].data,
        # config=config.data,
        transform=transform
    )
    train_set, test_set = subsets['train'], subsets['test']
    logger.info(f'Successfully load the dataset (size: {len(test_set)})!')

    new_state_dict = {k.replace('module.', ''): v for k, v in ckpt['model'].items()}

    # Load model
    model = ScorePosNet3D_guided_flow(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ligand_edge_feature_dim=bond_featurizer.feature_dim
    ).to(args.device)
    # expert_ckpt_path = config.model.checkpoint
    # expert_ckpt = torch.load(expert_ckpt_path, map_location=args.device)

    # for key, value in expert_ckpt['model'].items():
    #     if key.startswith('expert_pred'):
    #         ckpt['model'][key] = value
    # model.load_state_dict(ckpt['model'])
    model.load_state_dict(new_state_dict)
    logger.info(f'Successfully load the model! {config.model.checkpoint}')

    for i in range(args.start, args.end+1):
        data = test_set[i]

        if config.sample.sample_num_atoms == 'predict':
            dataset_path = './data/atom_num_dataset.pkl'
            with open(dataset_path, 'rb') as f:
                dataset = pickle.load(f)
            test_set_info = dataset['test']
            key = data['ligand_filename'][0:-4]
            if key not in test_set_info:
                print(f"Key '{key}' not found in test_set_info.")
                exit()
            item = test_set_info[key]
            pocket_info = torch.tensor([item['pocket_atom_num'], item['volume'], item['area'], item['pocket_size']]).float()
            pocket_info = pocket_info.to(args.device).unsqueeze(0)

        # pred_pos, pred_v, pred_pos_traj, pred_v_traj, pred_v0_traj, pred_vt_traj, time_list = sample_diffusion_ligand(
        #     model, data, config.sample.num_samples,
        #     batch_size=args.batch_size, device=args.device,
        #     num_steps=config.sample.num_steps,
        #     pos_only=config.sample.pos_only,
        #     center_pos_mode=config.sample.center_pos_mode,
        #     sample_num_atoms=config.sample.sample_num_atoms,
        #     noise = args.noise,
        #     pocket_info = pocket_info if config.sample.sample_num_atoms == 'predict' else None, 
        #     atom_predictor_ckpt = config.model.atom_predictor_ckpt if config.sample.sample_num_atoms == 'predict' else None,
        #     atom_num_std = config.sample.num_atoms_std if config.sample.sample_num_atoms == 'predict' else None, 
        #     pos_grad_w = args.pos_grad_w,
        #     v_grad_w = args.v_grad_w
        # )
        # result = {
        #     'data': data,
        #     'pred_ligand_pos': pred_pos,
        #     'pred_ligand_v': pred_v,
        #     'pred_ligand_pos_traj': pred_pos_traj,
        #     'pred_ligand_v_traj': pred_v_traj,
        #     'time': time_list
        # }
        # logger.info('Sample done!')

        # result_path = args.result_path
        # os.makedirs(result_path, exist_ok=True)
        # shutil.copyfile(args.config, os.path.join(result_path, 'sample.yml'))
        # torch.save(result, os.path.join(result_path, f'result_{args.data_id}.pt'))
        (
            pred_pos, pred_v, pred_exp, pred_pos_traj, pred_v_traj, pred_exp_traj,
            pred_v0_traj, pred_vt_traj, pred_exp_atom_traj, time_list, edge_gen_mols,
        ) = sample_diffusion_ligand(
            model, data, config.sample.num_samples,
            batch_size=args.batch_size, device=args.device,
            num_steps=config.sample.num_steps,
            pos_only=config.sample.pos_only,
            center_pos_mode=config.sample.center_pos_mode,
            sample_num_atoms=config.sample.sample_num_atoms,
            noise = args.noise,
            pocket_info = pocket_info if config.sample.sample_num_atoms == 'predict' else None, 
            atom_predictor_ckpt = config.model.atom_predictor_ckpt if config.sample.sample_num_atoms == 'predict' else None,
            atom_num_std = config.sample.num_atoms_std if config.sample.sample_num_atoms == 'predict' else None, 
            pos_grad_w = args.pos_grad_w,
            v_grad_w = args.v_grad_w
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
            'gen_mols': edge_gen_mols
        }
        logger.info('Sample done!')
        # print(pred_pos)
        # print(pred_v)
        # print(data.ligand_pos)
        # print(data.ligand_atom_feature_full)
        # print(data.ligand_pos-pred_pos[0])
        # print(result)
        # print(pred_v_traj[0].shape)
        torch.save(result, os.path.join(result_path, f'result_{i}.pt'))

        # reconstruction
        gen_mols = []
        n_recon_success, n_complete = 0, 0
        use_edge_mols = len(edge_gen_mols) > 0
        if use_edge_mols:
            gen_mols = edge_gen_mols
            for mol in gen_mols:
                if mol is None:
                    continue
                n_recon_success += 1
                if '.' not in Chem.MolToSmiles(mol):
                    n_complete += 1
        else:
            for sample_idx, (p_pos, p_v) in enumerate(zip(pred_pos, pred_v)):
                pred_atom_type = trans.get_atomic_number_from_index(p_v, mode='add_aromatic')
                try:
                    pred_aromatic = trans.is_aromatic_from_index(p_v, mode='add_aromatic')
                    mol = reconstruct.reconstruct_from_generated(p_pos, pred_atom_type, pred_aromatic)
                    smiles = Chem.MolToSmiles(mol)
                except reconstruct.MolReconsError:
                    gen_mols.append(None)
                    continue
                n_recon_success += 1
                if '.' not in smiles:
                    n_complete += 1
                gen_mols.append(mol)
        result['mols'] = gen_mols
        logger.info(f'PDB index {i}: n recon: {n_recon_success} n complete: {n_complete}')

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
                if args.save_complete_only and '.' in smiles:
                    continue
                mol.SetProp('_Name', f'sample_{idx:03d}')
                mol.SetProp('SMILES', smiles)
                mol.SetProp('sample_idx', str(idx))
                w = Chem.SDWriter(os.path.join(sdf_dir, f'{idx:03d}.sdf'))
                w.write(mol)
                w.close()
                n_sdf_saved += 1
            logger.info(f'PDB index {i}: SDF saved {n_sdf_saved}/{len(gen_mols)} under {sdf_dir}')

    logger.info(f'All results (.pt) are under {result_path}')

