"""
bond_lj 训练脚本（不覆盖原 train_vpflow_guide_ba_ddp.py）
- 使用 molopt_score_model_guide_bond_lj
- 支持命令行覆盖 config 中的实验开关

export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_P2P_DISABLE=1

示例:
  python scripts/train_vpflow_guide_ba_ddp_lj.py --config configs/training_guide.yml \
    --use_binding_site_pred true --use_lj_force_attn true --use_protein_encoder true \
    --use_dual_vp_flow true --tag lj_dual

# 对齐原版
python scripts/train_vpflow_guide_ba_ddp_lj.py \
  --config configs/training_guide.yml \
  --use_binding_site_pred false \
  --use_lj_force_attn false \
  --use_protein_encoder false \
  --use_dual_vp_flow false \
  --tag baseline

# 开结合位点 + LJ + 双流
python scripts/train_vpflow_guide_ba_ddp_lj.py \
  --config configs/training_guide.yml \
  --use_binding_site_pred true \
  --use_lj_force_attn true \
  --use_protein_encoder true \
  --use_dual_vp_flow true \
  --tag lj_dual
"""

import argparse
import os
import shutil
import sys
import matplotlib.pyplot as plt
import socket

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.utils.tensorboard
import torch.distributed as distrib
from sklearn.metrics import roc_auc_score
from torch.nn.utils import clip_grad_norm_
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose
from tqdm.auto import tqdm
from scipy import stats
import seaborn as sns
import pandas as pd

import utils.misc as misc
import utils.train as utils_train
import utils.transforms as trans
from datasets import get_dataset
from datasets.pl_data import FOLLOW_BATCH
# from models.molopt_score_model import ScorePosNet3D
from models.molopt_score_model_guide_bond_lj import ScorePosNet3D_guided_flow
from models.common import add_batch_global_protein_residue_id
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


def get_auroc(y_true, y_pred, feat_mode):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    avg_auroc = 0.
    possible_classes = set(y_true)
    for c in possible_classes:
        auroc = roc_auc_score(y_true == c, y_pred[:, c])
        avg_auroc += auroc * np.sum(y_true == c)
        mapping = {
            'basic': trans.MAP_INDEX_TO_ATOM_TYPE_ONLY,
            'add_aromatic': trans.MAP_INDEX_TO_ATOM_TYPE_AROMATIC,
            'full': trans.MAP_INDEX_TO_ATOM_TYPE_FULL
        }
        print(f'atom: {mapping[feat_mode][c]} \t auc roc: {auroc:.4f}')
    return avg_auroc / len(y_true)

def is_port_available(port, host="localhost"):
    """
    Check if a given port is available.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        s.close()
        return True
    except OSError:
        s.close()
        return False

def get_pearsonr(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return stats.pearsonr(y_true, y_pred)


def str2bool(v):
    """argparse bool: --flag true/false；未传则返回 None（保留 yaml）。"""
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    v = str(v).strip().lower()
    if v in ('yes', 'true', 't', 'y', '1'):
        return True
    if v in ('no', 'false', 'f', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f'Boolean value expected, got: {v}')


def apply_cli_overrides(config, args, logger=None):
    """用命令行覆盖 config.model 实验开关；未传的参数保持 yaml。"""
    override_keys = [
        'use_protein_encoder',
        'num_protein_encoder_layers',
        'use_binding_site_pred',
        'binding_site_cutoff',
        'binding_site_threshold',
        'loss_binding_site_weight',
        'use_lj_force_attn',
        'lj_num_near_edges',
        'use_dual_vp_flow',
        'loss_h_weight',
        'use_classifier_guide',
        'loss_exp_weight',
        'ligand_atom_mode',
        'use_interaction_graph',
        'use_residue_sag_pool',
        'residue_sag_ratio',
        'residue_knn_k',
    ]
    applied = {}
    for k in override_keys:
        val = getattr(args, k, None)
        if val is not None:
            setattr(config.model, k, val)
            applied[k] = val
    if logger is not None and applied:
        logger.info(f'CLI overrides on config.model: {applied}')
    return config


def main(rank, num_gpus):
    parser = argparse.ArgumentParser(
        description='Train PAFlow bond_lj with optional CLI experiment overrides')
    parser.add_argument('--config', type=str, default='./configs/training_guide.yml')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--logdir', type=str, default='./logs_paflow')
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--loss', type=float, help='count=0.4, nocount=0.2', default=0.2)
    parser.add_argument('--train_report_iter', type=int, default=200)

    # ---- 实验开关（可选；不传则用 yaml）----
    parser.add_argument('--use_protein_encoder', type=str2bool, default=None)
    parser.add_argument('--num_protein_encoder_layers', type=int, default=None)
    parser.add_argument('--use_binding_site_pred', type=str2bool, default=None)
    parser.add_argument('--binding_site_cutoff', type=float, default=None)
    parser.add_argument('--binding_site_threshold', type=float, default=None)
    parser.add_argument('--loss_binding_site_weight', type=float, default=None)
    parser.add_argument('--use_lj_force_attn', type=str2bool, default=None)
    parser.add_argument('--lj_num_near_edges', type=int, default=None)
    parser.add_argument('--use_dual_vp_flow', type=str2bool, default=None,
                        help='true: get_VP_ba_loss(双流); false: get_VP_ba_loss_original')
    parser.add_argument('--loss_h_weight', type=float, default=None)
    parser.add_argument('--use_classifier_guide', type=str2bool, default=None)
    parser.add_argument('--loss_exp_weight', type=float, default=None)
    parser.add_argument('--ligand_atom_mode', type=str, default=None,
                        choices=['basic', 'add_aromatic', 'full'])
    parser.add_argument('--use_interaction_graph', type=str2bool, default=None)
    parser.add_argument('--use_residue_sag_pool', type=str2bool, default=None,
                        help='true: Apo2Mol SAGPooling; false: scatter_sum')
    parser.add_argument('--residue_sag_ratio', type=float, default=None)
    parser.add_argument('--residue_knn_k', type=int, default=None,
                        help='intra-residue knn; <=0 means fully connect within residue')
    args = parser.parse_args()

    # Load configs
    config = misc.load_config(args.config)
    # CLI 覆盖在建 logger 前先应用；rank0 会再 log 一次
    apply_cli_overrides(config, args, logger=None)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    misc.seed_all(config.train.seed)

    # Logging
    if rank == 0:
        log_dir = misc.get_new_log_dir(args.logdir, prefix=config_name, tag=args.tag)
        ckpt_dir = os.path.join(log_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        vis_dir = os.path.join(log_dir, 'vis')
        os.makedirs(vis_dir, exist_ok=True)
        logger = misc.get_logger('train', log_dir)
        writer = torch.utils.tensorboard.SummaryWriter(log_dir)
        logger.info(args)
        apply_cli_overrides(config, args, logger=logger)  # 再记一次到 log
        logger.info(config)
        shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
        shutil.copytree('./models', os.path.join(log_dir, 'models'))
        shutil.copytree('./scripts', os.path.join(log_dir, 'scripts'))
        shutil.copytree('./utils', os.path.join(log_dir, 'utils'))

    torch.cuda.set_device(rank)
    distrib.init_process_group(
        backend="nccl", rank=rank, world_size=num_gpus, init_method="env://"
    )

    # Transforms
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(config.data.transform.ligand_atom_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform_list = [
        protein_featurizer,
        ligand_featurizer,
        bond_featurizer,
        trans.NormalizeVina(config.data.name)
    ]
    if config.data.transform.random_rot:
        transform_list.append(trans.RandomRotation())
    transform = Compose(transform_list)

    # Datasets and loaders
    logger.info('Loading dataset...') if rank == 0 else None
    dataset, subsets = get_dataset(
        config=config.data,
        transform=transform
    )
    train_set, val_set = subsets['train'], subsets['test']
    logger.info(f'Training: {len(train_set)} Validation: {len(val_set)}') if rank == 0 else None

    # if rank == 0 and len(train_set) > 0:
    #     num_nodes_list = [
    #         int(train_set[i].num_nodes) for i in tqdm(range(len(train_set)), desc='num_nodes (train)')
    #     ]
    #     logger.info(
    #         'Train set num_nodes (after transform): min=%d, max=%d'
    #         % (min(num_nodes_list), max(num_nodes_list))
    #     )
    # distrib.barrier()

    # follow_batch = ['protein_element', 'ligand_element']
    collate_exclude_keys = ['ligand_nbh_list', 'volume', 'area']
    train_sampler = DistributedSampler(
            train_set, num_replicas=num_gpus, rank=rank, shuffle=False, drop_last=False
        )

    # train_iterator = utils_train.inf_iterator(DataLoader(
    #     train_set,
    #     batch_size=config.train.batch_size,
    #     shuffle=True,
    #     num_workers=config.train.num_workers,
    #     follow_batch=FOLLOW_BATCH,
    #     exclude_keys=collate_exclude_keys
    # ))
    train_iterator = utils_train.inf_iterator(
        DataLoader(
            train_set,
            batch_size=config.train.batch_size,
            sampler=train_sampler,
            num_workers=config.train.num_workers,
            follow_batch=FOLLOW_BATCH,
            exclude_keys=collate_exclude_keys,
        )
    )

    if rank==0:
        val_loader = DataLoader(val_set, config.train.batch_size, shuffle=False,
                            follow_batch=FOLLOW_BATCH, exclude_keys=collate_exclude_keys)

    # Model
    logger.info('Building model...') if rank == 0 else None
    # print(protein_featurizer.feature_dim)
    # print(ligand_featurizer.feature_dim)
    # print(bond_featurizer.feature_dim)
    model = ScorePosNet3D_guided_flow(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ligand_edge_feature_dim=bond_featurizer.feature_dim
    ).cuda(rank)
    model = DDP(model, device_ids=[rank], output_device=rank)
   
    print(f'protein feature dim: {protein_featurizer.feature_dim} ligand feature dim: {ligand_featurizer.feature_dim}')
    logger.info(f'# trainable parameters: {misc.count_parameters(model) / 1e6:.4f} M') if rank == 0 else None

    # Optimizer and scheduler
    optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    def train(it):
        model.train()
        optimizer.zero_grad()
        for _ in range(config.train.n_acc_batch):
            batch = next(train_iterator).cuda(rank)
            add_batch_global_protein_residue_id(batch)
            print(batch.protein_residue_id_global)
            """
            ProteinLigandDataBatch(
                protein_element=[823], protein_element_batch=[823], protein_molecule_name=[2], 
                protein_pos=[823, 3], protein_is_backbone=[823], protein_atom_name=[2], protein_atom_to_aa_type=[823], 
                protein_atom_to_residue=[823], protein_atom_res_id=[823], protein_atom_res_insert_id=[2], 
                protein_atom_chain_id=[2], protein_atom_segment_id=[2], 
                ligand_smiles=[2], ligand_element=[45], ligand_element_batch=[45], ligand_pos=[45, 3], 
                ligand_bond_index=[2, 96], ligand_bond_type=[96], ligand_bond_type_batch=[96], ligand_num_atoms=[2], 
                ligand_num_bonds=[2], ligand_center_of_mass=[6], ligand_atom_feature=[45, 8], ligand_hybridization=[2], 
                protein_filename=[2], ligand_filename=[2], affinity=[2], rmsd=[2], pk=[2], rmsd<2=[2], id=[2], 
                protein_atom_feature=[823, 27], ligand_atom_feature_full=[45], 
                f_edge_index=[2, 992], f_edge_attr=[992], f_edge_attr_batch=[992], 
                num_nodes=45, batch=[45], ptr=[3], protein_residue_id_global=[823]
            )
            """
            # print(batch.ligand_filename)
            # print(f"Batch size: {batch.num_graphs}, Batch data shape: {batch.protein_pos.shape}")

            protein_noise = torch.randn_like(batch.protein_pos) * config.train.pos_noise_std
            gt_protein_pos = batch.protein_pos + protein_noise
            loss_fn = (model.module.get_VP_ba_loss
                       if getattr(config.model, 'use_dual_vp_flow', True)
                       else model.module.get_VP_ba_loss_original)
            results = loss_fn(
                protein_pos=gt_protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch.protein_element_batch,
                ligand_pos=batch.ligand_pos,
                ligand_v=batch.ligand_atom_feature_full,
                affinity=batch.affinity.float(),
                batch_ligand=batch.ligand_element_batch,
                ligand_bond_index=batch.ligand_bond_index,
                f_edge_index=batch.f_edge_index,
                f_edge_attr=batch.f_edge_attr,
                f_edge_attr_batch=batch.f_edge_attr_batch,
                protein_element=getattr(batch, 'protein_element', None),
            )
            loss, loss_pos, loss_v, loss_exp = results['loss'], results['loss_pos'], results['loss_v'], results['loss_ba']
            loss = loss / config.train.n_acc_batch
            loss.backward()
        orig_grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        optimizer.step()

        if rank==0 and it % args.train_report_iter == 0:
            extra = ''
            if 'loss_binding_site' in results:
                extra += ' | bs %.6f' % float(results['loss_binding_site'])
            if 'loss_h' in results:
                extra += ' | h %.6f' % float(results['loss_h'])
            logger.info(
                '[Train] Iter %d | Loss %.6f (pos %.6f | v %.6f | ba %.6f%s) | Lr: %.6f | Grad Norm: %.6f' % (
                    it, loss, loss_pos, loss_v, loss_exp, extra,
                    optimizer.param_groups[0]['lr'], orig_grad_norm
                )
            )
            for k, v in results.items():
                if torch.is_tensor(v) and v.squeeze().ndim == 0:
                    writer.add_scalar(f'train/{k}', v, it)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
            writer.add_scalar('train/grad', orig_grad_norm, it)
            writer.flush()
        # torch.cuda.empty_cache()
        # return results['t'], results['loss_pos_all']


    def validate(it):
        # fix time steps
        sum_loss, sum_loss_pos, sum_loss_v, sum_loss_exp, sum_n = 0, 0, 0, 0, 0
        sum_loss_edge, sum_loss_len, sum_loss_box, sum_loss_count = 0, 0, 0, 0
        all_pred_v, all_true_v , all_pred_exp, all_true_exp= [], [], [], []
        with torch.no_grad():
            model.eval()
            for batch in tqdm(val_loader, desc='Validate'):
                # print(f"Batch size: {batch.num_graphs}, Batch data shape: {batch.protein_pos.shape}")
                batch = batch.cuda(rank)
                # print(batch.protein_filename)
                add_batch_global_protein_residue_id(batch)
                batch_size = batch.num_graphs
                t_loss, t_loss_pos, t_loss_v = [], [], []
                # for t in np.linspace(0, model.num_timesteps - 1, 10).astype(int):
                #     time_step = torch.tensor([t] * batch_size).to(args.device)
                #     results = model.get_VP_ba_loss(
                #         protein_pos=batch.protein_pos,
                #         protein_v=batch.protein_atom_feature.float(),
                #         batch_protein=batch.protein_element_batch,

                #         ligand_pos=batch.ligand_pos,
                #         ligand_v=batch.ligand_atom_feature_full,
                #         affinity = batch.affinity.float(),
                #         batch_ligand=batch.ligand_element_batch,
                #         time_step=time_step
                #     )
                #     loss, loss_pos, loss_v, chamfer_loss, pred_ba = results['loss'], results['loss_pos'], results['loss_v'], results['chamfer_loss'], results['pred_ba']

                #     sum_loss += float(loss) * batch_size
                #     sum_loss_pos += float(loss_pos) * batch_size
                #     sum_loss_v += float(loss_v) * batch_size
                #     sum_chamfer_loss += float(chamfer_loss) * batch_size
                #     sum_n += batch_size
                #     all_pred_v.append(results['ligand_v_recon'].detach().cpu().numpy())
                #     all_true_v.append(batch.ligand_atom_feature_full.detach().cpu().numpy())
                #     all_pred_ba.append(pred_ba.detach().cpu().numpy())
                #     all_true_ba.append(batch.affinity.float().detach().cpu().numpy())
                loss_fn = (model.module.get_VP_ba_loss
                           if getattr(config.model, 'use_dual_vp_flow', True)
                           else model.module.get_VP_ba_loss_original)
                results = loss_fn(
                    protein_pos=batch.protein_pos,
                    protein_v=batch.protein_atom_feature.float(),
                    batch_protein=batch.protein_element_batch,
                    ligand_pos=batch.ligand_pos,
                    ligand_v=batch.ligand_atom_feature_full,
                    batch_ligand=batch.ligand_element_batch,
                    affinity=batch.affinity.float(),
                    ligand_bond_index=batch.ligand_bond_index,
                    f_edge_index=batch.f_edge_index,
                    f_edge_attr=batch.f_edge_attr,
                    f_edge_attr_batch=batch.f_edge_attr_batch,
                    protein_element=getattr(batch, 'protein_element', None),
                )
                loss, loss_pos, loss_v, loss_exp, pred_exp = results['loss'], results['loss_pos'], results['loss_v'], results['loss_ba'], results['pred_ba']
                loss_edge, loss_len, loss_box = results['loss_edge'], results['loss_len'], results['loss_box']

                sum_loss += float(loss) * batch_size
                sum_loss_pos += float(loss_pos) * batch_size
                sum_loss_v += float(loss_v) * batch_size
                sum_loss_exp += float(loss_exp) * batch_size
                sum_loss_edge += float(loss_edge) * batch_size
                sum_loss_len += float(loss_len) * batch_size
                sum_loss_box += float(loss_box) * batch_size
                # sum_loss_count += float(loss_count) * batch_size

                sum_n += batch_size
                all_pred_v.append(results['ligand_v_recon'].detach().cpu().numpy())
                all_true_v.append(batch.ligand_atom_feature_full.detach().cpu().numpy())
                all_pred_exp.append(pred_exp.detach().cpu().numpy())
                all_true_exp.append(batch.affinity.float().detach().cpu().numpy())

        avg_loss = sum_loss / sum_n
        avg_loss_pos = sum_loss_pos / sum_n
        avg_loss_v = sum_loss_v / sum_n
        avg_loss_exp = sum_loss_exp / sum_n
        avg_loss_edge = sum_loss_edge / sum_n
        avg_loss_len = sum_loss_len / sum_n
        avg_loss_box = sum_loss_box / sum_n
        # avg_loss_count = sum_loss_count / sum_n
        avg_loss_count = 0

        atom_auroc = get_auroc(np.concatenate(all_true_v), np.concatenate(all_pred_v, axis=0),
                               feat_mode=config.data.transform.ligand_atom_mode)

        # exp_pearsonr = get_pearsonr(np.concatenate(all_true_ba, axis=0), np.concatenate(all_pred_ba, axis=0))

        if config.train.scheduler.type == 'plateau':
            scheduler.step(avg_loss)
        elif config.train.scheduler.type == 'warmup_plateau':
            scheduler.step_ReduceLROnPlateau(avg_loss)
        else:
            scheduler.step()

        # logger.info(
        #     '[Validate] Iter %05d | Loss %.6f | Loss pos %.6f | Loss v %.6f e-3 | Loss exp %.6f e-3 | Avg atom auroc %.6f' % (
        #         it, avg_loss, avg_loss_pos, avg_loss_v * 1000, avg_loss_exp * 1000, atom_auroc
        #     )
        # )
        logger.info(
            '[Validate] Iter %05d | Loss %.6f | Loss pos %.6f | Loss v %.6f e-3 | Loss exp %.6f e-3 | Loss edge %.6f e-3 | Loss len %.6f | Loss box %.6f | Loss count %.6f | Avg atom auroc %.6f' % (
                it, avg_loss, avg_loss_pos, avg_loss_v * 1000, avg_loss_exp * 1000, avg_loss_edge * 1000, avg_loss_len, avg_loss_box, avg_loss_count, atom_auroc
            )
        )
        writer.add_scalar('val/loss', avg_loss, it)
        writer.add_scalar('val/loss_pos', avg_loss_pos, it)
        writer.add_scalar('val/loss_v', avg_loss_v, it)
        writer.add_scalar('val/loss_exp', avg_loss_exp, it)
        # writer.add_scalar('val/pcc', exp_pearsonr[0], it)
        # writer.add_figure('val/pcc_fig', sns.lmplot(data=pd.DataFrame({
        #         'pred': np.concatenate(all_pred_ba, axis=0),
        #         'true': np.concatenate(all_true_ba, axis=0)
        #     }), x='pred', y='true').set(title='pcc %.6f | pvalue %.6f'%(exp_pearsonr[0], exp_pearsonr[1])).fig,it)
        writer.flush()
        # torch.cuda.empty_cache()
        return avg_loss


    try:
        t_values = []
        loss_pos_values = []
        best_loss, best_iter = None, None
        for it in range(1, config.train.max_iters + 1):
            # with torch.autograd.detect_anomaly():
            # t, loss_pos = train(it)
            train(it)
            # t_values.extend(t.tolist())
            # loss_pos_values.extend(loss_pos.tolist())
            # if it % 100 == 0:
            #     ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
            #     torch.save({
            #         'config': config,
            #         'model': model.state_dict(),
            #         'optimizer': optimizer.state_dict(),
            #         'scheduler': scheduler.state_dict(),
            #         'iteration': it,
            #     }, ckpt_path)
            
            # if (rank == 0) and (it % config.train.val_freq == 0 or it == config.train.max_iters):
            #     val_loss = validate(it)
            #     # import gc
            #     # gc.collect()
            #     # torch.cuda.empty_cache()
            #     if best_loss is None or val_loss < best_loss:
            #         logger.info(f'[Validate] Best val loss achieved: {val_loss:.6f}')
            #         best_loss, best_iter = val_loss, it
            #         ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
            #         torch.save({
            #             'config': config,
            #             'model': model.state_dict(),
            #             'optimizer': optimizer.state_dict(),
            #             'scheduler': scheduler.state_dict(),
            #             'iteration': it,
            #         }, ckpt_path)
            #     else:
            #         logger.info(f'[Validate] Val loss is not improved. '
            #                     f'Best val loss: {best_loss:.6f} at iter {best_iter}')
            if it % config.train.val_freq == 0 or it == config.train.max_iters:
                distrib.barrier()
                torch.cuda.empty_cache()
                if rank == 0:
                    val_loss = validate(it)
                    if best_loss is None or val_loss < best_loss:
                        logger.info(f'[Validate] Best val loss achieved: {val_loss:.6f}')
                        best_loss, best_iter = val_loss, it
                        ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
                        torch.save({
                            'config': config,
                            'model': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict(),
                            'iteration': it,
                        }, ckpt_path)
                    # elif best_loss < val_loss < best_loss + args.loss:
                    #     logger.info(f'[Validate] Val loss is not improved. '
                    #                 f'Best val loss: {best_loss:.6f} at iter {best_iter}')
                    #     ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
                    #     torch.save({
                    #         'config': config,
                    #         'model': model.state_dict(),
                    #         'optimizer': optimizer.state_dict(),
                    #         'scheduler': scheduler.state_dict(),
                    #         'iteration': it,
                    #     }, ckpt_path)
                    else:
                        logger.info(f'[Validate] Val loss is not improved. '
                                    f'Best val loss: {best_loss:.6f} at iter {best_iter}')
                torch.cuda.empty_cache()
                distrib.barrier()
    except KeyboardInterrupt:
        torch.save({
                    'config': config,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'iteration': it,
                }, ckpt_path)
        logger.info('Terminating...')

if __name__ == "__main__":
    torch.multiprocessing.set_start_method('spawn')
    os.environ["MASTER_ADDR"] = "localhost"

    # Start from port 12355 and find an available port
    port = 12355
    while not is_port_available(port) and port < 13000:
        port += 1

    if port >= 13000:
        raise ValueError("Could not find an available port between 12355 and 13000")

    os.environ["MASTER_PORT"] = str(port)
    num_gpus = torch.cuda.device_count()
    print("num_gpus: ", num_gpus)
    torch.multiprocessing.spawn(main, args=(num_gpus,), nprocs=num_gpus, join=True)