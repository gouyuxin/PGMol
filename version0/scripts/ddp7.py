import argparse
import os
import shutil
import sys
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.distributed as dist
import torch.utils.tensorboard
from sklearn.metrics import roc_auc_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose
from scipy import stats
import seaborn as sns
import pandas as pd

import utils.misc as misc
import utils.train as utils_train
import utils.transforms as trans
from datasets import get_dataset
from datasets.pl_data import FOLLOW_BATCH
from models.molopt_score_model_guide import ScorePosNet3D_guided_flow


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


def get_pearsonr(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return stats.pearsonr(y_true, y_pred)


def reduce_tensor(tensor, world_size):
    """平均聚合所有进程上的标量张量"""
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= world_size
    return rt


def train_worker(args):
    """
    单进程训练入口（由 torchrun 启动多个进程）
    """
    # ----- DDP 基本信息 -----
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl")

    is_main = (rank == 0)
    if is_main:
        print(f"[Rank {rank}] World size: {world_size}, Local rank: {local_rank}")

    # ----- 读取配置 -----
    config = misc.load_config(args.config)
    config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
    misc.seed_all(config.train.seed + rank)

    # ----- 日志（只在 rank 0 上） -----
    if is_main:
        log_dir = misc.get_new_log_dir(args.logdir, prefix=config_name, tag=args.tag)
        ckpt_dir = os.path.join(log_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        vis_dir = os.path.join(log_dir, 'vis')
        os.makedirs(vis_dir, exist_ok=True)

        logger = misc.get_logger('train', log_dir)
        writer = torch.utils.tensorboard.SummaryWriter(log_dir)
        logger.info(args)
        logger.info(config)

        shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
        if os.path.exists('./models'):
            shutil.copytree('./models', os.path.join(log_dir, 'models'))
        if os.path.exists('./scripts'):
            shutil.copytree('./scripts', os.path.join(log_dir, 'scripts'))

        print(f"[Rank {rank}] Logging to {log_dir}")
    else:
        log_dir = None
        ckpt_dir = None
        logger = None
        writer = None

    # ----- 数据预处理 -----
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(config.data.transform.ligand_atom_mode)
    transform_list = [
        protein_featurizer,
        ligand_featurizer,
        trans.FeaturizeLigandBond(),
        trans.NormalizeVina(config.data.name)
    ]
    if config.data.transform.random_rot:
        transform_list.append(trans.RandomRotation())
    transform = Compose(transform_list)

    # ----- 数据集和 DataLoader -----
    if is_main:
        print("[Data] Loading dataset...")

    dataset, subsets = get_dataset(
        config=config.data,
        transform=transform
    )
    train_set, val_set = subsets['train'], subsets['test']

    if is_main:
        print(f"[Data] Training: {len(train_set)}  Validation: {len(val_set)}")

    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True
    )
    val_sampler = torch.utils.data.distributed.DistributedSampler(
        val_set, num_replicas=world_size, rank=rank, shuffle=False
    )

    per_gpu_batch_size = max(1, config.train.batch_size // world_size)
    if is_main:
        print(f"[Data] Batch size per GPU: {per_gpu_batch_size}")

    collate_exclude_keys = ['ligand_nbh_list', 'volume', 'area']

    num_workers = config.train.num_workers

    train_loader = DataLoader(
        train_set,
        batch_size=per_gpu_batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        follow_batch=FOLLOW_BATCH,
        exclude_keys=collate_exclude_keys,
        pin_memory=True
    )
    train_iterator = utils_train.inf_iterator(train_loader)

    val_loader = DataLoader(
        val_set,
        batch_size=per_gpu_batch_size,
        sampler=val_sampler,
        num_workers=num_workers,
        follow_batch=FOLLOW_BATCH,
        exclude_keys=collate_exclude_keys,
        pin_memory=True
    )

    # ----- 模型 -----
    if is_main:
        print("[Model] Building model...")

    model = ScorePosNet3D_guided_flow(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        device=device
    ).to(device)

    # DDP 包装
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    if is_main:
        n_params = misc.count_parameters(model) / 1e6
        print(f"[Model] protein feature dim: {protein_featurizer.feature_dim}, "
              f"ligand feature dim: {ligand_featurizer.feature_dim}")
        print(f"[Model] # trainable parameters: {n_params:.4f} M")
        logger.info(f'# trainable parameters: {n_params:.4f} M')

    # ----- 优化器 & 学习率调度 -----
    optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    # ----- Early Stopping -----
    early_stop_patience = 100        # 连续 100 次验证不提升就停
    early_stop_counter = 0
    best_loss, best_iter = None, None

    # ====================== 定义 train step ======================
    def train_step(it):
        nonlocal train_iterator

        model.train()
        train_sampler.set_epoch(it)
        optimizer.zero_grad()

        total_loss = 0.0
        total_loss_pos = 0.0
        total_loss_v = 0.0
        total_loss_ba = 0.0

        for _ in range(config.train.n_acc_batch):
            batch = next(train_iterator).to(device)

            protein_noise = torch.randn_like(batch.protein_pos) * config.train.pos_noise_std
            gt_protein_pos = batch.protein_pos + protein_noise

            # DDP 包装后的 model 要通过 .module 调用自定义方法
            results = model.module.get_VP_ba_loss(
                protein_pos=gt_protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch.protein_element_batch,

                ligand_pos=batch.ligand_pos,
                ligand_v=batch.ligand_atom_feature_full,
                affinity=batch.affinity.float(),
                batch_ligand=batch.ligand_element_batch
            )
            loss, loss_pos, loss_v, loss_ba = (
                results['loss'], results['loss_pos'], results['loss_v'], results['loss_ba']
            )

            loss = loss / config.train.n_acc_batch
            loss.backward()

            total_loss += float(loss) * config.train.n_acc_batch
            total_loss_pos += float(loss_pos)
            total_loss_v += float(loss_v)
            total_loss_ba += float(loss_ba)

        orig_grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        optimizer.step()

        # 聚合 loss 到所有进程
        total_loss_tensor = reduce_tensor(torch.tensor(total_loss, device=device), world_size)
        total_loss_pos_tensor = reduce_tensor(torch.tensor(total_loss_pos, device=device), world_size)
        total_loss_v_tensor = reduce_tensor(torch.tensor(total_loss_v, device=device), world_size)
        total_loss_ba_tensor = reduce_tensor(torch.tensor(total_loss_ba, device=device), world_size)
        orig_grad_norm_tensor = reduce_tensor(torch.tensor(float(orig_grad_norm), device=device), world_size)

        if is_main and it % args.train_report_iter == 0:
            logger.info(
                '[Train] Iter %d | Loss %.6f (pos %.6f | v %.6f | ba %.6f) | Lr: %.6f | Grad Norm: %.6f' % (
                    it,
                    total_loss_tensor.item(),
                    total_loss_pos_tensor.item(),
                    total_loss_v_tensor.item(),
                    total_loss_ba_tensor.item(),
                    optimizer.param_groups[0]['lr'],
                    orig_grad_norm_tensor.item()
                )
            )
            for k, v in results.items():
                if torch.is_tensor(v) and v.squeeze().ndim == 0:
                    writer.add_scalar(f'train/{k}', v, it)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
            writer.add_scalar('train/grad', orig_grad_norm_tensor.item(), it)
            writer.flush()

        return results.get('t', torch.tensor(0.0, device=device)), results.get('loss_pos_all', torch.tensor(0.0, device=device))

    # ====================== 定义 validate ======================
    def validate(it):
        model.eval()
        sum_loss, sum_loss_pos, sum_loss_v, sum_loss_ba, sum_n = 0., 0., 0., 0., 0.
        all_pred_v, all_true_v, all_pred_ba, all_true_ba = [], [], [], []

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                batch = batch.to(device)
                batch_size = batch.num_graphs

                for t in np.linspace(0, model.module.num_timesteps - 1, 5).astype(int):
                    time_step = torch.tensor([t] * batch_size, device=device)
                    results = model.module.get_VP_ba_loss(
                        protein_pos=batch.protein_pos,
                        protein_v=batch.protein_atom_feature.float(),
                        batch_protein=batch.protein_element_batch,

                        ligand_pos=batch.ligand_pos,
                        ligand_v=batch.ligand_atom_feature_full,
                        affinity=batch.affinity.float(),
                        batch_ligand=batch.ligand_element_batch,
                        time_step=time_step
                    )
                    loss, loss_pos, loss_v, loss_ba, pred_ba = (
                        results['loss'], results['loss_pos'], results['loss_v'], results['loss_ba'], results['pred_ba']
                    )

                    sum_loss += float(loss) * batch_size
                    sum_loss_pos += float(loss_pos) * batch_size
                    sum_loss_v += float(loss_v) * batch_size
                    sum_loss_ba += float(loss_ba) * batch_size
                    sum_n += batch_size

                    # 只在 rank 0 上收集用于画图和指标
                    if is_main:
                        all_pred_v.append(results['ligand_v_recon'].detach().cpu().numpy())
                        all_true_v.append(batch.ligand_atom_feature_full.detach().cpu().numpy())
                        all_pred_ba.append(pred_ba.detach().cpu().numpy())
                        all_true_ba.append(batch.affinity.float().detach().cpu().numpy())

        # 所有进程聚合 loss
        sum_loss_tensor = torch.tensor(sum_loss, device=device)
        sum_loss_pos_tensor = torch.tensor(sum_loss_pos, device=device)
        sum_loss_v_tensor = torch.tensor(sum_loss_v, device=device)
        sum_loss_ba_tensor = torch.tensor(sum_loss_ba, device=device)
        sum_n_tensor = torch.tensor(sum_n, device=device)

        dist.all_reduce(sum_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_loss_pos_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_loss_v_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_loss_ba_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(sum_n_tensor, op=dist.ReduceOp.SUM)

        avg_loss = sum_loss_tensor.item() / sum_n_tensor.item()
        avg_loss_pos = sum_loss_pos_tensor.item() / sum_n_tensor.item()
        avg_loss_v = sum_loss_v_tensor.item() / sum_n_tensor.item()
        avg_loss_ba = sum_loss_ba_tensor.item() / sum_n_tensor.item()

        atom_auroc = 0.0
        exp_pearsonr = (0.0, 1.0)

        if is_main:
            try:
                all_pred_v_concat = np.concatenate(all_pred_v, axis=0)
                all_true_v_concat = np.concatenate(all_true_v, axis=0)
                all_pred_ba_concat = np.concatenate(all_pred_ba, axis=0)
                all_true_ba_concat = np.concatenate(all_true_ba, axis=0)

                atom_auroc = get_auroc(
                    all_true_v_concat,
                    all_pred_v_concat,
                    feat_mode=config.data.transform.ligand_atom_mode
                )
                exp_pearsonr = get_pearsonr(all_true_ba_concat, all_pred_ba_concat)
            except Exception as e:
                print(f"[Rank {rank}] Metric computation error: {e}")

        # 学习率调度器（用 avg_loss）
        if config.train.scheduler.type == 'plateau':
            scheduler.step(avg_loss)
        elif config.train.scheduler.type == 'warmup_plateau':
            scheduler.step_ReduceLROnPlateau(avg_loss)
        else:
            scheduler.step()

        if is_main:
            logger.info(
                '[Validate] Iter %05d | Loss %.6f | Loss pos %.6f | '
                'Loss v %.6f e-3 | Loss ba %.6f e-3 | Avg atom auroc %.6f' % (
                    it, avg_loss, avg_loss_pos, avg_loss_v * 1000, avg_loss_ba * 1000, atom_auroc
                )
            )

            writer.add_scalar('val/loss', avg_loss, it)
            writer.add_scalar('val/loss_pos', avg_loss_pos, it)
            writer.add_scalar('val/loss_v', avg_loss_v, it)
            writer.add_scalar('val/loss_ba', avg_loss_ba, it)
            writer.add_scalar('val/pcc', exp_pearsonr[0], it)

            # 画相关性图
            try:
                fig, ax = plt.subplots(figsize=(6, 5))
                df = pd.DataFrame({
                    'pred': np.concatenate(all_pred_ba, axis=0),
                    'true': np.concatenate(all_true_ba, axis=0)
                })
                sns.regplot(data=df, x='pred', y='true', ax=ax)
                ax.set_title(f'pcc {exp_pearsonr[0]:.6f} | pvalue {exp_pearsonr[1]:.6f}')
                writer.add_figure('val/pcc_fig', fig, it)
                plt.close(fig)
            except Exception as e:
                print(f"[Rank {rank}] Plot error: {e}")

            writer.flush()

        return avg_loss

    # ====================== 主训练循环 ======================
    try:
        if is_main:
            print("[Train] Start training loop")

        for it in range(1, config.train.max_iters + 1):
            if is_main and it % 10 == 0:
                print(f"[Train] Iteration {it}/{config.train.max_iters}")

            _, _ = train_step(it)

            # 保存普通 checkpoint（只有 rank 0）
            if is_main and it % config.train.save_freq == 0:
                ckpt_path = os.path.join(ckpt_dir, f'{it}.pt')
                torch.save({
                    'config': config,
                    'model': model.module.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'iteration': it,
                }, ckpt_path)
                print(f"[Rank 0] Saved checkpoint at iter {it}")

            # 验证
            do_validate = (it % config.train.val_freq == 0) or (it == config.train.max_iters)
            if do_validate:
                val_loss = validate(it)

                # Early Stopping 判定在 rank 0 上进行
                stop_flag = False
                if is_main:
                    if best_loss is None or val_loss < best_loss:
                        best_loss, best_iter = val_loss, it
                        early_stop_counter = 0
                        logger.info(f'[Validate] Best val loss achieved: {val_loss:.6f}')
                        ckpt_path = os.path.join(ckpt_dir, 'best.pt')
                        torch.save({
                            'config': config,
                            'model': model.module.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict(),
                            'iteration': it,
                        }, ckpt_path)
                        print(f"[Rank 0] Saved BEST checkpoint at iter {it}")
                    else:
                        early_stop_counter += 1
                        logger.info(
                            f'[Validate] Val loss not improved. Best: {best_loss:.6f} at iter {best_iter}, '
                            f'counter {early_stop_counter}/{early_stop_patience}'
                        )
                        if early_stop_counter >= early_stop_patience:
                            logger.info(
                                f'[Early Stop] No improvement for {early_stop_patience} validations. Stopping.'
                            )
                            stop_flag = True

                # 把 stop_flag 广播到所有进程
                stop_tensor = torch.tensor(int(stop_flag), device=device)
                if world_size > 1:
                    dist.broadcast(stop_tensor, src=0)
                if stop_tensor.item() == 1:
                    break

            if world_size > 1:
                dist.barrier()

    except Exception as e:
        if is_main:
            print(f"[Rank 0] Training error: {e}")
            if ckpt_dir is not None:
                ckpt_path = os.path.join(ckpt_dir, 'interrupted.pt')
                torch.save({
                    'config': config,
                    'model': model.module.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'iteration': it,
                }, ckpt_path)
                print(f"[Rank 0] Saved interrupted checkpoint at iter {it}")

        import traceback
        traceback.print_exc()

    finally:
        dist.destroy_process_group()
        if is_main:
            print("[Train] Training finished")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/training_guide.yml')
    parser.add_argument('--logdir', type=str, default='./logs_vpflow')
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--train_report_iter', type=int, default=200)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA is not available. Exiting.")
        sys.exit(1)

    train_worker(args)
