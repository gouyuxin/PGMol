# train_guide_ddp.py
import argparse
import os
import shutil
import sys
import socket
import time
import subprocess
import matplotlib
matplotlib.use('Agg')  # 防止 matplotlib 在多进程中出错
import matplotlib.pyplot as plt
import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.utils.tensorboard
from sklearn.metrics import roc_auc_score
from torch.nn.parallel import DistributedDataParallel as DDP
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
from models.molopt_score_model_guide import ScorePosNet3D_guided_flow


def get_free_port():
    """获取可用端口"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        s.listen(1)
        port = s.getsockname()[1]
    return port


def kill_port(port):
    """杀掉占用指定端口的进程"""
    try:
        result = subprocess.run(['lsof', '-ti', f':{port}'], 
                              capture_output=True, text=True, timeout=2)
        pids = result.stdout.strip().split('\n')
        for pid in pids:
            if pid:
                subprocess.run(['kill', '-9', pid], timeout=1)
                print(f"Killed process {pid} on port {port}")
    except:
        pass


def get_auroc(y_true, y_pred, feat_mode):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    avg_auroc = 0.
    possible_classes = set(y_true)
    for c in possible_classes:
        auroc = roc_auc_score(y_true == c, y_pred[:, c])
        avg_auroc += auroc * np.sum(y_true == c)
    return avg_auroc / len(y_true)


def get_pearsonr(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    return stats.pearsonr(y_true, y_pred)


def setup(rank, world_size, port):
    """Initialize distributed training"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)
    
    # 设置 NCCL 环境变量
    os.environ['NCCL_DEBUG'] = 'WARN'
    os.environ['NCCL_BLOCKING_WAIT'] = '1'
    os.environ['NCCL_ASYNC_ERROR_HANDLING'] = '1'
    
    # 增加超时时间到 30 分钟
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(minutes=30)
    )


def cleanup():
    """Cleanup distributed training"""
    if dist.is_initialized():
        dist.destroy_process_group()


def train_worker(rank, world_size, config, args, port):
    """Training function for each process"""
    print(f"Rank {rank}: Starting training worker")
    
    # Setup DDP
    try:
        setup(rank, world_size, port)
        torch.cuda.set_device(rank)
        device = torch.device(f'cuda:{rank}')
        print(f"Rank {rank}: DDP setup complete, using device {device}")
    except Exception as e:
        print(f"Rank {rank}: Failed to setup DDP: {e}")
        return
    
    # Set random seed
    misc.seed_all(config.train.seed + rank)
    
    # Logging (only rank 0)
    if rank == 0:
        config_name = os.path.basename(args.config)[:os.path.basename(args.config).rfind('.')]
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
    else:
        logger = None
        writer = None
        ckpt_dir = None
    
    # Transforms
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
    
    # Datasets
    if rank == 0:
        print('Loading dataset...')
    
    dataset, subsets = get_dataset(config=config.data, transform=transform)
    train_set, val_set = subsets['train'], subsets['test']
    
    if rank == 0:
        logger.info(f'Training: {len(train_set)} Validation: {len(val_set)}')
    
    # Distributed samplers
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
        seed=config.train.seed
    )
    
    val_sampler = torch.utils.data.distributed.DistributedSampler(
        val_set,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False
    )
    
    # DataLoaders
    batch_size = config.train.batch_size
    collate_exclude_keys = ['ligand_nbh_list', 'volume', 'area']
    
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=config.train.num_workers,
        follow_batch=FOLLOW_BATCH,
        exclude_keys=collate_exclude_keys,
        pin_memory=True,
        persistent_workers=(config.train.num_workers > 0)
    )
    
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=config.train.num_workers,
        follow_batch=FOLLOW_BATCH,
        exclude_keys=collate_exclude_keys,
        pin_memory=True,
        persistent_workers=(config.train.num_workers > 0)
    )
    
    train_iterator = utils_train.inf_iterator(train_loader)
    
    if rank == 0:
        logger.info(f'Batch size per GPU: {batch_size}')
    
    # Model
    if rank == 0:
        print('Building model...')
    
    model = ScorePosNet3D_guided_flow(
        config.model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        device=device
    ).to(device)
    
    # 等待所有进程加载完模型
    dist.barrier()
    
    # Wrap with DDP
    model = DDP(
        model,
        device_ids=[rank],
        output_device=rank,
        find_unused_parameters=False,  # 改为 False 提升性能
        broadcast_buffers=True
    )
    
    if rank == 0:
        logger.info(f'# trainable parameters: {misc.count_parameters(model) / 1e6:.4f} M')
    
    # Optimizer and scheduler
    optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)
    
    # Training function
    def train_step(it):
        model.train()
        train_sampler.set_epoch(it)
        optimizer.zero_grad()
        
        total_loss = 0
        total_loss_pos = 0
        total_loss_v = 0
        total_loss_ba = 0
        
        for _ in range(config.train.n_acc_batch):
            batch = next(train_iterator).to(device, non_blocking=True)
            
            protein_noise = torch.randn_like(batch.protein_pos) * config.train.pos_noise_std
            gt_protein_pos = batch.protein_pos + protein_noise
            
            results = model.module.get_VP_ba_loss(
                protein_pos=gt_protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch.protein_element_batch,
                ligand_pos=batch.ligand_pos,
                ligand_v=batch.ligand_atom_feature_full,
                affinity=batch.affinity.float(),
                batch_ligand=batch.ligand_element_batch
            )
            
            loss = results['loss'] / config.train.n_acc_batch
            loss.backward()
            
            total_loss += results['loss'].item()
            total_loss_pos += results['loss_pos'].item()
            total_loss_v += results['loss_v'].item()
            total_loss_ba += results['loss_ba'].item()
        
        grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        optimizer.step()
        
        # 同步损失值
        loss_tensor = torch.tensor([total_loss, total_loss_pos, total_loss_v, total_loss_ba], device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        loss_tensor /= world_size
        
        if rank == 0 and it % args.train_report_iter == 0:
            logger.info(
                f'[Train] Iter {it:06d} | Loss {loss_tensor[0]/config.train.n_acc_batch:.6f} '
                f'| pos {loss_tensor[1]:.6f} | v {loss_tensor[2]:.6f} | ba {loss_tensor[3]:.6f} '
                f'| LR {optimizer.param_groups[0]["lr"]:.2e} | Grad {grad_norm:.2f}'
            )
            writer.add_scalar('train/loss', loss_tensor[0]/config.train.n_acc_batch, it)
            writer.add_scalar('train/loss_pos', loss_tensor[1], it)
            writer.add_scalar('train/loss_v', loss_tensor[2], it)
            writer.add_scalar('train/loss_ba', loss_tensor[3], it)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
            writer.add_scalar('train/grad_norm', grad_norm, it)
    
    # Validation function
    def validate(it):
        model.eval()
        
        sum_loss = 0
        sum_loss_pos = 0
        sum_loss_v = 0
        sum_loss_ba = 0
        sum_n = 0
        
        all_pred_v, all_true_v = [], []
        all_pred_ba, all_true_ba = [], []
        
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device, non_blocking=True)
                batch_size = batch.num_graphs
                
                for t in np.linspace(0, model.module.num_timesteps - 1, 10).astype(int):
                    time_step = torch.full((batch_size,), t, device=device, dtype=torch.long)
                    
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
                    
                    sum_loss += results['loss'].item() * batch_size
                    sum_loss_pos += results['loss_pos'].item() * batch_size
                    sum_loss_v += results['loss_v'].item() * batch_size
                    sum_loss_ba += results['loss_ba'].item() * batch_size
                    sum_n += batch_size
                    
                    all_pred_v.append(results['ligand_v_recon'].cpu().numpy())
                    all_true_v.append(batch.ligand_atom_feature_full.cpu().numpy())
                    all_pred_ba.append(results['pred_ba'].cpu().numpy())
                    all_true_ba.append(batch.affinity.cpu().numpy())
        
        # All reduce
        metrics = torch.tensor([sum_loss, sum_loss_pos, sum_loss_v, sum_loss_ba, sum_n], device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        
        avg_loss = metrics[0].item() / metrics[4].item()
        avg_loss_pos = metrics[1].item() / metrics[4].item()
        avg_loss_v = metrics[2].item() / metrics[4].item()
        avg_loss_ba = metrics[3].item() / metrics[4].item()
        
        if rank == 0:
            all_pred_v = np.concatenate(all_pred_v)
            all_true_v = np.concatenate(all_true_v)
            all_pred_ba = np.concatenate(all_pred_ba)
            all_true_ba = np.concatenate(all_true_ba)
            
            atom_auroc = get_auroc(all_true_v, all_pred_v, config.data.transform.ligand_atom_mode)
            pcc = get_pearsonr(all_true_ba, all_pred_ba)
            
            logger.info(
                f'[Validate] Iter {it:06d} | Loss {avg_loss:.6f} '
                f'| pos {avg_loss_pos:.6f} | v {avg_loss_v*1000:.2f}e-3 '
                f'| ba {avg_loss_ba*1000:.2f}e-3 | AtomAUROC {atom_auroc:.4f} '
                f'| PCC {pcc[0]:.4f} (p={pcc[1]:.2e})'
            )
            
            writer.add_scalar('val/loss', avg_loss, it)
            writer.add_scalar('val/loss_pos', avg_loss_pos, it)
            writer.add_scalar('val/loss_v', avg_loss_v, it)
            writer.add_scalar('val/loss_ba', avg_loss_ba, it)
            writer.add_scalar('val/atom_auroc', atom_auroc, it)
            writer.add_scalar('val/pcc', pcc[0], it)
            
            try:
                fig, ax = plt.subplots(figsize=(8, 6))
                df = pd.DataFrame({'pred': all_pred_ba.flatten(), 'true': all_true_ba.flatten()})
                sns.regplot(data=df, x='pred', y='true', ax=ax)
                ax.set_title(f'PCC {pcc[0]:.4f} | p={pcc[1]:.2e}')
                writer.add_figure('val/affinity_scatter', fig, it)
                plt.close(fig)
            except:
                pass
            
            writer.flush()
        
        # Scheduler step
        if scheduler:
            if config.train.scheduler.type == 'plateau':
                scheduler.step(avg_loss)
            elif config.train.scheduler.type == 'warmup_plateau':
                scheduler.step_ReduceLROnPlateau(avg_loss)
            else:
                scheduler.step()
        
        return avg_loss if rank == 0 else None
    
    # Training loop
    best_loss = float('inf')
    best_iter = 0
    
    try:
        for it in range(1, config.train.max_iters + 1):
            train_step(it)
            
            if rank == 0 and it % config.train.save_freq == 0:
                ckpt_path = os.path.join(ckpt_dir, f'{it:06d}.pt')
                torch.save({
                    'config': config,
                    'model': model.module.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler else None,
                    'iteration': it,
                }, ckpt_path)
            
            if it % config.train.val_freq == 0 or it == config.train.max_iters:
                val_loss = validate(it)
                
                if rank == 0:
                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_iter = it
                        torch.save({
                            'config': config,
                            'model': model.module.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'scheduler': scheduler.state_dict() if scheduler else None,
                            'iteration': it,
                            'val_loss': val_loss,
                        }, os.path.join(ckpt_dir, 'best.pt'))
                        logger.info(f'✓ Best model saved at iter {it} with val loss {val_loss:.6f}')
                    else:
                        logger.info(f'✗ Val loss not improved. Best: {best_loss:.6f} @ iter {best_iter}')
            
            # 同步所有进程
            dist.barrier()
    
    except KeyboardInterrupt:
        if rank == 0:
            logger.info('Training interrupted by user')
    except Exception as e:
        if rank == 0:
            logger.error(f'Training error: {e}')
            import traceback
            traceback.print_exc()
    finally:
        if rank == 0:
            logger.info(f'Training completed. Best val loss: {best_loss:.6f} at iter {best_iter}')
            writer.close()
        cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/training_guide.yml')
    parser.add_argument('--logdir', type=str, default='./logs_vpflow')
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--train_report_iter', type=int, default=100)
    args = parser.parse_args()
    
    # 加载配置
    config = misc.load_config(args.config)
    
    # 获取 GPU 数量
    world_size = torch.cuda.device_count()
    if world_size == 0:
        print("No GPUs found!")
        sys.exit(1)
    
    # 清理旧进程并获取可用端口
    for port in range(12355, 12360):
        kill_port(port)
    time.sleep(1)
    
    port = get_free_port()
    print(f"\nStarting DDP training with {world_size} GPUs on port {port}\n")
    
    # 启动多进程训练
    mp.spawn(
        train_worker,
        args=(world_size, config, args, port),
        nprocs=world_size,
        join=True
    )