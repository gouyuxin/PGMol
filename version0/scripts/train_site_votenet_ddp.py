#!/usr/bin/env python
"""
SiteVoteNetESP 多卡 DDP 训练（独立新脚本，不改 train_site_votenet.py /
train_vpflow_guide_ba_ddp.py）。

用法：
  # 自动检测 GPU 数并 spawn
  python scripts/train_site_votenet_ddp.py \
    --config configs/training_site_votenet.yml

  # 续训
  python scripts/train_site_votenet_ddp.py \
    --config configs/training_site_votenet.yml \
    --resume /path/to/checkpoints/best.pt

环境（可选，与 vpflow DDP 一致）：
  export NCCL_ASYNC_ERROR_HANDLING=1
  export NCCL_P2P_DISABLE=1
"""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.distributed as distrib
import torch.utils.tensorboard
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.data.distributed import DistributedSampler
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import Compose
from tqdm.auto import tqdm

import utils.misc as misc
import utils.train as utils_train
import utils.transforms as trans
from datasets import get_dataset
from datasets.pl_data import FOLLOW_BATCH
from models.common import add_batch_global_protein_residue_id
from models.site_votenet_esp import SiteVoteNetESP

try:
    torch._C._jit_override_can_fuse_on_cpu(False)
    torch._C._jit_override_can_fuse_on_gpu(False)
except Exception:
    pass


def is_port_available(port, host='localhost'):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        s.close()
        return True
    except OSError:
        s.close()
        return False


def _batch_protein_filenames(batch):
    fn = getattr(batch, 'protein_filename', None)
    if fn is None:
        return None
    if isinstance(fn, (list, tuple)):
        return [x.decode() if isinstance(x, (bytes, bytearray)) else str(x) for x in fn]
    if isinstance(fn, (bytes, bytearray)):
        return [fn.decode()]
    if isinstance(fn, str):
        return [fn] * int(batch.num_graphs)
    try:
        return list(fn)
    except Exception:
        return None


def _strip_module_prefix(state):
    if any(k.startswith('module.') for k in state):
        return {k.replace('module.', '', 1): v for k, v in state.items()}
    return state


def _bare_state_dict(model):
    raw = model.state_dict()
    return _strip_module_prefix(raw)


def main(rank, num_gpus):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/training_site_votenet.yml')
    parser.add_argument('--logdir', type=str, default='./logs_paflow')
    parser.add_argument('--tag', type=str, default='site_votenet_ddp')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument(
        '--resume_dir', type=str, default=None,
        help='续训复用的 log 目录；默认取 --resume 所在实验目录',
    )
    parser.add_argument('--train_report_iter', type=int, default=None,
                        help='覆盖 config.train.train_report_iter')
    args = parser.parse_args()

    config = misc.load_config(args.config)
    misc.seed_all(config.train.seed + rank)

    report_iter = int(
        args.train_report_iter
        if args.train_report_iter is not None
        else getattr(config.train, 'train_report_iter', 50)
    )

    # ---- logging / dirs（仅 rank0）----
    logger = writer = None
    log_dir = ckpt_dir = None
    if rank == 0:
        if args.resume is not None:
            resume_path = os.path.abspath(args.resume)
            if not os.path.isfile(resume_path):
                raise FileNotFoundError(f'--resume not found: {resume_path}')
            if args.resume_dir is not None:
                log_dir = os.path.abspath(args.resume_dir)
            else:
                log_dir = os.path.dirname(os.path.dirname(resume_path))
            ckpt_dir = os.path.join(log_dir, 'checkpoints')
            os.makedirs(ckpt_dir, exist_ok=True)
            logger = misc.get_logger('train', log_dir)
            writer = torch.utils.tensorboard.SummaryWriter(log_dir)
            logger.info(f'Resume training from {resume_path}')
            logger.info(f'Reuse log_dir={log_dir}')
        else:
            log_dir = misc.get_new_log_dir(
                args.logdir, prefix='training_site_votenet', tag=args.tag)
            ckpt_dir = os.path.join(log_dir, 'checkpoints')
            os.makedirs(ckpt_dir, exist_ok=True)
            logger = misc.get_logger('train', log_dir)
            writer = torch.utils.tensorboard.SummaryWriter(log_dir)
            shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
            shutil.copy2(
                os.path.join(ROOT, 'models', 'site_votenet_esp.py'),
                os.path.join(log_dir, 'site_votenet_esp.py'),
            )
            shutil.copy2(
                os.path.join(ROOT, 'scripts', 'train_site_votenet_ddp.py'),
                os.path.join(log_dir, 'train_site_votenet_ddp.py'),
            )
        logger.info(args)
        logger.info(config)
        logger.info(f'num_gpus={num_gpus}')

    torch.cuda.set_device(rank)
    distrib.init_process_group(
        backend='nccl', rank=rank, world_size=num_gpus, init_method='env://',
    )

    # ---- data ----
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_featurizer = trans.FeaturizeLigandAtom(config.data.transform.ligand_atom_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform = Compose([
        protein_featurizer,
        ligand_featurizer,
        bond_featurizer,
        trans.NormalizeVina(config.data.name),
    ])

    esp_cache = None
    esp_dir = getattr(config.data, 'esp_dir', None)
    if esp_dir:
        from utils.esp_complementarity import ESPGridCache
        if rank == 0 and not os.path.isdir(esp_dir):
            logger.warning(f'esp_dir 不存在: {esp_dir}，ESP 特征/tie-break 将降级')
        if os.path.isdir(esp_dir):
            esp_cache = ESPGridCache(esp_dir)
            if rank == 0:
                logger.info(f'ESP cache ON: {esp_dir}')

    if rank == 0:
        logger.info('Loading dataset...')
    dataset, subsets = get_dataset(config=config.data, transform=transform)
    train_set, val_set = subsets['train'], subsets['test']
    if rank == 0:
        logger.info(f'Train={len(train_set)} Val={len(val_set)}')

    collate_exclude_keys = ['ligand_nbh_list', 'volume', 'area']
    train_sampler = DistributedSampler(
        train_set, num_replicas=num_gpus, rank=rank, shuffle=True, drop_last=False,
    )
    train_iterator = utils_train.inf_iterator(DataLoader(
        train_set,
        batch_size=config.train.batch_size,
        sampler=train_sampler,
        num_workers=config.train.num_workers,
        follow_batch=FOLLOW_BATCH,
        exclude_keys=collate_exclude_keys,
    ))
    val_loader = None
    if rank == 0:
        val_loader = DataLoader(
            val_set, config.train.batch_size, shuffle=False,
            follow_batch=FOLLOW_BATCH, exclude_keys=collate_exclude_keys,
        )

    # ---- model ----
    if rank == 0:
        logger.info('Building SiteVoteNetESP...')
    model = SiteVoteNetESP(
        config, protein_atom_feature_dim=protein_featurizer.feature_dim,
    ).cuda(rank)
    model = DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
    if rank == 0:
        logger.info(f'# trainable parameters: {misc.count_parameters(model) / 1e6:.4f} M')

    optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    # ---- resume ----
    start_it = 1
    best_rmse, best_iter = float('inf'), None
    if args.resume is not None:
        resume_path = os.path.abspath(args.resume)
        ckpt = torch.load(resume_path, map_location=f'cuda:{rank}')
        state = _strip_module_prefix(ckpt['model'])
        model.module.load_state_dict(state)
        if ckpt.get('optimizer') is not None:
            optimizer.load_state_dict(ckpt['optimizer'])
        if ckpt.get('scheduler') is not None:
            scheduler.load_state_dict(ckpt['scheduler'])
        start_it = int(ckpt.get('iteration', 0)) + 1
        best_rmse = float(ckpt.get('best_rmse', ckpt.get('best_loss', float('inf'))))
        best_iter = ckpt.get('best_iter', None)
        if rank == 0:
            logger.info(
                f'Loaded ckpt iter={ckpt.get("iteration")} -> continue from {start_it}; '
                f'best_rmse={best_rmse} best_iter={best_iter}'
            )
        distrib.barrier()

    def train_step(it):
        model.train()
        # DistributedSampler epoch：按 iter 推进，保证多卡不重复
        train_sampler.set_epoch(it)

        batch = next(train_iterator).cuda(rank)
        add_batch_global_protein_residue_id(batch)
        protein_noise = torch.randn_like(batch.protein_pos) * config.train.pos_noise_std
        results = model.module.get_site_loss(
            protein_pos=batch.protein_pos + protein_noise,
            protein_v=batch.protein_atom_feature.float(),
            batch_protein=batch.protein_element_batch,
            ligand_pos=batch.ligand_pos,
            batch_ligand=batch.ligand_element_batch,
            protein_residue_id_global=getattr(batch, 'protein_residue_id_global', None),
            protein_atom_name=getattr(batch, 'protein_atom_name', None),
            protein_filenames=_batch_protein_filenames(batch),
            esp_cache=esp_cache,
        )
        loss = results['loss']
        optimizer.zero_grad()
        loss.backward()
        grad = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        optimizer.step()

        if rank == 0 and it % report_iter == 0:
            logger.info(
                '[Train] Iter %d | loss %.4f | vote %.4f | type %.4f | conf %.4f | '
                'site %.4f | rmse %.3f Å | lr %.3g | grad %.3f' % (
                    it, float(loss),
                    float(results['loss_residue_vote']),
                    float(results['loss_residue_vote_type']),
                    float(results['loss_residue_vote_conf']),
                    float(results['loss_site_center']),
                    float(results['site_center_rmse']),
                    optimizer.param_groups[0]['lr'],
                    float(grad),
                )
            )
            for k, v in results.items():
                if torch.is_tensor(v) and v.squeeze().ndim == 0:
                    writer.add_scalar(f'train/{k}', v, it)
            writer.add_scalar('train/grad', grad, it)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], it)
            writer.flush()

    @torch.no_grad()
    def validate(it):
        model.eval()
        sum_loss, sum_rmse, n = 0.0, 0.0, 0
        for batch in tqdm(val_loader, desc='val', leave=False):
            batch = batch.cuda(rank)
            add_batch_global_protein_residue_id(batch)
            results = model.module.get_site_loss(
                protein_pos=batch.protein_pos,
                protein_v=batch.protein_atom_feature.float(),
                batch_protein=batch.protein_element_batch,
                ligand_pos=batch.ligand_pos,
                batch_ligand=batch.ligand_element_batch,
                protein_residue_id_global=getattr(batch, 'protein_residue_id_global', None),
                protein_atom_name=getattr(batch, 'protein_atom_name', None),
                protein_filenames=_batch_protein_filenames(batch),
                esp_cache=esp_cache,
            )
            bs = batch.num_graphs
            sum_loss += float(results['loss']) * bs
            sum_rmse += float(results['site_center_rmse']) * bs
            n += bs
        avg_loss = sum_loss / max(n, 1)
        avg_rmse = sum_rmse / max(n, 1)
        logger.info('[Val] Iter %d | loss %.4f | site_rmse %.3f Å' % (it, avg_loss, avg_rmse))
        writer.add_scalar('val/loss', avg_loss, it)
        writer.add_scalar('val/site_rmse', avg_rmse, it)
        writer.flush()
        if hasattr(scheduler, 'step'):
            try:
                scheduler.step(avg_rmse)
            except TypeError:
                scheduler.step()
        return avg_rmse

    def _pack_ckpt(it):
        return {
            'config': config,
            'model': _bare_state_dict(model),  # 无 module. 前缀，便于单卡/采样加载
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler is not None else None,
            'iteration': it,
            'best_rmse': best_rmse,
            'best_iter': best_iter,
            'kind': 'site_votenet_esp',
        }

    try:
        if rank == 0:
            logger.info(f'Start training from iter={start_it} to {config.train.max_iters}')
        max_iters = int(config.train.max_iters)
        for it in range(start_it, max_iters + 1):
            train_step(it)

            save_freq = int(getattr(config.train, 'save_freq', 0) or 0)
            if rank == 0 and save_freq > 0 and it % save_freq == 0:
                path = os.path.join(ckpt_dir, f'{it}.pt')
                torch.save(_pack_ckpt(it), path)
                torch.save(_pack_ckpt(it), os.path.join(ckpt_dir, 'latest.pt'))
                logger.info(f'[Checkpoint] saved {path}')

            if it % int(config.train.val_freq) == 0 or it == max_iters:
                distrib.barrier()
                torch.cuda.empty_cache()
                if rank == 0:
                    rmse = validate(it)
                    torch.save(_pack_ckpt(it), os.path.join(ckpt_dir, 'latest.pt'))
                    if rmse < best_rmse:
                        best_rmse, best_iter = rmse, it
                        torch.save(_pack_ckpt(it), os.path.join(ckpt_dir, 'best.pt'))
                        logger.info(f'  -> new best rmse={best_rmse:.3f} Å @ iter={it}')
                torch.cuda.empty_cache()
                distrib.barrier()
    except KeyboardInterrupt:
        if rank == 0:
            path = os.path.join(ckpt_dir, 'interrupt.pt')
            torch.save(_pack_ckpt(it), path)
            logger.info(f'Terminating... saved {path}')
        distrib.barrier()
    finally:
        distrib.destroy_process_group()


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn')
    os.environ['MASTER_ADDR'] = 'localhost'

    port = 12355
    while not is_port_available(port) and port < 13000:
        port += 1
    if port >= 13000:
        raise ValueError('Could not find an available port between 12355 and 13000')
    os.environ['MASTER_PORT'] = str(port)

    if '--config' not in sys.argv:
        sys.argv.extend(['--config', './configs/training_site_votenet.yml'])

    num_gpus = torch.cuda.device_count()
    print('num_gpus:', num_gpus, '| script: train_site_votenet_ddp')
    if num_gpus < 1:
        raise RuntimeError('No CUDA GPU found for DDP training')
    torch.multiprocessing.spawn(main, args=(num_gpus,), nprocs=num_gpus, join=True)
