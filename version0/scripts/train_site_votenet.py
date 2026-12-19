#!/usr/bin/env python
"""
预训练位点模型训练入口（独立，不改动 train_vpflow_guide_ba_ddp.py）。

用法：
  python scripts/train_site_votenet.py \
    --config configs/training_site_votenet.yml
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.utils.tensorboard
from torch.nn.utils import clip_grad_norm_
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


def _batch_protein_filenames(batch):
    fn = getattr(batch, 'protein_filename', None)
    if fn is None:
        return None
    if isinstance(fn, (list, tuple)):
        out = []
        for x in fn:
            if isinstance(x, (bytes, bytearray)):
                out.append(x.decode())
            else:
                out.append(x)
        return out
    if isinstance(fn, (bytes, bytearray)):
        return [fn.decode()]
    # PyG 可能把字符串打成 list of chars / 单值
    if isinstance(fn, str):
        return [fn] * int(batch.num_graphs)
    try:
        return list(fn)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='./configs/training_site_votenet.yml')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--logdir', type=str, default='./logs_paflow')
    parser.add_argument('--tag', type=str, default='site_votenet')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    config = misc.load_config(args.config)
    misc.seed_all(config.train.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    log_dir = misc.get_new_log_dir(args.logdir, prefix='training_site_votenet', tag=args.tag)
    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = misc.get_logger('train', log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)
    logger.info(args)
    logger.info(config)
    shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
    shutil.copy2(
        os.path.join(ROOT, 'models', 'site_votenet_esp.py'),
        os.path.join(log_dir, 'site_votenet_esp.py'),
    )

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
        if not os.path.isdir(esp_dir):
            logger.warning(f'esp_dir 不存在: {esp_dir}，ESP 特征/tie-break 将降级')
        else:
            esp_cache = ESPGridCache(esp_dir)
            logger.info(f'ESP cache ON: {esp_dir}')

    dataset, subsets = get_dataset(config=config.data, transform=transform)
    train_set, val_set = subsets['train'], subsets['test']
    logger.info(f'Train={len(train_set)} Val={len(val_set)}')

    collate_exclude_keys = ['ligand_nbh_list', 'volume', 'area']
    train_iterator = utils_train.inf_iterator(DataLoader(
        train_set,
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=config.train.num_workers,
        follow_batch=FOLLOW_BATCH,
        exclude_keys=collate_exclude_keys,
    ))
    val_loader = DataLoader(
        val_set, config.train.batch_size, shuffle=False,
        follow_batch=FOLLOW_BATCH, exclude_keys=collate_exclude_keys,
    )

    model = SiteVoteNetESP(
        config, protein_atom_feature_dim=protein_featurizer.feature_dim,
    ).to(device)
    logger.info(f'# params: {misc.count_parameters(model) / 1e6:.4f} M')

    optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    start_it = 1
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if 'scheduler' in ckpt and ckpt['scheduler'] is not None:
            scheduler.load_state_dict(ckpt['scheduler'])
        start_it = int(ckpt.get('iteration', 0)) + 1
        logger.info(f'Resume from {args.resume} @ iter={start_it}')

    report_iter = int(getattr(config.train, 'train_report_iter', 50))
    best_rmse = float('inf')

    def train_step(it):
        model.train()
        batch = next(train_iterator).to(device)
        add_batch_global_protein_residue_id(batch)
        protein_noise = torch.randn_like(batch.protein_pos) * config.train.pos_noise_std
        results = model.get_site_loss(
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

        if it % report_iter == 0:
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
            writer.flush()

    @torch.no_grad()
    def validate(it):
        model.eval()
        sum_loss, sum_rmse, n = 0.0, 0.0, 0
        for batch in tqdm(val_loader, desc='val', leave=False):
            batch = batch.to(device)
            add_batch_global_protein_residue_id(batch)
            results = model.get_site_loss(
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

    def save_ckpt(it, tag='last'):
        path = os.path.join(ckpt_dir, f'{tag}.pt')
        torch.save({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler is not None else None,
            'iteration': it,
            'config': config,
            'kind': 'site_votenet_esp',
        }, path)
        return path

    max_iters = int(config.train.max_iters)
    for it in range(start_it, max_iters + 1):
        train_step(it)
        if it % int(config.train.val_freq) == 0:
            rmse = validate(it)
            if rmse < best_rmse:
                best_rmse = rmse
                save_ckpt(it, 'best')
                logger.info(f'  -> new best rmse={best_rmse:.3f} Å')
        if it % int(config.train.save_freq) == 0:
            save_ckpt(it, str(it))

    save_ckpt(max_iters, 'last')
    logger.info('Done.')


if __name__ == '__main__':
    main()
