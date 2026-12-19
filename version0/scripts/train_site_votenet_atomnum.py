#!/usr/bin/env python
"""
SiteVoteNetESP + 原子数联合训练（独立新脚本，不改 train_site_votenet.py）。

用法见 configs/training_site_votenet_atomnum.yml 头部注释。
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
from models.site_votenet_esp_atomnum import SiteVoteNetESPAtomNum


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
                out.append(str(x))
        return out
    if isinstance(fn, (bytes, bytearray)):
        return [fn.decode()]
    if isinstance(fn, str):
        return [fn] * int(batch.num_graphs)
    try:
        return list(fn)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--config', type=str,
        default='./configs/training_site_votenet_atomnum.yml',
    )
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--logdir', type=str, default='./logs_paflow')
    parser.add_argument('--tag', type=str, default='site_votenet_atomnum')
    parser.add_argument('--resume', type=str, default=None,
                        help='续训本模型 ckpt（含 atom_num_mlp）')
    parser.add_argument(
        '--pretrained', type=str, default=None,
        help='加载原 SiteVoteNetESP ckpt（不含 atom_num_mlp）',
    )
    parser.add_argument(
        '--freeze_backbone', action='store_true',
        help='只训练 atom_num_mlp',
    )
    parser.add_argument(
        '--finetune_lr', type=float, default=None,
        help='覆盖 config 学习率（端到端微调常用 1e-4）',
    )
    args = parser.parse_args()

    config = misc.load_config(args.config)
    misc.seed_all(config.train.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    log_dir = misc.get_new_log_dir(
        args.logdir, prefix='training_site_votenet_atomnum', tag=args.tag,
    )
    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = misc.get_logger('train', log_dir)
    writer = torch.utils.tensorboard.SummaryWriter(log_dir)
    logger.info(args)
    logger.info(config)
    shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
    for rel in (
        'models/site_votenet_esp.py',
        'models/site_votenet_esp_atomnum.py',
        'scripts/train_site_votenet_atomnum.py',
    ):
        src = os.path.join(ROOT, rel)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(log_dir, os.path.basename(src)))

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

    model = SiteVoteNetESPAtomNum(
        config, protein_atom_feature_dim=protein_featurizer.feature_dim,
    ).to(device)

    start_it = 1
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        state = ckpt['model']
        if any(k.startswith('module.') for k in state):
            state = {k.replace('module.', '', 1): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        start_it = int(ckpt.get('iteration', 0)) + 1
        logger.info(f'Resume from {args.resume} @ iter={start_it}')
    elif args.pretrained is not None:
        incompatible = model.load_pretrained_site_ckpt(
            args.pretrained, map_location=device,
        )
        logger.info(f'Loaded pretrained site ckpt: {args.pretrained}')
        logger.info(f'  missing_keys sample: {list(incompatible.missing_keys)[:12]}')
        logger.info(f'  unexpected_keys sample: {list(incompatible.unexpected_keys)[:12]}')

    if args.freeze_backbone:
        model.freeze_backbone()
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f'Freeze backbone ON | trainable params: {n_train}')
    else:
        model.unfreeze_all()

    logger.info(f'# params: {misc.count_parameters(model) / 1e6:.4f} M')

    if args.finetune_lr is not None:
        config.train.optimizer.lr = float(args.finetune_lr)
        logger.info(f'Override lr -> {config.train.optimizer.lr}')

    trainable = [p for p in model.parameters() if p.requires_grad]
    # freeze 时只优化 trainable，避免把冻住的参数塞进 Adam state
    if args.freeze_backbone:
        opt_cfg = config.train.optimizer
        optimizer = torch.optim.Adam(
            trainable,
            lr=float(opt_cfg.lr),
            weight_decay=float(opt_cfg.weight_decay),
            betas=(float(opt_cfg.beta1), float(opt_cfg.beta2)),
        )
    else:
        optimizer = utils_train.get_optimizer(config.train.optimizer, model)
    scheduler = utils_train.get_scheduler(config.train.scheduler, optimizer)

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        if 'optimizer' in ckpt and ckpt['optimizer'] is not None and not args.freeze_backbone:
            try:
                optimizer.load_state_dict(ckpt['optimizer'])
            except Exception as e:
                logger.warning(f'Skip optimizer resume: {e}')
        if 'scheduler' in ckpt and ckpt['scheduler'] is not None:
            try:
                scheduler.load_state_dict(ckpt['scheduler'])
            except Exception as e:
                logger.warning(f'Skip scheduler resume: {e}')

    report_iter = int(getattr(config.train, 'train_report_iter', 50))
    best_metric_name = str(getattr(config.train, 'best_metric', 'atom_num_mae'))
    best_score = float('inf')

    def _forward_loss(batch, noise=True):
        add_batch_global_protein_residue_id(batch)
        protein_pos = batch.protein_pos
        if noise:
            protein_pos = protein_pos + torch.randn_like(protein_pos) * config.train.pos_noise_std
        return model.get_site_loss(
            protein_pos=protein_pos,
            protein_v=batch.protein_atom_feature.float(),
            batch_protein=batch.protein_element_batch,
            ligand_pos=batch.ligand_pos,
            batch_ligand=batch.ligand_element_batch,
            protein_residue_id_global=getattr(batch, 'protein_residue_id_global', None),
            protein_atom_name=getattr(batch, 'protein_atom_name', None),
            protein_filenames=_batch_protein_filenames(batch),
            esp_cache=esp_cache,
            ligand_atomic_nums=getattr(batch, 'ligand_element', None),
        )

    def train_step(it):
        model.train()
        batch = next(train_iterator).to(device)
        results = _forward_loss(batch, noise=True)
        loss = results['loss']
        optimizer.zero_grad()
        loss.backward()
        grad = clip_grad_norm_(trainable, config.train.max_grad_norm)
        optimizer.step()

        if it % report_iter == 0:
            logger.info(
                '[Train] Iter %d | loss %.4f | site %.4f | atom %.4f | '
                'rmse %.3f Å | atom_mae %.2f | lr %.3g | grad %.3f' % (
                    it, float(loss),
                    float(results['loss_site_center']),
                    float(results['loss_atom_num']),
                    float(results['site_center_rmse']),
                    float(results['atom_num_mae']),
                    optimizer.param_groups[0]['lr'],
                    float(grad),
                )
            )
            for k, v in results.items():
                if torch.is_tensor(v) and v.numel() == 1:
                    writer.add_scalar(f'train/{k}', v, it)
            writer.add_scalar('train/grad', grad, it)
            writer.flush()

    @torch.no_grad()
    def validate(it):
        model.eval()
        sum_loss = sum_rmse = sum_atom_mae = 0.0
        n = 0
        for batch in tqdm(val_loader, desc='val', leave=False):
            batch = batch.to(device)
            results = _forward_loss(batch, noise=False)
            bs = batch.num_graphs
            sum_loss += float(results['loss']) * bs
            sum_rmse += float(results['site_center_rmse']) * bs
            sum_atom_mae += float(results['atom_num_mae']) * bs
            n += bs
        avg_loss = sum_loss / max(n, 1)
        avg_rmse = sum_rmse / max(n, 1)
        avg_atom_mae = sum_atom_mae / max(n, 1)
        logger.info(
            '[Val] Iter %d | loss %.4f | site_rmse %.3f Å | atom_mae %.2f' % (
                it, avg_loss, avg_rmse, avg_atom_mae,
            )
        )
        writer.add_scalar('val/loss', avg_loss, it)
        writer.add_scalar('val/site_rmse', avg_rmse, it)
        writer.add_scalar('val/atom_num_mae', avg_atom_mae, it)
        writer.flush()

        metric = avg_atom_mae if best_metric_name == 'atom_num_mae' else avg_rmse
        if hasattr(scheduler, 'step'):
            try:
                scheduler.step(metric)
            except TypeError:
                scheduler.step()
        return {
            'loss': avg_loss,
            'site_rmse': avg_rmse,
            'atom_num_mae': avg_atom_mae,
            'metric': metric,
        }

    def save_ckpt(it, tag='last'):
        path = os.path.join(ckpt_dir, f'{tag}.pt')
        torch.save({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler is not None else None,
            'iteration': it,
            'config': config,
            'kind': 'site_votenet_esp_atomnum',
            'freeze_backbone': bool(args.freeze_backbone),
        }, path)
        return path

    max_iters = int(config.train.max_iters)
    for it in range(start_it, max_iters + 1):
        train_step(it)
        if it % int(config.train.val_freq) == 0:
            stats = validate(it)
            if stats['metric'] < best_score:
                best_score = stats['metric']
                save_ckpt(it, 'best')
                logger.info(
                    f'  -> new best {best_metric_name}={best_score:.4f} '
                    f'(site_rmse={stats["site_rmse"]:.3f}, '
                    f'atom_mae={stats["atom_num_mae"]:.2f})'
                )
        if it % int(config.train.save_freq) == 0:
            save_ckpt(it, str(it))

    save_ckpt(max_iters, 'last')
    logger.info('Done.')


if __name__ == '__main__':
    main()
