import copy
import warnings

import numpy as np
import torch
from torch_geometric.data import Data, Batch

from utils.warmup import GradualWarmupScheduler


# customize exp lr scheduler with min lr
class ExponentialLR_with_minLr(torch.optim.lr_scheduler.ExponentialLR):
    def __init__(self, optimizer, gamma, min_lr=1e-4, last_epoch=-1, verbose=False):
        self.gamma = gamma
        self.min_lr = min_lr
        super(ExponentialLR_with_minLr, self).__init__(optimizer, gamma, last_epoch, verbose)

    def get_lr(self):
        if not self._get_lr_called_within_step:
            warnings.warn("To get the last learning rate computed by the scheduler, "
                          "please use `get_last_lr()`.", UserWarning)

        if self.last_epoch == 0:
            return self.base_lrs
        return [max(group['lr'] * self.gamma, self.min_lr)
                for group in self.optimizer.param_groups]

    def _get_closed_form_lr(self):
        return [max(base_lr * self.gamma ** self.last_epoch, self.min_lr)
                for base_lr in self.base_lrs]


def repeat_data(data: Data, num_repeat) -> Batch:
    datas = [copy.deepcopy(data) for i in range(num_repeat)]
    return Batch.from_data_list(datas)


def repeat_batch(batch: Batch, num_repeat) -> Batch:
    datas = batch.to_data_list()
    new_data = []
    for i in range(num_repeat):
        new_data += copy.deepcopy(datas)
    return Batch.from_data_list(new_data)


def inf_iterator(iterable):
    iterator = iterable.__iter__()
    while True:
        try:
            yield iterator.__next__()
        except StopIteration:
            iterator = iterable.__iter__()


# 相互作用分支参数名片段（DDP 的 module. 前缀可忽略）
INTERACTION_PARAM_TOKENS = (
    'atom_pair_pp_gnn',
    'res_pair_pp_gnn',
    'atom_interaction_hgnn',
    'res_interaction_hgnn',
    'residue_sag_pool',
    'interaction_mp',
    'atom_interaction_gnn',
    'res_interaction_gnn',
    'pair_message_gnn',
    'interaction_gnn',
    'pair_probe',
    'interaction_scdr',
    'interaction_logits_head',
)


def is_interaction_param_name(name: str) -> bool:
    name = name.replace('module.', '', 1)
    return any(tok in name for tok in INTERACTION_PARAM_TOKENS)


def split_backbone_interaction_params(model):
    """把模型参数拆成主干 / 相互作用两支。"""
    backbone, interaction = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_interaction_param_name(name):
            interaction.append(p)
        else:
            backbone.append(p)
    return backbone, interaction


def set_interaction_requires_grad(model, enabled: bool):
    """冻结/解冻相互作用参数。"""
    for name, p in model.named_parameters():
        if is_interaction_param_name(name):
            p.requires_grad = bool(enabled)


def set_interaction_forward_enabled(model, enabled: bool):
    """开关前向中的相互作用（跳过 update_pocket_ligand_features）。"""
    m = model.module if hasattr(model, 'module') else model
    if hasattr(m, 'use_interaction_mp'):
        m.use_interaction_mp = bool(enabled)


def get_optimizer(cfg, model, interaction_lr_scale=1.0):
    """Adam；interaction_lr_scale<1 时给相互作用分支更小 lr。"""
    if cfg.type != 'adam':
        raise NotImplementedError('Optimizer not supported: %s' % cfg.type)

    base_lr = float(cfg.lr)
    scale = float(interaction_lr_scale)
    backbone, interaction = split_backbone_interaction_params(model)

    if scale != 1.0 and len(interaction) > 0:
        param_groups = [
            {'params': backbone, 'lr': base_lr, 'name': 'backbone'},
            {'params': interaction, 'lr': base_lr * scale, 'name': 'interaction'},
        ]
        return torch.optim.Adam(
            param_groups,
            weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2),
        )

    return torch.optim.Adam(
        model.parameters(),
        lr=base_lr,
        weight_decay=cfg.weight_decay,
        betas=(cfg.beta1, cfg.beta2),
    )


def get_scheduler(cfg, optimizer):
    if cfg.type == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=cfg.factor,
            patience=cfg.patience,
            min_lr=cfg.min_lr
        )
    elif cfg.type == 'warmup_plateau':
        return GradualWarmupScheduler(
            optimizer,
            multiplier=cfg.multiplier,
            total_epoch=cfg.total_epoch,
            after_scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                factor=cfg.factor,
                patience=cfg.patience,
                min_lr=cfg.min_lr
            )
        )
    elif cfg.type == 'expmin':
        return ExponentialLR_with_minLr(
            optimizer,
            gamma=cfg.factor,
            min_lr=cfg.min_lr,
        )
    elif cfg.type == 'expmin_milestone':
        gamma = np.exp(np.log(cfg.factor) / cfg.milestone)
        return ExponentialLR_with_minLr(
            optimizer,
            gamma=gamma,
            min_lr=cfg.min_lr,
        )
    else:
        raise NotImplementedError('Scheduler not supported: %s' % cfg.type)
