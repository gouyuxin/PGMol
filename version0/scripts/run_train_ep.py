#!/usr/bin/env python
"""
训练入口：注册 guide_bond_ep，不改动 train_vpflow_guide_ba_ddp.py。

用法：
  python scripts/run_train_ep.py \\
    --config configs/training_guide_bond_ep.yml \\
    --model_variant guide_bond_ep
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch

import scripts.train_vpflow_guide_ba_ddp as train

VARIANT = 'guide_bond_ep'
MODULE = 'models.molopt_score_model_guide_bond_ep'

# 必须在模块顶层注入，spawn 子进程重载本文件时仍会执行
train.MODEL_VARIANTS[VARIANT] = MODULE


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn')
    os.environ['MASTER_ADDR'] = 'localhost'

    port = 12355
    while not train.is_port_available(port) and port < 13000:
        port += 1
    if port >= 13000:
        raise ValueError('Could not find an available port between 12355 and 13000')
    os.environ['MASTER_PORT'] = str(port)

    if '--model_variant' not in sys.argv:
        sys.argv.extend(['--model_variant', VARIANT])
    if '--config' not in sys.argv:
        sys.argv.extend(['--config', './configs/training_guide_bond_ep.yml'])

    num_gpus = torch.cuda.device_count()
    print('num_gpus:', num_gpus, '| variant:', VARIANT)
    torch.multiprocessing.spawn(train.main, args=(num_gpus,), nprocs=num_gpus, join=True)
