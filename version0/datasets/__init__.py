import os
import sys

import torch
from torch.utils.data import Subset
from .pl_pair_dataset import PocketLigandPairDataset, PocketLigandPairDataset_ba, PocketLigandPairDataset_volume
from .pdbbind import PDBBindDataset


def get_dataset(config, *args, **kwargs):
    name = config.name
    root = config.path
    if name == 'pl':
        dataset = PocketLigandPairDataset(root, *args, **kwargs)
    elif name == 'pl_ba' or name == 'pl_ba_gaussian' or name == 'pl_ba_abs':
        dataset = PocketLigandPairDataset_ba(root, *args, **kwargs)
    elif name == 'pl_volume':
        dataset = PocketLigandPairDataset_volume(root, *args, **kwargs)
    elif name == 'pdbbind':
        dataset = PDBBindDataset(root, *args, **kwargs)
    elif name == 'apo2mol_pl':
        # Apo2Mol 双口袋适配：见 apo2mol_settings/
        _settings = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'apo2mol_settings')
        if _settings not in sys.path:
            sys.path.insert(0, _settings)
        from apo2mol_pl_dataset import build_apo2mol_subsets
        return build_apo2mol_subsets(config, transform=kwargs.get('transform'))
    else:
        raise NotImplementedError('Unknown dataset: %s' % name)

    if 'split' in config:
        split = torch.load(config.split)
        subsets = {k: Subset(dataset, indices=v) for k, v in split.items()}
        return dataset, subsets
    else:
        return dataset