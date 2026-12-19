"""Attach ProLIF ``interaction_arr`` from offline LMDB onto dataset samples."""

from __future__ import annotations

import os
import pickle
from typing import Optional

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset


class InteractionLMDB:
    """Read-only handle; keys match the bond processed LMDB."""

    def __init__(self, path: str):
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"interaction LMDB not found: {path}")
        self.path = path
        self._env = None

    def _ensure(self):
        if self._env is None:
            self._env = lmdb.open(
                self.path,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                subdir=False,
            )

    def get(self, key: bytes) -> Optional[dict]:
        self._ensure()
        with self._env.begin() as txn:
            raw = txn.get(key)
        if raw is None:
            return None
        return pickle.loads(raw)

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None


class WithInteractionLMDB(Dataset):
    """Wrap a PocketLigandPairDataset (or Subset) and attach interaction tensors.

    On missing / failed cache entries, ``interaction_arr`` is ``None`` and the
    train loss should skip the interaction term for that sample.
    """

    def __init__(self, base: Dataset, interaction_lmdb: str):
        self.base = base
        self.ix_db = InteractionLMDB(interaction_lmdb)

    def __len__(self):
        return len(self.base)

    def _resolve_key(self, idx: int, data) -> bytes:
        from torch.utils.data import Subset

        root = self.base
        real_idx = idx
        while isinstance(root, Subset):
            real_idx = int(root.indices[real_idx])
            root = root.dataset
        if hasattr(root, "keys"):
            if root.db is None and hasattr(root, "_connect_db"):
                root._connect_db()
            if root.keys is not None:
                return root.keys[real_idx]
        sid = getattr(data, "id", real_idx)
        return str(int(sid)).encode()

    def __getitem__(self, idx):
        data = self.base[idx]
        key = self._resolve_key(idx, data)
        rec = self.ix_db.get(key)
        data.interaction_arr = None
        data.interaction_valid = False
        if rec is None or rec.get("error") or rec.get("interaction_arr") is None:
            return data
        arr = rec["interaction_arr"]
        if not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        # shape check vs current atom counts
        n_l = int(data.ligand_pos.size(0))
        n_p = int(data.protein_pos.size(0))
        if arr.shape[0] != n_l or arr.shape[1] != n_p:
            return data
        data.interaction_arr = torch.from_numpy(np.asarray(arr, dtype=np.int8))
        data.interaction_valid = True
        if rec.get("ligand_contact_mask") is not None:
            data.ligand_contact_mask = torch.from_numpy(
                np.asarray(rec["ligand_contact_mask"], dtype=np.bool_)
            )
        return data


def collate_keep_interaction_arrs(batch, follow_batch=None, exclude_keys=None):
    """PyG Batch + ``interaction_arrs`` list (dense tensors, may be None)."""
    from torch_geometric.data import Batch

    exclude_keys = list(exclude_keys or [])
    for k in ("interaction_arr", "ligand_contact_mask", "interaction_valid"):
        if k not in exclude_keys:
            exclude_keys.append(k)

    ix_list = [getattr(d, "interaction_arr", None) for d in batch]
    valid = [bool(getattr(d, "interaction_valid", False)) for d in batch]
    # strip before collate（变长 / 非张量字段不能进 Batch.from_data_list）
    for d in batch:
        if hasattr(d, "interaction_arr"):
            d.interaction_arr = None
        if hasattr(d, "interaction_valid"):
            delattr(d, "interaction_valid")
        if hasattr(d, "ligand_contact_mask"):
            delattr(d, "ligand_contact_mask")

    out = Batch.from_data_list(batch, follow_batch=follow_batch, exclude_keys=exclude_keys)
    out.interaction_arrs = ix_list
    out.interaction_valid = torch.tensor(valid, dtype=torch.bool)
    return out
