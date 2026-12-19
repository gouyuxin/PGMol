"""FLOWR2 adapter for FLOWR.root ``repair_valence``.

FLOWR2 采样只产出离散原子/键类标；本模块用**最后一步网络 logits**（或硬 one-hot 兜底）
组成 FLOWR.root 所需的 ``atom_probs / bond_probs / charge_probs``，在 PAFlow 重建失败时
做价键约束再解码。

FLOWR2 没有电荷头：``charge_probs`` 固定为中性 one-hot（不可靠电荷编辑），与
``MolBuilder`` 在缺 charge 时跳过不同——这里仍允许搜键阶与原子类型。
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import numpy as np
import torch
from rdkit import Chem

import utils.data as utils_data
import utils.transforms as trans
from utils.flowr_valence import (
    DEFAULT_MAX_EDITS,
    DEFAULT_MAX_STATES,
    DEFAULT_TOP_K,
    RepairOutcome,
    repair_valence,
)
from utils import reconstruct as ligan_reconstruct
from utils.sample_utils import (
    MolReconsError,
    decode_data_discrete_ligand,
)
from utils.sample_utils_safe_recon import (
    DEFAULT_MAX_ACTIONS_PER_PERM,
    DEFAULT_MAX_PERMUTATIONS,
    DEFAULT_MAX_STRICT_ATOMS,
    reconstruct_from_generated_with_edges_safe,
)

logger = logging.getLogger(__name__)

# Periodic-table symbols for add_aromatic / basic / full class indices.
_PT = Chem.GetPeriodicTable()
_NUM_BOND_CLASSES = len(utils_data.BOND_TYPES)  # 0..4 = none/single/double/triple/aromatic


def atom_tokens_for_mode(ligand_atom_mode: str = "add_aromatic") -> list[str]:
    """Class index → element symbol（价键表只认符号，不认芳香性 flag）。"""
    if ligand_atom_mode == "add_aromatic":
        mapping = trans.MAP_INDEX_TO_ATOM_TYPE_AROMATIC
        n = len(mapping)
        tokens = []
        for i in range(n):
            z = mapping[i][0]
            tokens.append(_PT.GetElementSymbol(int(z)))
        return tokens
    if ligand_atom_mode == "basic":
        mapping = trans.MAP_INDEX_TO_ATOM_TYPE_ONLY
        return [_PT.GetElementSymbol(int(mapping[i])) for i in range(len(mapping))]
    if ligand_atom_mode == "full":
        mapping = trans.MAP_INDEX_TO_ATOM_TYPE_FULL
        return [_PT.GetElementSymbol(int(mapping[i][0])) for i in range(len(mapping))]
    raise ValueError(ligand_atom_mode)


def halfedge_logits_to_bond_adj(
    edge_index: torch.Tensor | np.ndarray,
    edge_logits: torch.Tensor | np.ndarray,
    n_atoms: int,
    num_bond_classes: int = _NUM_BOND_CLASSES,
) -> np.ndarray:
    """``[E, K]`` half-edge logits + ``edge_index [2, E]`` → symmetric ``[N, N, K]``.

    双向边取平均；对角强制为 no-bond one-hot（class 0）。
    """
    if torch.is_tensor(edge_index):
        edge_index = edge_index.detach().cpu().numpy()
    if torch.is_tensor(edge_logits):
        edge_logits = edge_logits.detach().cpu().numpy()
    edge_logits = np.asarray(edge_logits, dtype=np.float64)
    if edge_logits.ndim == 1:
        # hard class → one-hot
        oh = np.zeros((edge_logits.shape[0], num_bond_classes), dtype=np.float64)
        cls = edge_logits.astype(np.int64)
        cls = np.clip(cls, 0, num_bond_classes - 1)
        oh[np.arange(len(cls)), cls] = 1.0
        edge_logits = oh

    adj = np.zeros((n_atoms, n_atoms, num_bond_classes), dtype=np.float64)
    counts = np.zeros((n_atoms, n_atoms), dtype=np.float64)
    src, dst = edge_index[0].astype(np.int64), edge_index[1].astype(np.int64)
    for e, (i, j) in enumerate(zip(src, dst)):
        if i == j:
            continue
        adj[i, j] += edge_logits[e]
        counts[i, j] += 1.0
    mask = counts > 0
    adj[mask] = adj[mask] / counts[mask, None]

    # symmetrise
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            if counts[i, j] == 0 and counts[j, i] == 0:
                continue
            if counts[i, j] == 0:
                adj[i, j] = adj[j, i]
            elif counts[j, i] == 0:
                adj[j, i] = adj[i, j]
            else:
                avg = 0.5 * (adj[i, j] + adj[j, i])
                adj[i, j] = avg
                adj[j, i] = avg

    # diagonal = no bond
    for i in range(n_atoms):
        adj[i, i] = 0.0
        adj[i, i, 0] = 1.0
    return adj


def _as_atom_logits(
    atom_logits: torch.Tensor | np.ndarray | None,
    atom_classes: torch.Tensor | np.ndarray,
    num_atom_classes: int,
) -> np.ndarray:
    if atom_logits is not None:
        arr = (
            atom_logits.detach().cpu().numpy()
            if torch.is_tensor(atom_logits)
            else np.asarray(atom_logits, dtype=np.float64)
        )
        if arr.ndim == 2:
            return arr.astype(np.float64)
    cls = (
        atom_classes.detach().cpu().numpy()
        if torch.is_tensor(atom_classes)
        else np.asarray(atom_classes)
    ).astype(np.int64).reshape(-1)
    oh = np.zeros((len(cls), num_atom_classes), dtype=np.float64)
    oh[np.arange(len(cls)), np.clip(cls, 0, num_atom_classes - 1)] = 1.0
    return oh


def outcome_to_mol_info(
    outcome: RepairOutcome,
    atom_pos,
    ligand_atom_mode: str = "add_aromatic",
    num_bond_classes: int = _NUM_BOND_CLASSES,
) -> dict:
    """把 ``RepairOutcome`` 转成 ``reconstruct_from_generated_with_edges`` 用的 mol_info。"""
    atom_classes = torch.as_tensor(outcome.atom_classes, dtype=torch.long)
    element = trans.get_atomic_number_from_index(atom_classes, mode=ligand_atom_mode)
    bonds = outcome.bond_list()  # [n_bonds, 3] lower-tri (i, j, class)
    if bonds.size == 0:
        bond_index, bond_type = None, None
    else:
        # keep only real bonds (class > 0)
        real = bonds[bonds[:, 2] > 0]
        if real.size == 0:
            bond_index, bond_type = None, None
        else:
            # undirected list → reconstruct expects each undirected once with type 1..4
            bond_index = torch.tensor(
                [real[:, 0].tolist(), real[:, 1].tolist()], dtype=torch.long
            )
            bond_type = torch.tensor(real[:, 2].tolist(), dtype=torch.long)
    return {
        "element": element,
        "atom_pos": atom_pos,
        "bond_type": bond_type,
        "bond_index": bond_index,
        "atom_classes": atom_classes,
        "formal_charges": outcome.charge_classes,  # all 0 under FLOWR2 dummy head
    }


def repair_from_logits(
    atom_logits,
    edge_logits,
    edge_index,
    atom_classes,
    n_atoms: int,
    ligand_atom_mode: str = "add_aromatic",
    max_edits: int = DEFAULT_MAX_EDITS,
    top_k: int = DEFAULT_TOP_K,
    max_states: int = DEFAULT_MAX_STATES,
    allow_bond_deletion: bool = False,
) -> RepairOutcome:
    """对单个分子跑 FLOWR.root ``repair_valence``。"""
    atom_tokens = atom_tokens_for_mode(ligand_atom_mode)
    atom_probs = _as_atom_logits(atom_logits, atom_classes, len(atom_tokens))
    bond_probs = halfedge_logits_to_bond_adj(
        edge_index, edge_logits, n_atoms, num_bond_classes=_NUM_BOND_CLASSES
    )
    # FLOWR2 无电荷头：仅中性；不可搜电荷（与「只用模型分布」一致）
    charge_probs = np.ones((n_atoms, 1), dtype=np.float64)
    charge_values: Sequence[Any] = [0]

    return repair_valence(
        atom_probs=atom_probs,
        charge_probs=charge_probs,
        bond_probs=bond_probs,
        atom_tokens=atom_tokens,
        charge_values=charge_values,
        max_edits=max_edits,
        top_k=top_k,
        max_states=max_states,
        allow_bond_deletion=allow_bond_deletion,
    )


def _smiles_complete(mol) -> tuple[bool, str]:
    if mol is None:
        return False, ""
    try:
        smiles = Chem.MolToSmiles(mol)
    except Exception:
        return False, ""
    return bool(smiles) and ("." not in smiles), smiles or ""


def _try_paflow_openbabel_reconstruct(
    pred_info, ligand_atom_mode: str = "add_aromatic"
) -> Optional[Chem.Mol]:
    """与 PAFlow / PhoreGen 相同：``utils.reconstruct.reconstruct_from_generated``。

    输入为坐标 + 原子序数 + 芳香性（不用预测边）。
    """
    v_cls = pred_info[0]
    if torch.is_tensor(v_cls):
        if v_cls.dim() > 1:
            v_cls = v_cls.argmax(dim=-1)
        v_cls = v_cls.detach().cpu()
    p_pos = pred_info[1]
    if torch.is_tensor(p_pos):
        p_pos = p_pos.detach().cpu().numpy()
    pred_atom_type = trans.get_atomic_number_from_index(v_cls, mode=ligand_atom_mode)
    pred_aromatic = None
    if ligand_atom_mode in ("add_aromatic", "full"):
        pred_aromatic = trans.is_aromatic_from_index(v_cls, mode=ligand_atom_mode)
    try:
        return ligan_reconstruct.reconstruct_from_generated(
            p_pos, pred_atom_type, pred_aromatic
        )
    except Exception as e:
        logger.debug("PAFlow reconstruct_from_generated failed: %s", e)
        return None


def reconstruct_with_valence_repair(
    pred_info,
    edge_index,
    atom_logits=None,
    edge_logits=None,
    ligand_atom_mode: str = "add_aromatic",
    num_bond_classes: int = _NUM_BOND_CLASSES,
    enable_repair: bool = True,
    enable_openbabel_fallback: bool = True,
    max_edits: int = DEFAULT_MAX_EDITS,
    top_k: int = DEFAULT_TOP_K,
    max_states: int = DEFAULT_MAX_STATES,
    allow_bond_deletion: bool = False,
    # PAFlow_bond9 sample_utils_safe_recon caps (avoid fix_aromatic combinatorial hang)
    max_strict_atoms: int = DEFAULT_MAX_STRICT_ATOMS,
    max_permutations: int = DEFAULT_MAX_PERMUTATIONS,
    max_actions_per_perm: int = DEFAULT_MAX_ACTIONS_PER_PERM,
    skip_strict_aromatic_fix: bool = False,
) -> tuple[Optional[Chem.Mol], Optional[RepairOutcome], str]:
    """三道重建（对齐 PAFlow bond + PhoreGen plus2 + FLOWR.root repair）：

    1. ``reconstruct_from_generated_with_edges_safe``（预测键，穷举加帽）；成功且 SMILES 无 ``.`` 则返回
    2. FLOWR.root ``valence_repair`` 后再 safe with_edges（仅当第 1 步失败/不连通）
    3. PAFlow ``utils.reconstruct.reconstruct_from_generated``（坐标连键，不用预测边）

    Returns
    -------
    mol, outcome, path
        ``path`` ∈ ``{'predicted', 'valence_repair', 'openbabel', 'failed'}``。
    """
    safe_kw = dict(
        max_strict_atoms=max_strict_atoms,
        max_permutations=max_permutations,
        max_actions_per_perm=max_actions_per_perm,
        skip_strict_aromatic_fix=skip_strict_aromatic_fix,
    )
    mol_info = decode_data_discrete_ligand(
        pred_info=pred_info,
        edge_index=edge_index,
        include_bond=True,
        ligand_atom_mode=ligand_atom_mode,
        num_bond_classes=num_bond_classes,
    )

    try:
        mol = reconstruct_from_generated_with_edges_safe(
            mol_info, add_edge="predicted", **safe_kw
        )
        ok, _ = _smiles_complete(mol)
        if ok:
            return mol, None, "predicted"
        # 建出来但是片段（含 '.'）→ 继续 repair / OpenBabel
    except MolReconsError:
        pass
    except Exception as e:
        logger.debug("PAFlow with_edges reconstruct failed: %s", e)

    outcome = None
    if enable_repair:
        atom_classes = pred_info[0]
        if torch.is_tensor(atom_classes) and atom_classes.dim() > 1:
            atom_classes = atom_classes.argmax(dim=-1)
        n_atoms = int(
            atom_classes.shape[0]
            if hasattr(atom_classes, "shape")
            else len(atom_classes)
        )
        if edge_logits is None:
            edge_logits = pred_info[2]
        if atom_logits is None:
            atom_logits = pred_info[0]

        outcome = repair_from_logits(
            atom_logits=atom_logits,
            edge_logits=edge_logits,
            edge_index=edge_index,
            atom_classes=atom_classes,
            n_atoms=n_atoms,
            ligand_atom_mode=ligand_atom_mode,
            max_edits=max_edits,
            top_k=top_k,
            max_states=max_states,
            allow_bond_deletion=allow_bond_deletion,
        )
        if outcome.repaired:
            mol_info2 = outcome_to_mol_info(
                outcome,
                atom_pos=pred_info[1],
                ligand_atom_mode=ligand_atom_mode,
                num_bond_classes=num_bond_classes,
            )
            try:
                mol = reconstruct_from_generated_with_edges_safe(
                    mol_info2, add_edge="predicted", **safe_kw
                )
                ok, _ = _smiles_complete(mol)
                if ok:
                    return mol, outcome, "valence_repair"
            except Exception as e:
                logger.debug("reconstruct after valence_repair failed: %s", e)

    if enable_openbabel_fallback:
        # 与 PAFlow sample / PhoreGen plus2 相同入口
        mol = _try_paflow_openbabel_reconstruct(pred_info, ligand_atom_mode)
        ok, _ = _smiles_complete(mol)
        if ok:
            return mol, outcome, "openbabel"
        # OpenBabel 也只得到片段 → 仍返回 None（与 PhoreGen plus2 一致）

    return None, outcome, "failed"
