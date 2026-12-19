"""
安全版 edge 分子重建（不修改 sample_utils.py）。

相对 reconstruct_from_generated_with_edges：
- fix_aromatic(strict=True) 的子集/动作穷举加硬上限，避免坏分子组合爆炸假死
- 可选跳过 strict 修复，直接判定失败

用法：
  from utils.sample_utils_safe_recon import reconstruct_from_generated_with_edges_safe
"""

from __future__ import annotations

import copy
import itertools
from rdkit import RDLogger
from rdkit.Chem import AllChem as Chem
from rdkit import Geometry

from utils.sample_utils import (
    MolReconsError,
    fix_valence,
    get_all_subsets,
    get_ring_sys,
)
from utils.predict_bonds import predict_bonds
from utils import sample_utils as _su


# 穷举上限：超过则放弃修复（返回 fixed=False）
DEFAULT_MAX_STRICT_ATOMS = 8          # strict 模式下参与子集枚举的 N/S 原子数
DEFAULT_MAX_PERMUTATIONS = 256        # 最多尝试多少组 perm
DEFAULT_MAX_ACTIONS_PER_PERM = 64     # 每组 perm 最多尝试多少种 (H/charge) 动作


def fix_aromatic_capped(
    mol,
    strict: bool = False,
    max_strict_atoms: int = DEFAULT_MAX_STRICT_ATOMS,
    max_permutations: int = DEFAULT_MAX_PERMUTATIONS,
    max_actions_per_perm: int = DEFAULT_MAX_ACTIONS_PER_PERM,
):
    """与 sample_utils.fix_aromatic 相同逻辑，但对穷举次数加帽。"""
    mol_orig = mol
    atomatic_list = [a.GetIdx() for a in mol.GetAromaticAtoms()]
    N_ring_list = []
    S_ring_list = []
    for ring_sys in get_ring_sys(mol):
        if set(ring_sys).intersection(set(atomatic_list)):
            idx_N = [atom for atom in ring_sys if mol.GetAtomWithIdx(atom).GetSymbol() == 'N']
            if len(idx_N) > 0:
                idx_N.append(-1)
                N_ring_list.append(idx_N)
            idx_S = [atom for atom in ring_sys if mol.GetAtomWithIdx(atom).GetSymbol() == 'S']
            if len(idx_S) > 0:
                idx_S.append(-1)
                S_ring_list.append(idx_S)

    fixed = False
    n_tried = 0

    if strict:
        S_atoms = [s for ring in S_ring_list for s in ring if s != -1]
        if len(S_atoms) > max_strict_atoms:
            return mol_orig, False
        permutation = get_all_subsets(S_atoms)
    else:
        permutation = list(itertools.product(*S_ring_list)) if S_ring_list else [()]

    for perm in permutation:
        if n_tried >= max_permutations:
            break
        mol = copy.deepcopy(mol_orig)
        perm = [x for x in perm if x != -1]
        for idx in perm:
            mol.GetAtomWithIdx(idx).SetFormalCharge(1)
        n_tried += 1
        try:
            if strict:
                mol, fixed = fix_valence(mol)
            Chem.SanitizeMol(mol)
            fixed = True
            break
        except Exception:
            continue

    if not fixed:
        n_tried = 0
        if strict:
            N_atoms = [s for ring in N_ring_list for s in ring if s != -1]
            if len(N_atoms) > max_strict_atoms:
                return mol_orig, False
            permutation = get_all_subsets(N_atoms)
        else:
            permutation = list(itertools.product(*N_ring_list)) if N_ring_list else [()]

        for perm in permutation:
            if n_tried >= max_permutations:
                break
            perm = [x for x in perm if x != -1]
            actions = itertools.product([0, 1], repeat=len(perm))
            n_action = 0
            for action in actions:
                if n_action >= max_actions_per_perm:
                    break
                mol = copy.deepcopy(mol_orig)
                for idx, act_atom in zip(perm, action):
                    if act_atom == 0:
                        mol.GetAtomWithIdx(idx).SetNumExplicitHs(1)
                    else:
                        mol.GetAtomWithIdx(idx).SetFormalCharge(1)
                n_action += 1
                n_tried += 1
                try:
                    if strict:
                        mol, fixed = fix_valence(mol)
                    Chem.SanitizeMol(mol)
                    fixed = True
                    break
                except Exception:
                    continue
            if fixed:
                break

    return mol, fixed


def reconstruct_from_generated_with_edges_safe(
    mol_info,
    add_edge: str = 'predicted',
    check_validity: bool = True,
    max_strict_atoms: int = DEFAULT_MAX_STRICT_ATOMS,
    max_permutations: int = DEFAULT_MAX_PERMUTATIONS,
    max_actions_per_perm: int = DEFAULT_MAX_ACTIONS_PER_PERM,
    skip_strict_aromatic_fix: bool = False,
):
    """
    安全版 reconstruct_from_generated_with_edges。
    skip_strict_aromatic_fix=True：跳过 fix_aromatic(strict=True)，直接失败（更快）。
    """
    atomic_nums = mol_info['element']
    xyz = mol_info['atom_pos'].tolist()
    if add_edge == 'predicted':
        if 'bond_index' in mol_info and mol_info['bond_index'] is not None:
            bond_index = mol_info['bond_index'].tolist()
            bond_type = mol_info['bond_type'].tolist()
        else:
            raise ValueError(
                f'No bond information is provided while add_edge_mode is set to `{add_edge}`'
            )
    elif add_edge == 'openbabel':
        try:
            return _su.reconstruct_from_generated(mol_info)
        except Exception:
            raise MolReconsError('Openbabel failed to reconstruct the molecule')
    elif add_edge == 'distance':
        import numpy as np
        bond_index, bond_type = predict_bonds(atomic_nums, np.array(xyz))
    else:
        raise ValueError(f'Invalid add_edge_mode: {add_edge}')

    n_atoms = len(atomic_nums)
    rd_mol = Chem.RWMol()
    rd_conf = Chem.Conformer(n_atoms)

    for i, atom in enumerate(atomic_nums):
        rd_atom = Chem.Atom(atom)
        rd_mol.AddAtom(rd_atom)
        rd_coords = Geometry.Point3D(*xyz[i])
        rd_conf.SetAtomPosition(i, rd_coords)
    rd_mol.AddConformer(rd_conf)

    for i, type_this in enumerate(bond_type):
        node_i, node_j = bond_index[0][i], bond_index[1][i]
        if node_i < node_j:
            if type_this == 1:
                rd_mol.AddBond(node_i, node_j, Chem.BondType.SINGLE)
            elif type_this == 2:
                rd_mol.AddBond(node_i, node_j, Chem.BondType.DOUBLE)
            elif type_this == 3:
                rd_mol.AddBond(node_i, node_j, Chem.BondType.TRIPLE)
            elif type_this == 4:
                rd_mol.AddBond(node_i, node_j, Chem.BondType.AROMATIC)
            else:
                raise Exception('unknown bond order {}'.format(type_this))

    mol = rd_mol.GetMol()
    if check_validity:
        logger = RDLogger.logger()
        logger.setLevel(RDLogger.CRITICAL)
        try:
            Chem.SanitizeMol(mol)
            fixed = True
        except Exception:
            fixed = False

        if not fixed:
            try:
                Chem.Kekulize(copy.deepcopy(mol))
            except Chem.rdchem.KekulizeException as e:
                err = e
                if 'Unkekulized' in err.args[0]:
                    mol, fixed = fix_aromatic_capped(
                        mol,
                        strict=False,
                        max_strict_atoms=max_strict_atoms,
                        max_permutations=max_permutations,
                        max_actions_per_perm=max_actions_per_perm,
                    )

        if not fixed:
            mol, fixed = fix_valence(mol)

        if not fixed:
            if skip_strict_aromatic_fix:
                raise MolReconsError()
            mol, fixed = fix_aromatic_capped(
                mol,
                strict=True,
                max_strict_atoms=max_strict_atoms,
                max_permutations=max_permutations,
                max_actions_per_perm=max_actions_per_perm,
            )

        try:
            Chem.SanitizeMol(mol)
        except Exception:
            raise MolReconsError()

    return mol
