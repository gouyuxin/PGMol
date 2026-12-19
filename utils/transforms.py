"""
根据 diffgui 进行修改
"""

import torch
import torch.nn.functional as F
import numpy as np

from datasets.pl_data import ProteinLigandData
from utils import data as utils_data

AROMATIC_FEAT_MAP_IDX = utils_data.ATOM_FAMILIES_ID['Aromatic']

# only atomic number 1, 6, 7, 8, 9, 15, 16, 17 exist
MAP_ATOM_TYPE_FULL_TO_INDEX = {
    (1, 'S', False): 0,
    (6, 'SP', False): 1,
    (6, 'SP2', False): 2,
    (6, 'SP2', True): 3,
    (6, 'SP3', False): 4,
    (7, 'SP', False): 5,
    (7, 'SP2', False): 6,
    (7, 'SP2', True): 7,
    (7, 'SP3', False): 8,
    (8, 'SP2', False): 9,
    (8, 'SP2', True): 10,
    (8, 'SP3', False): 11,
    (9, 'SP3', False): 12,
    (15, 'SP2', False): 13,
    (15, 'SP2', True): 14,
    (15, 'SP3', False): 15,
    (15, 'SP3D', False): 16,
    (16, 'SP2', False): 17,
    (16, 'SP2', True): 18,
    (16, 'SP3', False): 19,
    (16, 'SP3D', False): 20,
    (16, 'SP3D2', False): 21,
    (17, 'SP3', False): 22
}

MAP_ATOM_TYPE_ONLY_TO_INDEX = {
    1: 0,
    6: 1,
    7: 2,
    8: 3,
    9: 4,
    15: 5,
    16: 6,
    17: 7,
}

MAP_ATOM_TYPE_AROMATIC_TO_INDEX = {
    (1, False): 0,
    (6, False): 1,
    (6, True): 2,
    (7, False): 3,
    (7, True): 4,
    (8, False): 5,
    (8, True): 6,
    (9, False): 7,
    (15, False): 8,
    (15, True): 9,
    (16, False): 10,
    (16, True): 11,
    (17, False): 12
}

MAP_INDEX_TO_ATOM_TYPE_ONLY = {v: k for k, v in MAP_ATOM_TYPE_ONLY_TO_INDEX.items()}
MAP_INDEX_TO_ATOM_TYPE_AROMATIC = {v: k for k, v in MAP_ATOM_TYPE_AROMATIC_TO_INDEX.items()}
MAP_INDEX_TO_ATOM_TYPE_FULL = {v: k for k, v in MAP_ATOM_TYPE_FULL_TO_INDEX.items()}


def get_atomic_number_from_index(index, mode):
    if mode == 'basic':
        atomic_number = [MAP_INDEX_TO_ATOM_TYPE_ONLY[i] for i in index.tolist()]
    elif mode == 'add_aromatic':
        atomic_number = [MAP_INDEX_TO_ATOM_TYPE_AROMATIC[i][0] for i in index.tolist()]
    elif mode == 'full':
        atomic_number = [MAP_INDEX_TO_ATOM_TYPE_FULL[i][0] for i in index.tolist()]
    else:
        raise ValueError
    return atomic_number

def get_protein_atomic_number_from_index(index):
    atomic_numbers = torch.LongTensor([1, 6, 7, 8, 16, 34])  # H, C, N, O, S, Se
    return atomic_numbers[index].tolist()

def is_aromatic_from_index(index, mode):
    if mode == 'add_aromatic':
        is_aromatic = [MAP_INDEX_TO_ATOM_TYPE_AROMATIC[i][1] for i in index.tolist()]
    elif mode == 'full':
        is_aromatic = [MAP_INDEX_TO_ATOM_TYPE_FULL[i][2] for i in index.tolist()]
    elif mode == 'basic':
        is_aromatic = None
    else:
        raise ValueError
    return is_aromatic


def get_hybridization_from_index(index, mode):
    if mode == 'full':
        hybridization = [MAP_INDEX_TO_ATOM_TYPE_AROMATIC[i][1] for i in index.tolist()]
    else:
        raise ValueError
    return hybridization


def get_index(atom_num, hybridization, is_aromatic, mode):
    if mode == 'basic':
        return MAP_ATOM_TYPE_ONLY_TO_INDEX[int(atom_num)]
    elif mode == 'add_aromatic':
        # self.atomic_numbers = torch.LongTensor([1, 6, 7, 8, 9, 15, 16, 17])  # H, C, N, O, F, P, S, Cl
        if (int(atom_num), bool(is_aromatic)) in MAP_ATOM_TYPE_AROMATIC_TO_INDEX:
            return MAP_ATOM_TYPE_AROMATIC_TO_INDEX[int(atom_num), bool(is_aromatic)]
        else:
            # print(int(atom_num), bool(is_aromatic))
            return MAP_ATOM_TYPE_AROMATIC_TO_INDEX[(1, False)]
    else:
        return MAP_ATOM_TYPE_FULL_TO_INDEX[(int(atom_num), str(hybridization), bool(is_aromatic))]


class FeaturizeProteinAtom(object):

    def __init__(self, esm_dim=0):
        super().__init__()
        self.atomic_numbers = torch.LongTensor([1, 6, 7, 8, 16, 34])  # H, C, N, O, S, Se
        self.max_num_aa = 20
        self.esm_dim = int(esm_dim or 0)

    @property
    def feature_dim(self):
        return self.atomic_numbers.size(0) + self.max_num_aa + 1 + self.esm_dim

    def __call__(self, data: ProteinLigandData):
        element = data.protein_element.view(-1, 1) == self.atomic_numbers.view(1, -1)  # (N_atoms, N_elements)
        amino_acid = F.one_hot(data.protein_atom_to_aa_type, num_classes=self.max_num_aa)
        is_backbone = data.protein_is_backbone.view(-1, 1).long()
        x = torch.cat([element, amino_acid, is_backbone], dim=-1)
        if self.esm_dim > 0:
            x = torch.cat([x, x.new_zeros(x.size(0), self.esm_dim)], dim=-1)
        # print(element.shape, amino_acid.shape, is_backbone.shape, x.shape)
        # quit()
        data.protein_atom_feature = x
        return data


class FeaturizeLigandAtom(object):

    def __init__(self, mode='basic'):
        super().__init__()
        assert mode in ['basic', 'add_aromatic', 'full']
        self.mode = mode

    @property
    def feature_dim(self):
        if self.mode == 'basic':
            return len(MAP_ATOM_TYPE_ONLY_TO_INDEX)
        elif self.mode == 'add_aromatic':
            return len(MAP_ATOM_TYPE_AROMATIC_TO_INDEX)
        else:
            return len(MAP_ATOM_TYPE_FULL_TO_INDEX)

    def __call__(self, data: ProteinLigandData):
        element_list = data.ligand_element
        hybridization_list = data.ligand_hybridization
        aromatic_list = [v[AROMATIC_FEAT_MAP_IDX] for v in data.ligand_atom_feature]

        x = [get_index(e, h, a, self.mode) for e, h, a in zip(element_list, hybridization_list, aromatic_list)]
        x = torch.tensor(x)
        data.ligand_atom_feature_full = x
        return data


class FeaturizeLigandBond(object):

    def __init__(self, sample=False):
        super().__init__()
        self.sample = sample
        self.ele_to_nodetype = {k[0]: v for k, v in MAP_ATOM_TYPE_AROMATIC_TO_INDEX.items()}
        self.nodetype_to_ele = {v: k[0] for k, v in MAP_ATOM_TYPE_AROMATIC_TO_INDEX.items()}
        self.follow_batch = ["protein_element", "ligand_element", "ligand_bond_type", "ligand_halfedge_type"]
        self.exclude_keys = ["ligand_nbh_list", "num_bonds", "num_atoms"]

    @property
    def feature_dim(self):
        bond_feat_dim = len(utils_data.BOND_TYPES)
        return bond_feat_dim

    def __call__(self, data: ProteinLigandData):
        # data.ligand_bond_feature = F.one_hot(data.ligand_bond_type - 1, num_classes=len(utils_data.BOND_TYPES))
        # print(data.ligand_bond_index)
        # print(data.num_atoms)
        # print(data)
        
        # build half edge
        # if not self.sample:
        #     edge_type_mat = torch.zeros([data.ligand_num_atoms, data.ligand_num_atoms], dtype=torch.long)
        #     for i in range(data.ligand_num_bonds * 2):
        #         edge_type_mat[data.ligand_bond_index[0, i], data.ligand_bond_index[1, i]] = data.ligand_bond_type[i]
        #     halfedge_index = torch.triu_indices(data.ligand_num_atoms, data.ligand_num_atoms, offset=1)
        #     halfedge_type = edge_type_mat[halfedge_index[0], halfedge_index[1]]
        #     data.ligand_halfedge_index = halfedge_index
        #     data.ligand_halfedge_type = halfedge_type
        #     assert (data.ligand_halfedge_type > 0).sum() == data.ligand_num_bonds
        #     data.num_nodes = data.ligand_num_atoms

        n_atoms = data.ligand_pos.size(0)
        full_dst = torch.repeat_interleave(torch.arange(n_atoms), n_atoms)
        full_src = torch.arange(n_atoms).repeat(n_atoms)
        mask = full_dst != full_src
        full_dst, full_src = full_dst[mask], full_src[mask]
        data.f_edge_index = torch.stack([full_src, full_dst], dim=0)

        bond_matrix = torch.zeros(n_atoms, n_atoms).long()
        src, dst = data.ligand_bond_index
        # if data.ligand_filename == "BEV1A_BETPN_2_160_0/4a80_A_rec_4a87_nar_lig_tt_min_0.sdf":
        #     print(data.ligand_bond_type)
        #     print(data.ligand_bond_index)
        # print(data.ligand_filename)
        # print(data.ligand_bond_type)
        # print(data.ligand_bond_index)
        bond_matrix[src, dst] = data.ligand_bond_type
        data.f_edge_attr = bond_matrix[data.f_edge_index[0], data.f_edge_index[1]]
        data.num_nodes = n_atoms

        # print(data)
        return data

    def decode_output(self, pred_node, pred_pos, pred_halfedge, halfedge_index):
        """
        Get the atom and bond information from the prediction (latent space)
        They should be np.array
        pred_node: [n_nodes, n_node_types]
        pred_pos: [n_nodes, 3]
        pred_halfedge: [n_halfedges, n_edge_types]
        """
        # get atom and element
        pred_atom = softmax(pred_node, axis=-1)
        atom_type = np.argmax(pred_atom, axis=-1)
        atom_prob = np.max(pred_atom, axis=-1)
        isnot_masked_atom = (atom_type < self.atom_feat_dim)
        if not isnot_masked_atom.all():
            edge_index_changer = - np.ones(len(isnot_masked_atom), dtype=np.int64)
            edge_index_changer[isnot_masked_atom] = np.arange(isnot_masked_atom.sum())
        atom_type = atom_type[isnot_masked_atom]
        atom_prob = atom_prob[isnot_masked_atom]
        element = np.array([self.nodetype_to_ele[i] for i in atom_type])
        
        # get pos
        atom_pos = pred_pos[isnot_masked_atom]
        
        # get bond
        if self.bond_feat_dim == 1:
            return {
                'element': element,
                'atom_pos': atom_pos,
                'atom_prob': atom_prob,
            }
        pred_halfedge = softmax(pred_halfedge, axis=-1)
        edge_type = np.argmax(pred_halfedge, axis=-1)  # omit half for simplicity
        edge_prob = np.max(pred_halfedge, axis=-1)
        
        is_bond = (edge_type > 0) & (edge_type <= self.bond_feat_dim)  # larger is mask type
        bond_type = edge_type[is_bond]
        bond_prob = edge_prob[is_bond]
        bond_index = halfedge_index[:, is_bond]
        if not isnot_masked_atom.all():
            bond_index = edge_index_changer[bond_index]
            bond_for_masked_atom = (bond_index < 0).any(axis=0)
            bond_index = bond_index[:, ~bond_for_masked_atom]
            bond_type = bond_type[~bond_for_masked_atom]
            bond_prob = bond_prob[~bond_for_masked_atom]

        bond_type = np.concatenate([bond_type, bond_type])
        bond_prob = np.concatenate([bond_prob, bond_prob])
        bond_index = np.concatenate([bond_index, bond_index[::-1]], axis=1)
        
        return {
            'element': element,
            'atom_pos': atom_pos,
            'bond_type': bond_type,
            'bond_index': bond_index,
            
            'atom_prob': atom_prob,
            'bond_prob': bond_prob,
        }


class RandomRotation(object):

    def __init__(self):
        super().__init__()

    def __call__(self,  data: ProteinLigandData):
        M = np.random.randn(3, 3)
        Q, __ = np.linalg.qr(M)
        Q = torch.from_numpy(Q.astype(np.float32))
        data.ligand_pos = data.ligand_pos @ Q
        data.protein_pos = data.protein_pos @ Q
        return data
    
class NormalizeVina(object):

    def __init__(self, mode='pl'):
        super().__init__()
        # apo2mol_pl：与 CrossDock pl 相同的归一化区间（affinity 为占位值）
        if mode == 'apo2mol_pl':
            mode = 'pl'
        self.mode = mode
        if mode == 'pl':
            self.max_v = 0
            self.min_v = -16
        elif mode == 'pdbbind':
            self.max_v = 16
            self.min_v = 0
        else:
            raise ValueError
    
    def _trans(self, vina_score):
        if self.mode == 'pl':
            return (self.max_v - np.clip(vina_score, self.min_v, self.max_v)) / (self.max_v - self.min_v)
        elif self.mode == 'pdbbind':
            return np.clip(vina_score, self.min_v, self.max_v) / (self.max_v - self.min_v)
        else:
            raise ValueError

    def __call__(self,  data: ProteinLigandData):
        data.affinity = self._trans(data.affinity)
        return data


class FeatureComplex(object):
    def __init__(self, mode="basic", sample=False):
        super().__init__()
        # H, C, N, O, Mg, P, S, Ca, Mn, Fe, Co, Ni, Cu, Zn, Se, Mo
        # self.protein_atomic_numbers = torch.LongTensor([1, 6, 7, 8, 12, 15, 16, 20, 25, 26, 27, 28, 29, 30, 34, 42])
        # H, C, N, O, S, Se
        self.protein_atomic_numbers = torch.LongTensor([1, 6, 7, 8, 16, 34])
        self.max_num_aa = 20
        assert mode in ["basic", "aromatic", "full"], "Mode has to be one of basic, aromatic or full!"
        self.mode = mode
        self.sample = sample
        self.ele_to_nodetype = {k[0]: v for k, v in map_atom_type_aromatic_to_index.items()}
        self.nodetype_to_ele = {v: k[0] for k, v in map_atom_type_aromatic_to_index.items()}
        self.follow_batch = ["protein_element", "ligand_element", "ligand_bond_type", "ligand_halfedge_type"]
        self.exclude_keys = ["ligand_nbh_list", "num_bonds", "num_atoms"]

    @property
    def protein_feat_dim(self):
        protein_feat_dim = self.protein_atomic_numbers.size(0) + self.max_num_aa + 1
        return protein_feat_dim

    @property
    def atom_feat_dim(self):
        if self.mode == "basic":
            ligand_atom_feat_dim = len(map_atom_type_only_to_index)
        elif self.mode == "aromatic":
            ligand_atom_feat_dim = len(map_atom_type_aromatic_to_index)
        elif self.mode == "full":
            ligand_atom_feat_dim = len(map_atom_type_full_to_index)
        return ligand_atom_feat_dim

    @property
    def bond_feat_dim(self):
        bond_feat_dim = len(utils_data.bond_types)
        return bond_feat_dim

    def __call__(self, data: ProteinLigandData):
        data.protein_num_atoms = len(data.protein_element)
        element = data.protein_element.view(-1, 1) == self.protein_atomic_numbers.view(1, -1)
        amino_acid = F.one_hot(data.protein_atom_to_aa_type, num_classes=self.max_num_aa)
        is_backbone = data.protein_is_backbone.view(-1, 1).long()
        x = torch.cat([element, amino_acid, is_backbone], dim=-1)
        data.protein_atom_feat = x

        element_list = data.ligand_element
        hybrid_list = data.ligand_hybridization
        aromatic_list = [v[aromatic_idx] for v in data.ligand_atom_feature]

        y = torch.tensor(
            [get_index(e, h, a, self.mode) for e, h, a in zip(element_list, hybrid_list, aromatic_list)]
        )
        data.ligand_atom_feat_full = y
        data.ligand_bond_feat = F.one_hot(data.ligand_bond_type - 1, num_classes=len(utils_data.bond_types))

        # build half edge
        if not self.sample:
            edge_type_mat = torch.zeros([data.ligand_num_atoms, data.ligand_num_atoms], dtype=torch.long)
            for i in range(data.ligand_num_bonds * 2):
                edge_type_mat[data.ligand_bond_index[0, i], data.ligand_bond_index[1, i]] = data.ligand_bond_type[i]
            halfedge_index = torch.triu_indices(data.ligand_num_atoms, data.ligand_num_atoms, offset=1)
            halfedge_type = edge_type_mat[halfedge_index[0], halfedge_index[1]]
            data.ligand_halfedge_index = halfedge_index
            data.ligand_halfedge_type = halfedge_type
            assert (data.ligand_halfedge_type > 0).sum() == data.ligand_num_bonds
            data.num_nodes = data.ligand_num_atoms

        return data

    def decode_output(self, pred_node, pred_pos, pred_halfedge, halfedge_index):
        """
        Get the atom and bond information from the prediction (latent space)
        They should be np.array
        pred_node: [n_nodes, n_node_types]
        pred_pos: [n_nodes, 3]
        pred_halfedge: [n_halfedges, n_edge_types]
        """
        # get atom and element
        pred_atom = softmax(pred_node, axis=-1)
        atom_type = np.argmax(pred_atom, axis=-1)
        atom_prob = np.max(pred_atom, axis=-1)
        isnot_masked_atom = (atom_type < self.atom_feat_dim)
        if not isnot_masked_atom.all():
            edge_index_changer = - np.ones(len(isnot_masked_atom), dtype=np.int64)
            edge_index_changer[isnot_masked_atom] = np.arange(isnot_masked_atom.sum())
        atom_type = atom_type[isnot_masked_atom]
        atom_prob = atom_prob[isnot_masked_atom]
        element = np.array([self.nodetype_to_ele[i] for i in atom_type])
        
        # get pos
        atom_pos = pred_pos[isnot_masked_atom]
        
        # get bond
        if self.bond_feat_dim == 1:
            return {
                'element': element,
                'atom_pos': atom_pos,
                'atom_prob': atom_prob,
            }
        pred_halfedge = softmax(pred_halfedge, axis=-1)
        edge_type = np.argmax(pred_halfedge, axis=-1)  # omit half for simplicity
        edge_prob = np.max(pred_halfedge, axis=-1)
        
        is_bond = (edge_type > 0) & (edge_type <= self.bond_feat_dim)  # larger is mask type
        bond_type = edge_type[is_bond]
        bond_prob = edge_prob[is_bond]
        bond_index = halfedge_index[:, is_bond]
        if not isnot_masked_atom.all():
            bond_index = edge_index_changer[bond_index]
            bond_for_masked_atom = (bond_index < 0).any(axis=0)
            bond_index = bond_index[:, ~bond_for_masked_atom]
            bond_type = bond_type[~bond_for_masked_atom]
            bond_prob = bond_prob[~bond_for_masked_atom]

        bond_type = np.concatenate([bond_type, bond_type])
        bond_prob = np.concatenate([bond_prob, bond_prob])
        bond_index = np.concatenate([bond_index, bond_index[::-1]], axis=1)
        
        return {
            'element': element,
            'atom_pos': atom_pos,
            'bond_type': bond_type,
            'bond_index': bond_index,
            
            'atom_prob': atom_prob,
            'bond_prob': bond_prob,
        }