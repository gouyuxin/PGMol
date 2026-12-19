"""
主模型：键扩散 + PCIM/probe + ProLIF interaction。
"""


import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_sum, scatter_mean
from tqdm.auto import tqdm
from rdkit.Chem.QED import qed

from typing import List, Optional, Sequence

from models.common import compose_context, ShiftedSoftplus, GaussianSmearing, qd_loss, get_node_accuracy, get_edge_accuracy
from models.egnn import EGNN
from models.uni_transformer_bond import UniTransformerO2TwoUpdateGeneral
from models.interaction_pair_head import (
    InteractionLogitsHead,
    gather_pair_labels,
    sparse_interaction_bce,
)
import pdb

from models.transition import ContigousTransition, GeneralCategoricalTransition
from utils.vina_rules import calc_vina
from utils.interactions.types import DEFAULT_PROLIF_INTERACTIONS
from .diffusion import *
from utils.sample_utils import make_edge_data, compute_batch_atom_prox_loss, \
            compute_batch_center_prox_loss, sample_from_interval, \
            get_fully_connected_edge


def bond_angle_triples(bond_index, n_atoms):
    """由配体键得到角 (i, j, k)，j 是顶点。双向键会去重。"""
    device = bond_index.device
    empty = torch.zeros(0, 3, dtype=torch.long, device=device)
    if bond_index is None or bond_index.numel() == 0 or n_atoms < 3:
        return empty
    src, dst = bond_index.long()
    a = torch.minimum(src, dst)
    b = torch.maximum(src, dst)
    key = torch.unique(a * int(n_atoms) + b)
    a = torch.div(key, int(n_atoms), rounding_mode='floor')
    b = key - a * int(n_atoms)
    adj = [[] for _ in range(int(n_atoms))]
    for i, j in zip(a.tolist(), b.tolist()):
        adj[i].append(j)
        adj[j].append(i)
    triples = []
    for j, nbrs in enumerate(adj):
        if len(nbrs) < 2:
            continue
        nbrs = sorted(set(nbrs))
        for p in range(len(nbrs)):
            for q in range(p + 1, len(nbrs)):
                triples.append((nbrs[p], j, nbrs[q]))
    if not triples:
        return empty
    return torch.tensor(triples, dtype=torch.long, device=device)


def bond_angles(pos, triples, eps=1e-8):
    """顶点在 triples[:, 1] 的键角，弧度，范围 (0, pi]。"""
    i, j, k = triples[:, 0], triples[:, 1], triples[:, 2]
    v1 = pos[i] - pos[j]
    v2 = pos[k] - pos[j]
    v1 = v1 / v1.norm(dim=-1, keepdim=True).clamp_min(eps)
    v2 = v2 / v2.norm(dim=-1, keepdim=True).clamp_min(eps)
    cos = (v1 * v2).sum(-1).clamp(-1.0, 1.0)
    sin = torch.cross(v1, v2, dim=-1).norm(dim=-1)
    return torch.atan2(sin, cos)


def _as_dict(obj) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    if hasattr(obj, "items"):
        try:
            return dict(obj.items())
        except Exception:
            pass
    out = {}
    for k in dir(obj):
        if k.startswith("_"):
            continue
        try:
            out[k] = getattr(obj, k)
        except Exception:
            pass
    return out

def get_refine_net(refine_net_type, config):
    if refine_net_type == 'uni_o2':
        refine_net = UniTransformerO2TwoUpdateGeneral.from_config(config)
    elif refine_net_type == 'egnn':
        refine_net = EGNN(
            num_layers=config.num_layers,
            hidden_dim=config.hidden_dim,
            edge_feat_dim=config.edge_feat_dim,
            num_r_gaussian=1,
            k=config.knn,
            cutoff_mode=config.cutoff_mode
        )
    else:
        raise ValueError(refine_net_type)
    return refine_net


def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    def sigmoid(x):
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = (
                np.linspace(
                    beta_start ** 0.5,
                    beta_end ** 0.5,
                    num_diffusion_timesteps,
                    dtype=np.float64,
                )
                ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        # betas = np.linspace(-10, 10, num_diffusion_timesteps)
        betas = sigmoid(betas) * (beta_end - beta_start) + beta_start
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas


def get_beta_schedule_plus(beta_schedule, num_timesteps, **kwargs):
    
    if beta_schedule == "quad":
        betas = (
                np.linspace(
                    kwargs['beta_start'] ** 0.5,
                    kwargs['beta_end'] ** 0.5,
                    num_timesteps,
                    dtype=np.float64,
                )
                ** 2
        )
    elif beta_schedule == "linear":
        betas = np.linspace(
            kwargs['beta_start'], kwargs['beta_end'], num_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = kwargs['beta_end'] * np.ones(num_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":  # 1/T, 1/(T-1), 1/(T-2), ..., 1
        betas = 1.0 / np.linspace(
            num_timesteps, 1, num_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        s = dict.get(kwargs, 's', 6)
        betas = np.linspace(-s, s, num_timesteps)
        betas = sigmoid(betas) * (kwargs['beta_end'] - kwargs['beta_start']) + kwargs['beta_start']
    elif beta_schedule == "cosine":
        s = dict.get(kwargs, 's', 0.008)
        betas = cosine_beta_schedule(num_timesteps, s=s)
    elif beta_schedule == "advance":
        scale_start = dict.get(kwargs, 'scale_start', 0.999)
        scale_end = dict.get(kwargs, 'scale_end', 0.001)
        width = dict.get(kwargs, 'width', 2)
        betas = advance_schedule(num_timesteps, scale_start, scale_end, width)
    elif beta_schedule == "segment":
        betas = segment_schedule(num_timesteps, kwargs['time_segment'], kwargs['segment_diff'])
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_timesteps,)
    return betas


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(((x / steps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = (alphas_cumprod[1:] / alphas_cumprod[:-1])

    alphas = np.clip(alphas, a_min=0.001, a_max=1.)

    # Use sqrt of this, so the alpha in our paper is the alpha_sqrt from the
    # Gaussian diffusion in Ho et al.
    alphas = np.sqrt(alphas)
    return alphas


def get_distance(pos, edge_index):
    return (pos[edge_index[0]] - pos[edge_index[1]]).norm(dim=-1)


def to_torch_const(x):
    x = torch.from_numpy(x).float()
    x = nn.Parameter(x, requires_grad=False)
    return x

def to_torch(x, device):
    x = torch.from_numpy(x).float().to(device)
    return x

def to_torch_var(x):
    x = torch.from_numpy(x).float()
    x = nn.Parameter(x, requires_grad=True)
    return x


def center_pos(protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein'):
    if mode == 'none':
        offset = 0.
        pass
    elif mode == 'protein':
        offset = scatter_mean(protein_pos, batch_protein, dim=0)
        protein_pos = protein_pos - offset[batch_protein]
        ligand_pos = ligand_pos - offset[batch_ligand]
    else:
        raise NotImplementedError
    return protein_pos, ligand_pos, offset


# %% categorical diffusion related
def index_to_log_onehot(x, num_classes):
    assert x.max().item() < num_classes, f'Error: {x.max().item()} >= {num_classes}'
    x_onehot = F.one_hot(x, num_classes)
    # permute_order = (0, -1) + tuple(range(1, len(x.size())))
    # x_onehot = x_onehot.permute(permute_order)
    log_x = torch.log(x_onehot.float().clamp(min=1e-30))
    return log_x


def log_onehot_to_index(log_x):
    return log_x.argmax(1)


def categorical_kl(log_prob1, log_prob2):
    kl = (log_prob1.exp() * (log_prob1 - log_prob2)).sum(dim=1)
    return kl


def log_categorical(log_x_start, log_prob):
    return (log_x_start.exp() * log_prob).sum(dim=1)


def normal_kl(mean1, logvar1, mean2, logvar2):
    """
    KL divergence between normal distributions parameterized by mean and log-variance.
    """
    kl = 0.5 * (-1.0 + logvar2 - logvar1 + torch.exp(logvar1 - logvar2) + (mean1 - mean2) ** 2 * torch.exp(-logvar2))
    return kl.sum(-1)


def log_normal(values, means, log_scales):
    var = torch.exp(log_scales * 2)
    log_prob = -((values - means) ** 2) / (2 * var) - log_scales - np.log(np.sqrt(2 * np.pi))
    return log_prob.sum(-1)


def log_sample_categorical(logits, uniform=None):
    if uniform is None:
        uniform = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(uniform + 1e-30) + 1e-30)
    sample_index = (gumbel_noise + logits).argmax(dim=-1)
    # sample_onehot = F.one_hot(sample, self.num_classes)
    # log_sample = index_to_log_onehot(sample, self.num_classes)
    return sample_index


def log_1_min_a(a):
    return np.log(1 - np.exp(a) + 1e-40)


def log_add_exp(a, b):
    maximum = torch.max(a, b)
    return maximum + torch.log(torch.exp(a - maximum) + torch.exp(b - maximum))




# Time embedding
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# Model

class ScorePosNet3D_guided_flow(nn.Module):

    def __init__(self, config, protein_atom_feature_dim, ligand_atom_feature_dim, ligand_edge_feature_dim, device=None):
        super().__init__()
        self.config = config
        self.num_node_types = ligand_atom_feature_dim
        self.num_edge_types = ligand_edge_feature_dim

        self.bond_len_loss = config.bond_len_loss
        self.bond_len_weight = float(getattr(config, 'bond_len_weight', 1.0))
        self.bond_angle_loss = bool(getattr(config, 'bond_angle_loss', False))
        self.bond_angle_weight = float(getattr(config, 'bond_angle_weight', 1.0))
        self.bond_diffusion = config.bond_diffusion
        self.bond_net_type = config.bond_net_type
        self.count_pred_type = config.count_pred_type

        self.max_atom = 106
        self.min_atom = 2
        self.count_factor = getattr(config, 'count_factor', 1)
        self.define_betas_alphas(config.diff)

        # variance schedule
        self.model_mean_type = config.model_mean_type  # ['noise', 'C0']
        self.loss_v_weight = config.loss_v_weight

        self.sample_time_method = config.sample_time_method  # ['importance', 'symmetric']
        # self.loss_pos_type = config.loss_pos_type  # ['mse', 'kl']
        # print(f'Loss pos mode {self.loss_pos_type} applied!')
        # print(f'Loss bond net type: {self.bond_net_type} '
        #       f'bond weight: {self.loss_bond_weight} non bond weight: {self.loss_non_bond_weight}')

        if config.beta_schedule == 'cosine':
            alphas = cosine_beta_schedule(config.num_diffusion_timesteps, config.pos_beta_s) ** 2
            # print('cosine pos alpha schedule applied!')
            betas = 1. - alphas
        else:
            betas = get_beta_schedule(
                beta_schedule=config.beta_schedule,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                num_diffusion_timesteps=config.num_diffusion_timesteps,
            )
            alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        self.betas = to_torch_const(betas)
        self.num_timesteps = self.betas.size(0)
        self.alphas_cumprod = to_torch_const(alphas_cumprod)
        self.alphas_cumprod_prev = to_torch_const(alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = to_torch_const(np.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod = to_torch_const(np.sqrt(1. - alphas_cumprod))
        self.sqrt_recip_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod))
        self.sqrt_recipm1_alphas_cumprod = to_torch_const(np.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)
        self.posterior_mean_c0_coef = to_torch_const(betas * np.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.posterior_mean_ct_coef = to_torch_const(
            (1. - alphas_cumprod_prev) * np.sqrt(alphas) / (1. - alphas_cumprod))
        # log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.posterior_var = to_torch_const(posterior_variance)
        self.posterior_logvar = to_torch_const(np.log(np.append(self.posterior_var[1], self.posterior_var[1:])))

        # atom type diffusion schedule in log space
        if config.v_beta_schedule == 'cosine':
            alphas_v = cosine_beta_schedule(self.num_timesteps, config.v_beta_s)
            # print('cosine v alpha schedule applied!')
        else:
            raise NotImplementedError
        log_alphas_v = np.log(alphas_v)
        log_alphas_cumprod_v = np.cumsum(log_alphas_v)
        alphas_cumprod_v = np.cumprod(alphas_v, axis=0)
        alphas_cumprod_v_prev = np.append(1., alphas_cumprod_v[:-1])
        self.register_buffer('alphas_cumprod_v_prev', torch.from_numpy(alphas_cumprod_v_prev).float(), persistent=False)
        self.register_buffer('alphas_cumprod_v', torch.from_numpy(alphas_cumprod_v).float(), persistent=False)
        self.register_buffer('one_minus_alphas_cumprod_v', torch.from_numpy(1. - alphas_cumprod_v).float(), persistent=False)
        self.log_alphas_v = to_torch_const(log_alphas_v)
        self.log_one_minus_alphas_v = to_torch_const(log_1_min_a(log_alphas_v))
        self.log_alphas_cumprod_v = to_torch_const(log_alphas_cumprod_v)
        self.log_one_minus_alphas_cumprod_v = to_torch_const(log_1_min_a(log_alphas_cumprod_v))

        self.register_buffer('Lt_history', torch.zeros(self.num_timesteps))
        self.register_buffer('Lt_count', torch.zeros(self.num_timesteps))

        # model definition
        self.hidden_dim = config.hidden_dim
        self.num_classes = ligand_atom_feature_dim
        if self.config.node_indicator:
            emb_dim = self.hidden_dim - 1
        else:
            emb_dim = self.hidden_dim

        # atom embedding
        self.protein_atom_emb = nn.Linear(protein_atom_feature_dim, emb_dim)

        # center pos
        self.center_pos_mode = config.center_pos_mode  # ['none', 'protein']

        # time embedding
        self.time_emb_dim = config.time_emb_dim
        self.time_emb_mode = config.time_emb_mode  # ['simple', 'sin']
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + 1, emb_dim)
                self.ligand_edge_emb = nn.Linear(ligand_edge_feature_dim + 1, emb_dim)
            elif self.time_emb_mode == 'sin':
                self.time_emb = nn.Sequential(
                    SinusoidalPosEmb(self.time_emb_dim),
                    nn.Linear(self.time_emb_dim, self.time_emb_dim * 4),
                    nn.GELU(),
                    nn.Linear(self.time_emb_dim * 4, self.time_emb_dim)
                )
                self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim + self.time_emb_dim, emb_dim)
                self.ligand_edge_emb = nn.Linear(ligand_edge_feature_dim + self.time_emb_dim, emb_dim+1)
            else:
                raise NotImplementedError
        else:
            self.ligand_atom_emb = nn.Linear(ligand_atom_feature_dim, emb_dim)
            self.ligand_edge_emb = nn.Linear(ligand_edge_feature_dim, emb_dim+1)

        # interaction / ProLIF
        ix = _as_dict(getattr(config, "interaction", None))
        if ix:
            if "writeback" in ix:
                setattr(config, "pair_writeback", bool(ix["writeback"]))
            elif not hasattr(config, "pair_writeback"):
                setattr(config, "pair_writeback", True)
            if "use_pair_probe" in ix:
                setattr(config, "use_pair_probe", bool(ix["use_pair_probe"]))
            if "pair_probe_heads" in ix:
                setattr(config, "pair_probe_heads", int(ix["pair_probe_heads"]))
            for k_src, k_dst in (
                ("cutoff", "interaction_cutoff"),
                ("top_k", "interaction_top_k"),
                ("rbf_dim", "interaction_rbf_dim"),
            ):
                if k_src in ix:
                    setattr(config, k_dst, ix[k_src])
            setattr(config, "use_pair_graph", True)

        self.refine_net_type = config.model_type
        self.refine_net = get_refine_net(self.refine_net_type, config)
        self._use_interaction_mp = bool(getattr(config, "use_interaction_mp", True))
        if hasattr(self.refine_net, "use_interaction_mp"):
            self.refine_net.use_interaction_mp = self._use_interaction_mp

        types = list(ix.get("interaction_types") or []) or list(DEFAULT_PROLIF_INTERACTIONS)
        self.interaction_types = types
        self.n_interaction_types = len(types)
        self.loss_interaction_weight = float(ix.get("loss_interaction_weight", 1.0))
        mode = str(ix.get("mode", "predict")).lower()
        enabled = bool(ix.get("enabled", True))
        self.predict_interactions = enabled and mode in ("predict", "both")
        if self.predict_interactions:
            self.interaction_logits_head = InteractionLogitsHead(
                pair_dim=int(getattr(config, "hidden_dim", 128)),
                n_types=self.n_interaction_types,
                dropout=float(ix.get("dropout", 0.0)),
            )
        else:
            self.interaction_logits_head = None

        self.v_inference = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(self.hidden_dim, ligand_atom_feature_dim),
        )
        self.expert_pred = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            ShiftedSoftplus(),
            nn.Linear(self.hidden_dim, 1),
            nn.Sigmoid()
        )

        if self.bond_diffusion:
            # self.distance_expansion = GaussianSmearing(0., 5., num_gaussians=config.num_r_gaussian, fix_offset=False)
            self.distance_expansion = GaussianSmearing(0., 5., num_gaussians=config.num_r_gaussian)
            
            if self.bond_net_type == 'pre_att':
                bond_input_dim = config.num_r_gaussian + config.hidden_dim
            elif self.bond_net_type == 'lin':
                bond_input_dim = config.hidden_dim
            else:
                raise ValueError(self.bond_net_type)

            self.bond_inference = nn.Sequential(
                nn.Linear(bond_input_dim, config.hidden_dim),
                ShiftedSoftplus(),
                nn.Linear(config.hidden_dim, ligand_edge_feature_dim)
            )
        else:
            self.distance_embedding = nn.Linear(1, config.hidden_dim - self.time_emb_dim)

        if self.count_pred_type == 'boundary':
            self.atom_mlp = nn.Sequential(nn.Linear(config.hidden_dim, config.hidden_dim*2), nn.ReLU(), 
                                        nn.Linear(config.hidden_dim*2, 1), nn.Sigmoid())
            self.atom_mlp_1 = nn.Sequential(nn.Linear(config.hidden_dim, config.hidden_dim*2), nn.ReLU(), 
                                        nn.Linear(config.hidden_dim*2, 1), nn.Sigmoid())
        else:
            raise ValueError(f'Invalid prediction type ({self.count_pred_type}) for atom counter.')

    
    def define_betas_alphas(self, config):
        self.num_timesteps = config.num_timesteps
        self.categorical_space = config.categorical_space

        if self.categorical_space == 'continuous':
            self.scaling = getattr(config, 'scaling', [1., 1., 1.])
        else:
            self.scaling = [1., 1., 1.]  # actually not used for discrete space (defined for compatibility)

        pos_betas = get_beta_schedule_plus(
            num_timesteps=self.num_timesteps, 
            **config.diff_pos
            )
        assert self.scaling[0] == 1, 'scaling for pos should be 1'
        self.pos_transition = ContigousTransition(pos_betas)

        node_betas = get_beta_schedule_plus(
            num_timesteps=self.num_timesteps,
            **config.diff_atom
        )
        if self.categorical_space == 'discrete':
            init_prob = config.diff_atom.init_prob
            self.node_transition = GeneralCategoricalTransition(node_betas, self.num_node_types,
                                                            init_prob=init_prob)
        elif self.categorical_space == 'continuous':
            scaling_node = self.scaling[1]
            self.node_transition = ContigousTransition(node_betas, self.num_node_types, scaling_node)
        else:
            raise ValueError(f"Unsupported categorical space: `{self.categorical_space}`")
        
        edge_betas = get_beta_schedule_plus(
            num_timesteps=self.num_timesteps,
            **config.diff_bond
        )
        if self.categorical_space == 'discrete':
            init_prob = config.diff_bond.init_prob
            self.edge_transition = GeneralCategoricalTransition(edge_betas, self.num_edge_types,
                                                            init_prob=init_prob)
        elif self.categorical_space == 'continuous':
            scaling_edge = self.scaling[2]
            self.edge_transition = ContigousTransition(edge_betas, self.num_edge_types, scaling_edge)
        else:
            raise ValueError(f"Unsupported categorical space: `{self.categorical_space}`")

    
    def predict_atom_count(self, h_p, batch_p, _h_p):
        atom_count = self.atom_mlp(h_p)
        atom_count = scatter(atom_count, batch_p, dim=-2, reduce='mean')
        if self.count_pred_type == 'boundary':
            # if self.data_name in ['zinc_300', 'pdbbind']:
            #     mask_l = _h_p[:, 12] != 1
            # else:
            #     mask_l = _h_p[:, 10] != 1
            # atom_count_l = self.atom_mlp_1(h_p[mask_l, :])
            # atom_count_l = scatter(atom_count_l, batch_p[mask_l], dim=-2, reduce='mean')
            atom_count_l = self.atom_mlp_1(h_p)
            atom_count_l = scatter(atom_count_l, batch_p, dim=-2, reduce='mean')
            atom_count_u = atom_count_l + F.relu(atom_count - atom_count_l)
            atom_count = atom_count_l, atom_count_u
        else:
            raise NotImplementedError
        return atom_count


    def compute_count_loss(self, true_count, pred_count):
        true_count = (true_count - self.min_atom) / (self.max_atom - self.min_atom)  # normalized
        if self.count_pred_type == 'boundary':
            loss_count = qd_loss(true_count.unsqueeze(-1).float(), *pred_count, s=160, nd=15, factor=self.count_factor)
        else:
            raise NotImplementedError
        return loss_count


    @property
    def use_interaction_mp(self):
        return bool(getattr(self.refine_net, 'use_interaction_mp', True))

    @use_interaction_mp.setter
    def use_interaction_mp(self, enabled):
        enabled = bool(enabled)
        self._use_interaction_mp = enabled
        if hasattr(self, 'refine_net') and hasattr(self.refine_net, 'use_interaction_mp'):
            self.refine_net.use_interaction_mp = enabled
            if hasattr(self.refine_net, 'set_pocket_meta'):
                self.refine_net.set_pocket_meta(getattr(self.refine_net, 'pocket_meta', {}))

    def _merge_pocket_meta(
        self, batch_protein, protein_residue_id_global=None, protein_atom_name=None,
    ):
        if not hasattr(self.refine_net, 'set_pocket_meta'):
            return
        meta = dict(getattr(self.refine_net, 'pocket_meta', {}) or {})
        if protein_residue_id_global is not None:
            meta['protein_residue_id_global'] = protein_residue_id_global
        if protein_atom_name is not None:
            meta['protein_atom_name'] = protein_atom_name
        meta['batch_protein'] = batch_protein
        meta['enabled'] = self.use_interaction_mp
        self.refine_net.set_pocket_meta(meta)

    def forward(self, protein_pos, protein_v, batch_protein, init_ligand_pos, init_ligand_v, batch_ligand,
                ligand_edge_feat=None, ligand_edge_index=None, ligand_edge_batch=None, time_step=None,
                return_all=False, fix_x=False, protein_element=None,
                protein_residue_id_global=None, protein_atom_name=None, **kwargs):

        self._merge_pocket_meta(
            batch_protein, protein_residue_id_global, protein_atom_name,
        )
        batch_size = batch_protein.max().item() + 1
        if len(init_ligand_v.shape) == 1:
            init_ligand_v = F.one_hot(init_ligand_v, self.num_classes).float()
        elif len(init_ligand_v.shape) == 2:
            pass
        else:
            raise ValueError

        if self.bond_diffusion:
            # print(ligand_edge_feat)
            if len(ligand_edge_feat.shape) == 1:
                ligand_edge_feat = F.one_hot(ligand_edge_feat, self.num_edge_types).float()
            elif len(ligand_edge_feat.shape) == 2:
                pass
            else:
                raise ValueError
            # print(ligand_edge_feat.sum(dim=0))
        
        # time embedding
        if self.time_emb_dim > 0:
            if self.time_emb_mode == 'simple':
                input_ligand_feat = torch.cat([
                    ligand_vt,
                    (time_step / self.num_timesteps)[batch_ligand].unsqueeze(-1)
                ], -1)
            elif self.time_emb_mode == 'sin':
                time_feat = self.time_emb(time_step)
                input_ligand_feat = torch.cat([ligand_vt, time_feat], -1)
            else:
                raise NotImplementedError
        else:
            input_ligand_feat = init_ligand_v
            input_edge_feat = ligand_edge_feat

        h_protein = self.protein_atom_emb(protein_v)
        init_ligand_h = self.ligand_atom_emb(input_ligand_feat)

        if self.config.node_indicator:
            h_protein = torch.cat([h_protein, torch.zeros(len(h_protein), 1).to(h_protein)], -1)
            init_ligand_h = torch.cat([init_ligand_h, torch.ones(len(init_ligand_h), 1).to(h_protein)], -1)

        # h_all, pos_all, batch_all, mask_ligand = compose_context(
        #     h_protein=h_protein,
        #     h_ligand=init_ligand_h,
        #     pos_protein=protein_pos,
        #     pos_ligand=init_ligand_pos,
        #     batch_protein=batch_protein,
        #     batch_ligand=batch_ligand,
        # )
        h_all, pos_all, batch_all, mask_ligand, p_index_in_ctx, l_index_in_ctx = compose_context(
            h_protein=h_protein,
            h_ligand=init_ligand_h,
            pos_protein=protein_pos,
            pos_ligand=init_ligand_pos,
            batch_protein=batch_protein,
            batch_ligand=batch_ligand,
        )
        torch.set_printoptions(threshold=float('inf'))
        # print(batch_all, mask_ligand)
        # print(h_all.shape)
        # print(pos_all.shape)
        # print(batch_all.shape)
        # print(mask_ligand.shape)
        # print(self.hidden_dim)
        # pdb.set_trace()

        if self.bond_diffusion:
            # print(ligand_edge_index)
            bond_index_in_all = l_index_in_ctx[ligand_edge_index]
            # print(input_edge_feat)
            input_edge_feat = self.ligand_edge_emb(input_edge_feat)
            # print(input_edge_feat.shape)
        # else:
        #     src, dst = bond_index_in_all
        #     dist_feat = self.distance_embedding(torch.norm(pos_all[src] - pos_all[dst], dim=-1, keepdim=True))
        #     input_edge_feat = dist_feat

        if self.bond_diffusion:
            outputs = self.refine_net(
                h_all, pos_all, 
                bond_index_in_all, input_edge_feat, 
                mask_ligand, batch_all, return_all=return_all, fix_x=fix_x
            )
        else:
            outputs = self.refine_net(h_all, pos_all, mask_ligand, batch_all, return_all=return_all, fix_x=fix_x)

        # outputs = self.refine_net(h_all, pos_all, mask_ligand, batch_all, return_all=return_all, fix_x=fix_x)
        final_pos, final_h = outputs['x'], outputs['h']
        final_ligand_pos, final_ligand_h = final_pos[mask_ligand], final_h[mask_ligand]
        final_ligand_v = self.v_inference(final_ligand_h)

        pred_bond = None
        if self.bond_diffusion:
            if self.bond_net_type == 'pre_att':
                src, dst = bond_index_in_all
                dist = torch.norm(final_pos[dst] - final_pos[src], p=2, dim=-1, keepdim=True)
                r_feat = self.distance_expansion(dist)
                hi, hj = final_h[dst], final_h[src]
                bond_inf_input = torch.cat([r_feat, (hi + hj) / 2], -1)
            elif self.bond_net_type == 'lin':
                bond_inf_input = outputs['h_bond']
            else:
                raise ValueError(self.bond_net_type)
            pred_bond = self.bond_inference(bond_inf_input)
            # print('pred_bond: ', pred_bond)
            # print('pred_bond: ', torch.bincount(pred_bond.argmax(dim=-1)))

        atom_affinity = self.expert_pred(final_ligand_h).squeeze(-1)
        final_affinity_pred = scatter_mean(atom_affinity, batch_ligand)

        preds = {
            'pred_ligand_pos': final_ligand_pos,
            'pred_ligand_v': final_ligand_v,
            'final_h': final_h,
            'final_ligand_h': final_ligand_h,
            'bond_inf_input': bond_inf_input if self.bond_diffusion else None,
            'pred_bond': pred_bond,
            'atom_affinity': atom_affinity,
            'final_affinity_pred': final_affinity_pred,
            'batch_all': batch_all,
            'mask_ligand': mask_ligand
        }
        if return_all:
            final_all_pos, final_all_h = outputs['all_x'], outputs['all_h']
            final_all_ligand_pos = [pos[mask_ligand] for pos in final_all_pos]
            final_all_ligand_v = [self.v_inference(h[mask_ligand]) for h in final_all_h]
            preds.update({
                'layer_pred_ligand_pos': final_all_ligand_pos,
                'layer_pred_ligand_v': final_all_ligand_v
            })
        return preds

    # atom type diffusion process
    def q_v_pred_one_timestep(self, log_vt_1, t, batch):
        # q(vt | vt-1)
        log_alpha_t = extract(self.log_alphas_v, t, batch)
        log_1_min_alpha_t = extract(self.log_one_minus_alphas_v, t, batch)

        # alpha_t * vt + (1 - alpha_t) 1 / K
        log_probs = log_add_exp(
            log_vt_1 + log_alpha_t,
            log_1_min_alpha_t - np.log(self.num_classes)
        )
        return log_probs

    def q_v_pred(self, log_v0, t, batch):
        # compute q(vt | v0)
        log_cumprod_alpha_t = extract(self.log_alphas_cumprod_v, t, batch)
        log_1_min_cumprod_alpha = extract(self.log_one_minus_alphas_cumprod_v, t, batch)

        log_probs = log_add_exp(
            log_v0 + log_cumprod_alpha_t,
            log_1_min_cumprod_alpha - np.log(self.num_classes)
        )
        return log_probs

    def q_v_sample(self, log_v0, t, batch, uniform):
        log_qvt_v0 = self.q_v_pred(log_v0, t, batch)
        sample_index = log_sample_categorical(log_qvt_v0, uniform)
        log_sample = index_to_log_onehot(sample_index, self.num_classes)
        return sample_index, log_sample

    # atom type generative process
    def q_v_posterior(self, log_v0, log_vt, t, batch):
        # q(vt-1 | vt, v0) = q(vt | vt-1, x0) * q(vt-1 | x0) / q(vt | x0)
        t_minus_1 = t - 1
        # Remove negative values, will not be used anyway for final decoder
        t_minus_1 = torch.where(t_minus_1 < 0, torch.zeros_like(t_minus_1), t_minus_1)
        log_qvt1_v0 = self.q_v_pred(log_v0, t_minus_1, batch)
        unnormed_logprobs = log_qvt1_v0 + self.q_v_pred_one_timestep(log_vt, t, batch)
        log_vt1_given_vt_v0 = unnormed_logprobs - torch.logsumexp(unnormed_logprobs, dim=-1, keepdim=True)
        return log_vt1_given_vt_v0

    def kl_v_prior(self, log_x_start, batch):
        num_graphs = batch.max().item() + 1
        log_qxT_prob = self.q_v_pred(log_x_start, t=[self.num_timesteps - 1] * num_graphs, batch=batch)
        log_half_prob = -torch.log(self.num_classes * torch.ones_like(log_qxT_prob))
        kl_prior = categorical_kl(log_qxT_prob, log_half_prob)
        kl_prior = scatter_mean(kl_prior, batch, dim=0)
        return kl_prior

    def _predict_x0_from_eps(self, xt, eps, t, batch):
        pos0_from_e = extract(self.sqrt_recip_alphas_cumprod, t, batch) * xt - \
                      extract(self.sqrt_recipm1_alphas_cumprod, t, batch) * eps
        return pos0_from_e

    def q_pos_posterior(self, x0, xt, t, batch):
        # Compute the mean and variance of the diffusion posterior q(x_{t-1} | x_t, x_0)
        pos_model_mean = extract(self.posterior_mean_c0_coef, t, batch) * x0 + \
                         extract(self.posterior_mean_ct_coef, t, batch) * xt
        return pos_model_mean

    def kl_pos_prior(self, pos0, batch):
        num_graphs = batch.max().item() + 1
        a_pos = extract(self.alphas_cumprod, [self.num_timesteps - 1] * num_graphs, batch)  # (num_ligand_atoms, 1)
        pos_model_mean = a_pos.sqrt() * pos0
        pos_log_variance = torch.log((1.0 - a_pos).sqrt())
        kl_prior = normal_kl(torch.zeros_like(pos_model_mean), torch.zeros_like(pos_log_variance),
                             pos_model_mean, pos_log_variance)
        kl_prior = scatter_mean(kl_prior, batch, dim=0)
        return kl_prior

    def sample_time(self, num_graphs, device, method):
        if method == 'importance':
            if not (self.Lt_count > 10).all():
                return self.sample_time(num_graphs, device, method='symmetric')

            Lt_sqrt = torch.sqrt(self.Lt_history + 1e-10) + 0.0001
            Lt_sqrt[0] = Lt_sqrt[1]  # Overwrite decoder term with L1.
            pt_all = Lt_sqrt / Lt_sqrt.sum()

            time_step = torch.multinomial(pt_all, num_samples=num_graphs, replacement=True)
            pt = pt_all.gather(dim=0, index=time_step)
            return time_step, pt

        elif method == 'symmetric':
            time_step = torch.randint(
                0, self.num_timesteps, size=(num_graphs // 2 + 1,), device=device)
            time_step = torch.cat(
                [time_step, self.num_timesteps - time_step - 1], dim=0)[:num_graphs]
            pt = torch.ones_like(time_step).float() / self.num_timesteps
            return time_step, pt

        else:
            raise ValueError
    

    def compute_pos_Lt(self, pos_model_mean, x0, xt, t, batch):
        # fixed pos variance
        pos_log_variance = extract(self.posterior_logvar, t, batch)
        pos_true_mean = self.q_pos_posterior(x0=x0, xt=xt, t=t, batch=batch)
        kl_pos = normal_kl(pos_true_mean, pos_log_variance, pos_model_mean, pos_log_variance)
        kl_pos = kl_pos / np.log(2.)

        decoder_nll_pos = -log_normal(x0, means=pos_model_mean, log_scales=0.5 * pos_log_variance)
        assert kl_pos.shape == decoder_nll_pos.shape
        mask = (t == 0).float()[batch]
        loss_pos = scatter_mean(mask * decoder_nll_pos + (1. - mask) * kl_pos, batch, dim=0)
        return loss_pos

    def compute_v_Lt(self, log_v_model_prob, log_v0, log_v_true_prob, t, batch):
        kl_v = categorical_kl(log_v_true_prob, log_v_model_prob)  # [num_atoms, ]
        decoder_nll_v = -log_categorical(log_v0, log_v_model_prob)  # L0
        assert kl_v.shape == decoder_nll_v.shape
        mask = (t == 0).float()[batch]
        loss_v = scatter_mean(mask * decoder_nll_v + (1. - mask) * kl_v, batch, dim=0)
        return loss_v
    
    def loss_func(self, a, b):
        return (a - b)**2
    
    def VP_path_pos(self, alpha, x_0, x_1):
        x_t = alpha.sqrt() * x_1 + (1.0 - alpha).sqrt() * x_0
        return x_t
    
    def VP_path_v(self, v_1, t, batch):
        device = v_1.device
        alphas_cumprod_v = extract(self.alphas_cumprod_v, t, batch).to(device)
        one_minus_alphas_cumprod_v = extract(self.one_minus_alphas_cumprod_v, t, batch).to(device)
        v_1_onehot = F.one_hot(v_1, self.num_classes)
        v_perturbed = v_1_onehot * alphas_cumprod_v + one_minus_alphas_cumprod_v * (1. / self.num_classes)
        uniform = torch.rand_like(v_perturbed)
        gumbel_noise = -torch.log(uniform + 1e-30) + 1e-30
        v_t = (v_perturbed/gumbel_noise).argmax(dim=-1)
        log_vt = index_to_log_onehot(v_t, self.num_classes)
        return v_t, log_vt, uniform
    
    
    def sqrt_a_bar_hat(self, delta_t, t, batch_ligand):
        a_bar_t = self.alphas_cumprod.index_select(0, t.int())
        if (t-delta_t*1000)[0] < 0:
            a_bar_t_sub_1 = self.alphas_cumprod_prev.index_select(0, t.int())
        else:
            a_bar_t_sub_1 = self.alphas_cumprod.index_select(0, (t-delta_t*1000).int())
        sqrt_a_bar_hat = -(torch.sqrt(a_bar_t_sub_1)-torch.sqrt(a_bar_t))/delta_t # delta_t = 0.001
        return sqrt_a_bar_hat
    
    def a_bar_hat(self, delta_t, t, batch_ligand): # 对alphas_cumprod求导
        a_bar_t = self.alphas_cumprod.index_select(0, t.int())
        if (t-delta_t*1000)[0] < 0:
            a_bar_t_sub_1 = self.alphas_cumprod_prev.index_select(0, t.int())
        else:
            a_bar_t_sub_1 = self.alphas_cumprod.index_select(0, (t-delta_t*1000).int())
        a_bar_hat = (a_bar_t_sub_1-a_bar_t)/delta_t # delta_t = 0.001
        return a_bar_hat
    
    def VP_field(self, x1, xt, t, delta_t, batch_ligand):
        a_bar_t = self.alphas_cumprod.index_select(0, t.int())  
        # a_bar_t_sub_1 = self.alphas_cumprod_prev.index_select(0, t.int())

        sqrt_a_bar_hat = self.sqrt_a_bar_hat(delta_t, t, batch_ligand)
        M_para = sqrt_a_bar_hat[batch_ligand] / (1 - a_bar_t[batch_ligand] + 1e-5)
        vector = (
            torch.sqrt(a_bar_t[batch_ligand])[:, None] * xt - x1
        ) * M_para[:, None]

        return vector
    
    def q_v_posterior_ot(self, ligand_v1, v_0_onehot, ligand_vt_one_hot, delta_t, time_step, batch):
        ligand_v1_one_hot = F.one_hot(ligand_v1, num_classes=self.num_classes)
        dv = ligand_v1_one_hot - v_0_onehot
        nonzero_mask = (1 - (time_step == 0).float())[batch].unsqueeze(-1)
        ligand_logits_v_next = ligand_vt_one_hot + (dv * delta_t) * nonzero_mask
        ligand_v_prob = F.softmax(ligand_logits_v_next, dim=-1)
        return ligand_v_prob
    
    def log_p_y_posterior(self, pred_score, target):
        l = self.loss_func(pred_score, target)
        posterior = (0-l).exp()
        return torch.log(posterior)


    def get_VP_ba_loss(
            self, protein_pos, protein_v, batch_protein, 
            ligand_pos, ligand_v, affinity, batch_ligand, 
            ligand_bond_index, f_edge_index, f_edge_attr, f_edge_attr_batch,
            time_step=None,
            protein_residue_id_global=None, protein_atom_name=None,
            interaction_arrs: Optional[Sequence] = None,
            interaction_valid: Optional[torch.Tensor] = None,
            **kwargs,
    ):
        self._merge_pocket_meta(
            batch_protein, protein_residue_id_global, protein_atom_name,
        )
        num_graphs = batch_protein.max().item() + 1
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode=self.center_pos_mode)

        # 1. sample noise levels
        if time_step is None:
            time_step, pt = self.sample_time(num_graphs, protein_pos.device, self.sample_time_method)
        else:
            pt = torch.ones_like(time_step).float() / self.num_timesteps
        a = self.alphas_cumprod.index_select(0, time_step)  # (num_graphs, )

        ligand_x1 = ligand_pos
        ligand_v1 = ligand_v

        # 2. perturb pos and v
        a_pos = a[batch_ligand].unsqueeze(-1)  # (num_ligand_atoms, 1)
        ligand_x0 = torch.zeros_like(ligand_x1)
        ligand_x0.normal_()
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_xt = self.VP_path_pos(a_pos, ligand_x0, ligand_x1)
        # xt_diff = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * ligand_x0  # x0 * std
        # Vt = a * V0 + (1-a) / K
        log_ligand_v1 = index_to_log_onehot(ligand_v1, self.num_classes)
        ligand_vt, log_ligand_vt, uniform = self.VP_path_v(v_1 = ligand_v1, t = time_step, batch = batch_ligand)
        # ligand_v_perturbed, log_ligand_vt_diff = self.q_v_sample(log_ligand_v0, time_step, batch_ligand, uniform)

        # 3. forward-pass NN, feed perturbed pos and v, output noise
        # preds = self(
        #     protein_pos=protein_pos,
        #     protein_v=protein_v,
        #     batch_protein=batch_protein,

        #     ligand_xt=ligand_xt,
        #     ligand_vt=F.one_hot(ligand_vt, self.num_classes).float(),
        #     batch_ligand=batch_ligand,
        #     time_step=time_step
        # )
        if self.bond_diffusion:
            edge_pert = self.edge_transition.add_noise(f_edge_attr, time_step, f_edge_attr_batch)
            if self.categorical_space == 'discrete':
                h_edge_pert, log_edge_t, log_edge_0 = edge_pert
            else:
                h_edge_pert, h_edge_0 = edge_pert

            # print('ligand_bond_type:', torch.bincount(ligand_bond_type))
            # print('f_edge_attr: ', torch.bincount(f_edge_attr))
            # 3. forward-pass NN, feed perturbed pos and v, output noise
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,

                init_ligand_pos=ligand_xt,
                init_ligand_v=ligand_vt,
                batch_ligand=batch_ligand,

                ligand_edge_feat=h_edge_pert,
                ligand_edge_index=f_edge_index,
                ligand_edge_batch=f_edge_attr_batch,

                time_step=time_step
            )
        else:
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,

                init_ligand_pos=ligand_xt,
                init_ligand_v=ligand_vt,
                batch_ligand=batch_ligand,

                time_step=time_step
            )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']

        # atom pos loss
        if self.model_mean_type == 'C0':
            target, pred = ligand_pos, pred_ligand_pos
        else:
            raise ValueError
        
        if self.bond_diffusion:
            pred_edge = preds['pred_bond']
            # pred_edge, pred_count = preds['pred_bond'], preds['pred_count']
            # print(pred_edge)
            # print('pred_edge: ', torch.bincount(pred_edge.argmax(dim=-1)))
            # print('ligand_v: ', torch.bincount(ligand_v))
            # print('pred_ligand_v: ', torch.bincount(pred_ligand_v.argmax(dim=-1)))

        loss_pos = scatter_mean(((pred - target) ** 2).sum(-1), batch_ligand, dim=0)
        loss_pos_all = loss_pos
        loss_pos = torch.mean(loss_pos)

        # pred_centroid = scatter_mean(pred, batch_ligand, dim=0)
        # target_centroid = scatter_mean(target, batch_ligand, dim=0)
        # loss_centroid = torch.norm(pred_centroid - target_centroid, dim=-1)
        # loss_mean = loss_centroid.mean()
        # print(loss_mean)

        # loss_centroid = ((pred_centroid - target_centroid) ** 2).sum(dim=-1)
        # loss = loss_centroid.mean()


        # atom type loss
        log_ligand_v_recon = F.log_softmax(pred_ligand_v, dim=-1)
        log_v_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_vt, time_step, batch_ligand)
        log_v_true_prob = self.q_v_posterior(log_ligand_v1, log_ligand_vt, time_step, batch_ligand)
        kl_v = self.compute_v_Lt(log_v_model_prob=log_v_model_prob, log_v0=log_ligand_v1,
                                 log_v_true_prob=log_v_true_prob, t=time_step, batch=batch_ligand)
        loss_v = torch.mean(kl_v)

        loss_len = ligand_pos.new_zeros(())
        if self.bond_len_loss and ligand_bond_index is not None and ligand_bond_index.numel() > 0:
            src, dst = ligand_bond_index
            true_length = torch.norm(ligand_pos[src] - ligand_pos[dst], dim=-1)
            pred_length = torch.norm(pred_ligand_pos[src] - pred_ligand_pos[dst], dim=-1)
            loss_len = F.mse_loss(pred_length, true_length)

        loss_angle = ligand_pos.new_zeros(())
        if self.bond_angle_loss and ligand_bond_index is not None and ligand_bond_index.numel() > 0:
            triples = bond_angle_triples(ligand_bond_index, ligand_pos.size(0))
            if triples.numel() > 0:
                true_angle = bond_angles(ligand_pos, triples).detach()
                pred_angle = bond_angles(pred_ligand_pos, triples)
                loss_angle = F.mse_loss(pred_angle, true_angle)

        if self.bond_diffusion:
            log_edge_recon = F.log_softmax(pred_edge, dim=-1)
            log_edge_post_true = self.edge_transition.q_v_posterior(log_edge_0, 
                                    log_edge_t, time_step, f_edge_attr_batch, 
                                    v0_prob=True)
            log_edge_post_pred = self.edge_transition.q_v_posterior(log_edge_recon, 
                                    log_edge_t, time_step, f_edge_attr_batch, 
                                    v0_prob=True)
            kl_edge = self.edge_transition.compute_v_Lt(log_edge_post_true, log_edge_post_pred, 
                            log_edge_0, t=time_step, batch=f_edge_attr_batch)
            loss_edge = torch.mean(kl_edge)

            # true_count = torch.bincount(batch_ligand)
            # loss_count = self.compute_count_loss(true_count, pred_count)
        
        # ba precditor loss
        pred_ba = preds['final_affinity_pred']
        loss_ba = F.mse_loss(pred_ba, affinity) 


        # mark
        real_box = torch.randn(num_graphs, 3).to(ligand_pos)
        unique_masks = torch.unique(batch_ligand)
        for i in unique_masks:
            min_coords_real = torch.min(ligand_pos[i==batch_ligand], dim=0)[0]  # [3] 大小的张量，分别表示 x, y, z 的最小值
            max_coords_real = torch.max(ligand_pos[i==batch_ligand], dim=0)[0]  # [3] 大小的张量，分别表示 x, y, z 的最小值
            real_box_size =  max_coords_real -  min_coords_real
            real_box[i] = real_box_size
        
        pred_box = torch.randn(num_graphs, 3).to(pred_ligand_pos)
        unique_masks = torch.unique(batch_ligand)
        for i in unique_masks:
            min_coords_pred = torch.min(pred_ligand_pos[i==batch_ligand], dim=0)[0]  # [3] 大小的张量，分别表示 x, y, z 的最小值
            max_coords_pred = torch.max(pred_ligand_pos[i==batch_ligand], dim=0)[0]  # [3] 大小的张量，分别表示 x, y, z 的最小值
            pred_box_size =  max_coords_pred -  min_coords_pred
            pred_box[i] = pred_box_size
        
        # mark
        loss_box_fun = nn.MSELoss()
        loss_box = 0.001 * loss_box_fun(real_box, pred_box)

        node_accuracy = get_node_accuracy(ligand_v, pred_ligand_v, batch_ligand)
        if self.bond_diffusion:
            edge_accuracy = get_edge_accuracy(f_edge_attr, pred_edge, f_edge_attr_batch)
        # print(node_accuracy, edge_accuracy, torch.bincount(ligand_bond_type), torch.bincount(pred_edge.argmax(dim=-1)))


        loss = (
            loss_pos
            + loss_ba
            + loss_v * self.loss_v_weight
            + (loss_edge * 100 if self.bond_diffusion else 0)
            + (self.bond_len_weight * loss_len if self.bond_len_loss else 0)
            + (self.bond_angle_weight * loss_angle if self.bond_angle_loss else 0)
        )

        # ProLIF interaction logits / BCE
        device = ligand_pos.device
        loss_ix = ligand_pos.new_zeros(())
        interaction_logits = None
        if (
            getattr(self, 'predict_interactions', False)
            and self.interaction_logits_head is not None
            and interaction_arrs is not None
            and hasattr(self.refine_net, 'last_probe_pair_cache')
        ):
            cache = self.refine_net.last_probe_pair_cache()
            if cache is not None and cache.get('h_pair') is not None:
                h_pair = cache['h_pair']
                atomi = cache['atomi']
                atomj = cache['atomj']
                pair_batch = cache['pair_batch']
                interaction_logits = self.interaction_logits_head(h_pair)
                loss_ix = interaction_logits.sum() * 0.0
                if interaction_valid is None:
                    interaction_valid = torch.tensor(
                        [a is not None for a in interaction_arrs],
                        device=device, dtype=torch.bool,
                    )
                else:
                    interaction_valid = interaction_valid.to(device=device).bool()
                if interaction_logits.numel() > 0 and bool(interaction_valid.any()):
                    keep = interaction_valid[pair_batch]
                    if bool(keep.any()):
                        logits_k = interaction_logits[keep]
                        atomi_k = atomi[keep]
                        atomj_k = atomj[keep]
                        pair_batch_k = pair_batch[keep]
                        arrs: List[torch.Tensor] = []
                        for g, a in enumerate(interaction_arrs):
                            if a is None or not bool(interaction_valid[g]):
                                arrs.append(torch.zeros(1, 1, self.n_interaction_types, device=device))
                            else:
                                arrs.append(a.to(device=device))
                        labels = gather_pair_labels(
                            arrs, atomi_k, atomj_k, pair_batch_k, batch_ligand, batch_protein,
                        )
                        if labels.size(-1) == self.n_interaction_types:
                            loss_ix = sparse_interaction_bce(logits_k, labels)
                loss = loss + self.loss_interaction_weight * loss_ix

        return {
            'loss_pos': loss_pos,
            'loss_v': loss_v,
            'loss_edge': loss_edge if self.bond_diffusion else 0,
            'loss_len': loss_len.detach() if self.bond_len_loss else 0,
            'loss_angle': loss_angle.detach() if self.bond_angle_loss else 0,
            'loss_box': loss_box,
            'loss_interaction': loss_ix.detach() if torch.is_tensor(loss_ix) else loss_ix,
            'interaction_logits': interaction_logits,
            'loss': loss,
            'loss_ba': loss_ba,
            'x1': ligand_pos,
            'pred_ligand_pos': pred_ligand_pos,
            'pred_ligand_v': pred_ligand_v,
            'pred_ba': pred_ba,
            'ligand_v_recon': F.softmax(pred_ligand_v, dim=-1),
            'loss_pos_all': loss_pos_all,
            't': time_step,
        }


    def _resolve_site_prox_centers(
        self, protein_pos, protein_v, batch_protein, num_graphs,
        guide_site_centers=None, esp_cache=None, protein_filenames=None, **kwargs,
    ):
        """
        采样期中心引导目标（原始坐标 [G,3]）。
        优先级：显式 guide_site_centers → site_prox_model 预测 → None。
        不改初始化中心（仍用口袋 COM）。

        自适应门控（site_guide_adaptive，默认开）：
          - |site − pocket_COM| < site_guide_min_offset → 关引导（与原版等价）
          - 贴墙回推后仍 dmin(site,prot) < site_gap_tau → 关引导（避免钉墙）
        对 46/58/61 这类位点明显偏离 COM 且不贴墙的口袋会开；其余照常。
        采样端：定侧 flip/project/side_grad 默认跟随此门控（side_follow_gate=True）；
        设 side_follow_gate=False 可让定侧独立于门控。
        """
        device = protein_pos.device
        dtype = protein_pos.dtype
        pocket_com = scatter_mean(protein_pos, batch_protein, dim=0)

        def _to_g3(x):
            if x is None:
                return None
            if not torch.is_tensor(x):
                x = torch.as_tensor(x, device=device, dtype=dtype)
            else:
                x = x.to(device=device, dtype=dtype)
            if x.dim() == 1:
                x = x.unsqueeze(0)
            if x.dim() == 3:
                scores = kwargs.get('site_scores', None)
                pick = str(getattr(self, 'site_prox_pick', 'best') or 'best')
                if pick == 'k0' or scores is None:
                    x = x[:, 0]
                else:
                    scores = scores.to(device=x.device, dtype=x.dtype)
                    best = scores.argmax(dim=-1)
                    x = x[torch.arange(x.size(0), device=x.device), best]
            if x.size(0) == 1 and num_graphs > 1:
                x = x.expand(num_graphs, -1).contiguous()
            elif x.size(0) < num_graphs:
                pad = x.new_zeros(num_graphs - x.size(0), 3)
                x = torch.cat([x, pad], dim=0)
            return x

        if guide_site_centers is None:
            guide_site_centers = getattr(self, '_guide_site_centers', None)
        site = _to_g3(guide_site_centers)

        if site is None:
            site_model = getattr(self, 'site_prox_model', None)
            if site_model is not None:
                mode = str(getattr(self, 'site_prox_mode', 'single') or 'single').lower()
                top_k = int(getattr(self, 'site_prox_top_k', 3) or 3)
                pick = str(getattr(self, 'site_prox_pick', 'best') or 'best')
                with torch.no_grad():
                    centers, scores = site_model.predict_sites_from_protein(
                        protein_v, protein_pos, batch_protein,
                        protein_residue_id_global=kwargs.get('protein_residue_id_global'),
                        protein_atom_name=kwargs.get('protein_atom_name'),
                        protein_filenames=protein_filenames,
                        esp_cache=esp_cache,
                        top_k=top_k,
                        mode=mode,
                    )
                if centers.dim() == 3:
                    if pick == 'k0':
                        centers = centers[:, 0]
                    else:
                        best = scores.argmax(dim=-1)
                        centers = centers[
                            torch.arange(centers.size(0), device=centers.device), best
                        ]
                site = _to_g3(centers)

        if site is None:
            self._site_prox_gate = None
            self._last_site_prox = None
            return None

        # 贴墙回推
        tau = float(getattr(self, 'site_gap_tau', 0.0) or 0.0)
        site_model = getattr(self, 'site_prox_model', None)
        if tau > 0 and site_model is not None and hasattr(site_model, 'push_sites_away_nn'):
            site = site_model.push_sites_away_nn(
                site, protein_pos, batch_protein, tau=tau,
            )

        adaptive = bool(getattr(self, 'site_guide_adaptive', True))
        min_off = float(getattr(self, 'site_guide_min_offset', 2.0) or 0.0)
        gate = site.new_ones(num_graphs)
        if adaptive:
            d_com = (site - pocket_com).norm(dim=-1)
            for g in range(num_graphs):
                reasons = []
                if min_off > 0 and float(d_com[g].item()) < min_off:
                    gate[g] = 0.0
                    reasons.append(f'd_com={float(d_com[g]):.2f}<{min_off}')
                if tau > 0:
                    m = batch_protein == g
                    if m.any():
                        dmin = (protein_pos[m] - site[g].unsqueeze(0)).norm(dim=-1).min()
                        if float(dmin.item()) < tau:
                            gate[g] = 0.0
                            reasons.append(f'dmin={float(dmin):.2f}<{tau}')
                # 关引导的图：目标改回口袋 COM，‖COM−site‖≈0，等价照常
                if float(gate[g].item()) < 0.5:
                    site[g] = pocket_com[g]

            self._site_prox_gate = gate.detach()
            self._last_site_prox = site.detach()
            # 整批都关 → 直接不引导
            if float(gate.sum().item()) < 0.5:
                return None
            return site

        self._site_prox_gate = gate.detach()
        self._last_site_prox = site.detach()
        return site

    def _take_hotspot_bank(
        self, protein_pos, protein_v, batch_protein, num_graphs, k,
        protein_residue_id_global=None, protein_atom_name=None,
        protein_filenames=None, esp_cache=None,
    ):
        """VoteNet 多峰热点，原始坐标 [G,K,3]。只用于占有率统计，不替换引导位点。"""
        site_model = getattr(self, 'site_prox_model', None)
        if site_model is None or not hasattr(site_model, 'predict_sites_from_protein'):
            return None, None
        from utils.mode_paflow import assign_hotspots
        with torch.no_grad():
            centers, _scores = site_model.predict_sites_from_protein(
                protein_v, protein_pos, batch_protein,
                protein_residue_id_global=protein_residue_id_global,
                protein_atom_name=protein_atom_name,
                protein_filenames=protein_filenames,
                esp_cache=esp_cache,
                top_k=int(k),
                mode='multi',
            )
        if centers is None or centers.dim() != 3 or centers.size(-1) != 3:
            return None, None
        cursor = int(getattr(self, '_mode_assign_cursor', 0) or 0)
        assign, cursor = assign_hotspots(num_graphs, centers.size(1), cursor, centers.device)
        self._mode_assign_cursor = cursor
        return centers.detach(), assign.detach()

    def sample_guided_flow_VP(self, protein_pos, protein_v, batch_protein,
                         batch_ligand, ligand_num_atoms,
                         num_steps=None, center_pos_mode=None, pos_only=False, 
                         noise=False, pos_grad_w=1.0, v_grad_w=0, edge_grad_w=0,
                         esp_cache=None, protein_filenames=None, esp_grad_w=0.0,
                         ligand_atom_mode=None,
                         side_grad_w=None, side_margin=None,
                         side_hard_project=None, side_flip_molecule=None,
                         side_project_every_step=None,
                         center_grad_w=None, guide_site_centers=None,
                         clash_grad_w=0.0, burial_grad_w=0.0,
                         clash_cutoff=6.0, burial_r_max=5.0, clash_grad_clip=5.0,
                         clash_hard_project=None,
                         protein_element=None, protein_residue_id_global=None,
                         protein_atom_name=None,
                         ed_cache=None, ed_grad_w=0.0,
                         center_guide_mode='com',
                         center_guide_r_min=5.0,
                         center_guide_early_steps=None,
                         center_guide_schedule=None,
                         mmff_grad_w=0.0, mmff_intra_w=1.0, mmff_vdw_w=1.0,
                         mmff_elec_w=1.0, mmff_cutoff=12.0, mmff_grad_clip=5.0,
                         mmff_target='pred', mmff_start_step=0,
                         guide_budget_frac=None, bond_budget_frac=None,
                         hotspot_k=0, hotspot_cutoff=4.0,
                         bond_budget_min_d=1.15, bond_budget_max_d=1.85,
                         qrg_budget_frac=None, qrg_last_steps=0,
                         qrg_commit_bonds=True,
                         **kwargs):

        if num_steps is None:
            num_steps = self.num_timesteps
        num_graphs = batch_protein.max().item() + 1
        device = protein_pos.device
        if ligand_atom_mode is None:
            ligand_atom_mode = getattr(self.config, 'ligand_atom_mode', 'add_aromatic')

        clash_grad_w = float(clash_grad_w or 0.0)
        burial_grad_w = float(burial_grad_w or 0.0)
        clash_cutoff = float(clash_cutoff)
        burial_r_max = float(burial_r_max)
        clash_grad_clip = float(clash_grad_clip)
        mmff_grad_w = float(mmff_grad_w or 0.0)
        mmff_intra_w = float(mmff_intra_w if mmff_intra_w is not None else 1.0)
        mmff_vdw_w = float(mmff_vdw_w if mmff_vdw_w is not None else 1.0)
        mmff_elec_w = float(mmff_elec_w if mmff_elec_w is not None else 1.0)
        mmff_cutoff = float(mmff_cutoff if mmff_cutoff is not None else 12.0)
        mmff_grad_clip = float(mmff_grad_clip if mmff_grad_clip is not None else 5.0)
        mmff_target = str(mmff_target or 'pred').lower()
        if mmff_target not in ('pred', 'xt'):
            raise ValueError(f'mmff_target={mmff_target}, expected pred|xt')
        mmff_start_step = int(mmff_start_step or 0)
        use_mmff = mmff_grad_w != 0.0
        self._last_mode_record = None
        guide_budget_frac = None if guide_budget_frac is None else float(guide_budget_frac)
        bond_budget_frac = None if bond_budget_frac is None else float(bond_budget_frac)
        hotspot_k = int(hotspot_k or 0)
        hotspot_cutoff = float(4.0 if hotspot_cutoff is None else hotspot_cutoff)
        use_guide_budget = guide_budget_frac is not None and guide_budget_frac > 0
        use_bond_budget = bond_budget_frac is not None and bond_budget_frac > 0
        bond_budget_min_d = float(bond_budget_min_d)
        bond_budget_max_d = float(bond_budget_max_d)
        qrg_last_steps = int(qrg_last_steps or 0)
        qrg_budget_frac = 0.0 if qrg_budget_frac is None else float(qrg_budget_frac)
        if qrg_commit_bonds is None:
            qrg_commit_bonds = bool(getattr(self, 'qrg_commit_bonds', True))
        else:
            qrg_commit_bonds = bool(qrg_commit_bonds)
        if clash_hard_project is None:
            # 有 soft clash/burial 时默认每步硬推出仍穿模原子
            clash_hard_project = (clash_grad_w != 0.0 or burial_grad_w != 0.0)
        else:
            clash_hard_project = bool(clash_hard_project)
        use_clash = (clash_grad_w != 0.0 or burial_grad_w != 0.0 or clash_hard_project)
        if protein_element is None:
            protein_element = kwargs.get('protein_element', None)
        if protein_residue_id_global is None:
            protein_residue_id_global = kwargs.get('protein_residue_id_global', None)
        if protein_atom_name is None:
            protein_atom_name = kwargs.get('protein_atom_name', None)

        use_esp = (
            esp_cache is not None
            and protein_filenames is not None
            and float(esp_grad_w) != 0.0
        )
        use_ed = (
            ed_cache is not None
            and protein_filenames is not None
            and float(ed_grad_w) != 0.0
        )

        # 空腔半空间约束（子类可设 self.side_* 默认；CLI/kwargs 可覆盖）
        if side_grad_w is None:
            side_grad_w = float(getattr(self, 'side_grad_w', 0.0))
        else:
            side_grad_w = float(side_grad_w)
        if side_margin is None:
            side_margin = float(getattr(self, 'side_margin', 1.0))
        else:
            side_margin = float(side_margin)
        if side_hard_project is None:
            side_hard_project = bool(getattr(self, 'side_hard_project', False))
        else:
            side_hard_project = bool(side_hard_project)
        if side_flip_molecule is None:
            side_flip_molecule = bool(getattr(self, 'side_flip_molecule', False))
        else:
            side_flip_molecule = bool(side_flip_molecule)
        if side_project_every_step is None:
            side_project_every_step = bool(getattr(self, 'side_project_every_step', False))
        else:
            side_project_every_step = bool(side_project_every_step)

        # 采样期中心引导（PhoreGen center_prox）：训练不用。
        # 初始化仍是口袋 COM；位点只作软目标，避免位点误差硬写进坐标系。
        if center_grad_w is None:
            center_grad_w = float(getattr(self, 'center_grad_w', 0.0) or 0.0)
        else:
            center_grad_w = float(center_grad_w)
        center_guide_mode = str(center_guide_mode or 'com').lower()
        if center_guide_mode not in ('com', 'atom'):
            raise ValueError(f'center_guide_mode={center_guide_mode}, expected com|atom')
        center_guide_r_min = float(5.0 if center_guide_r_min is None else center_guide_r_min)
        if center_guide_early_steps is not None:
            center_guide_early_steps = int(center_guide_early_steps)
        if center_guide_schedule is None:
            center_guide_schedule = getattr(self, 'center_guide_schedule', None)

        want_side = (
            side_grad_w != 0.0 or side_hard_project
            or side_flip_molecule or side_project_every_step
        )
        # 有 site_prox + 自适应时：定侧默认同门控（side_follow_gate=True）；
        # --no_side_follow_gate / side_follow_gate=false 则定侧独立。
        couple_side_to_gate = (
            want_side
            and bool(getattr(self, 'side_follow_gate', True))
            and bool(getattr(self, 'site_guide_adaptive', True))
            and getattr(self, 'site_prox_model', None) is not None
        )

        if not isinstance(ligand_num_atoms, torch.Tensor):
            ligand_num_atoms = torch.tensor(ligand_num_atoms, device=device, dtype=torch.long)
        ligand_edge_index, ligand_edge_batch = make_edge_data(ligand_num_atoms, device=device)
        n_node_all = len(batch_ligand)
        n_edge_all = len(ligand_edge_batch)

        # 位点引导目标 / 门控：在 center_pos 前用原始坐标（不改 init）
        site_orig = None
        if center_grad_w != 0.0 or couple_side_to_gate:
            resolved = self._resolve_site_prox_centers(
                protein_pos, protein_v, batch_protein, num_graphs,
                guide_site_centers=guide_site_centers,
                esp_cache=esp_cache,
                protein_filenames=protein_filenames,
                protein_residue_id_global=protein_residue_id_global,
                protein_atom_name=protein_atom_name,
                **kwargs,
            )
            if center_grad_w != 0.0:
                site_orig = resolved
            if couple_side_to_gate:
                gate = getattr(self, '_site_prox_gate', None)
                guide_on = (
                    gate is not None
                    and float(gate.sum().item()) >= 0.5
                )
                if not guide_on:
                    side_flip_molecule = False
                    side_hard_project = False
                    side_project_every_step = False
                    side_grad_w = 0.0

        hotspots_orig = None
        hotspot_assign = None
        if hotspot_k > 0:
            hotspots_orig, hotspot_assign = self._take_hotspot_bank(
                protein_pos, protein_v, batch_protein, num_graphs,
                k=hotspot_k,
                protein_residue_id_global=protein_residue_id_global,
                protein_atom_name=protein_atom_name,
                protein_filenames=protein_filenames,
                esp_cache=esp_cache,
            )

        use_side = (
            (side_grad_w != 0.0 or side_hard_project
             or side_flip_molecule or side_project_every_step)
            and hasattr(self, 'build_cavity_planes')
        )

        # 空腔平面：center_pos 前用原始坐标（门控关则跳过）
        cavity_pc = cavity_n = None
        if use_side:
            cavity_pc, cavity_n = self.build_cavity_planes(
                protein_pos, batch_protein,
                protein_filenames=protein_filenames,
                esp_cache=esp_cache,
                num_graphs=num_graphs,
            )

        # 初始化：默认口袋 COM（原版）；子类可覆盖 compute_sample_init_centers
        # 注意：site_prox 路径不要挂 compute_sample_init_centers，否则会变成位点系 init
        if hasattr(self, 'compute_sample_init_centers'):
            pos_center = self.compute_sample_init_centers(
                protein_pos, protein_v, batch_protein,
                batch_ligand=batch_ligand,
                protein_residue_id_global=kwargs.get('protein_residue_id_global'),
                protein_atom_name=kwargs.get('protein_atom_name'),
                protein_filenames=protein_filenames,
                esp_cache=esp_cache,
            )
        else:
            pos_center = scatter_mean(protein_pos, batch_protein, dim=0)
        batch_center_pos = pos_center[batch_ligand]
        init_std = float(getattr(self, 'vote_init_noise', 1.0))
        init_ligand_pos = batch_center_pos + init_std * torch.randn_like(batch_center_pos)

        if use_side and cavity_pc is not None:
            from utils.cavity_side_constraint import (
                flip_molecule_if_wrong_side, project_to_cavity_side,
            )
            if side_flip_molecule:
                init_ligand_pos = flip_molecule_if_wrong_side(
                    init_ligand_pos, batch_ligand, cavity_pc, cavity_n, num_graphs)
            if side_hard_project or side_project_every_step:
                init_ligand_pos = project_to_cavity_side(
                    init_ligand_pos, batch_ligand, cavity_pc, cavity_n, margin=side_margin)

        uniform_logits = torch.zeros(len(batch_ligand), self.num_classes).to(device)
        init_ligand_v = log_sample_categorical(uniform_logits)

        ligand_edge_init = self.edge_transition.sample_init(n_edge_all)
        init_types, h_edge_init, log_edge_type = ligand_edge_init

        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)

        # 引导目标是 VoteNet 的单个位点，与 ligand_xt 同一坐标系。
        # 多峰热点只记占有率，不改这个目标。
        site_centered = None
        if site_orig is not None:
            site_centered = site_orig - offset
        
        pos_traj_ori, v_traj_ori, edge_traj_ori = [], [], []
        exp_traj, exp_atom_traj = [], []
        v1_pred_traj, vt_pred_traj = [], []
        ligand_xt, ligand_v = init_ligand_pos, init_ligand_v
        h_edge = init_types

        init_ligand_v_onehot = F.one_hot(ligand_v, self.num_classes).float()
        ligand_vt_logits = init_ligand_v_onehot

        # ligand_v / h_edge are discrete class indices (1D); do not use .shape[-1] as feature dim
        v_traj = torch.zeros(num_steps + 1, n_node_all, dtype=torch.long, device=device)
        pos_traj = torch.zeros([num_steps+1, n_node_all, 3], dtype=ligand_xt.dtype).to(device)
        edge_traj = torch.zeros(num_steps + 1, n_edge_all, dtype=torch.long, device=device)

        v_traj[0] = ligand_v
        pos_traj[0] = ligand_xt
        edge_traj[0] = h_edge
        
        # time sequence
        time_seq = list(reversed(range(0, 50)))
        delta_t = 1/50
        n_loop = len(time_seq)
        if center_guide_schedule:
            guide_table = []
            for seg in center_guide_schedule:
                if isinstance(seg, dict):
                    n_seg = int(seg.get('steps', 0))
                    mode_seg = str(seg.get('mode', 'com') or 'com').lower()
                    w_seg = float(seg.get('w', center_grad_w))
                else:
                    n_seg, mode_seg, w_seg = int(seg[0]), str(seg[1]).lower(), float(seg[2])
                guide_table.extend([(mode_seg, w_seg)] * n_seg)
            if len(guide_table) < n_loop:
                guide_table.extend([('none', 0.0)] * (n_loop - len(guide_table)))
            guide_table = guide_table[:n_loop]
        else:
            guide_table = None

        for step_i, i in enumerate(tqdm(time_seq, desc='sampling', total=len(time_seq))):
            if guide_table is not None:
                mode_i, w_i = guide_table[step_i]
                apply_center = (
                    site_centered is not None
                    and mode_i not in ('none', 'off', '0')
                    and float(w_i) != 0.0
                )
            else:
                mode_i = center_guide_mode
                w_i = center_grad_w
                apply_center = (
                    center_grad_w != 0.0
                    and site_centered is not None
                    and (center_guide_early_steps is None or step_i < center_guide_early_steps)
                )
            side_grad = torch.zeros_like(ligand_xt)
            clash_grad = torch.zeros_like(ligand_xt)
            mmff_grad = torch.zeros_like(ligand_xt)
            ed_grad = torch.zeros_like(ligand_xt)
            with torch.enable_grad():
                t = torch.full(size=(num_graphs,), fill_value=int(delta_t * i * 1000), dtype=torch.long, device=device)
                ligand_xt = ligand_xt.detach().requires_grad_(True)
                ligand_v_onehot = F.one_hot(ligand_v, self.num_classes).float().detach().requires_grad_(True)
                ligand_e_onehot = F.one_hot(h_edge, self.num_edge_types).float().detach().requires_grad_(True)
                preds = self(
                    protein_pos=protein_pos,
                    protein_v=protein_v,
                    batch_protein=batch_protein,

                    init_ligand_pos=ligand_xt,
                    init_ligand_v=ligand_v_onehot,
                    batch_ligand=batch_ligand,

                    ligand_edge_feat=ligand_e_onehot,
                    ligand_edge_index=ligand_edge_index, 
                    ligand_edge_batch=ligand_edge_batch,

                    time_step=t,
                    protein_element=protein_element,
                    protein_residue_id_global=protein_residue_id_global,
                    protein_atom_name=protein_atom_name,
                )
                
                x1_from_e = preds['pred_ligand_pos']
                v1_from_e = preds['pred_ligand_v']
                pred_affinity = preds['final_affinity_pred']

                pred_bond = None
                if self.bond_diffusion:
                    pred_bond = preds['pred_bond']

                log_p_y_posterior = self.log_p_y_posterior(pred_affinity, 1)
                pos_guidance = torch.autograd.grad(log_p_y_posterior, ligand_xt, grad_outputs=torch.ones_like(log_p_y_posterior),retain_graph=True)[0]
                v_guidance = torch.autograd.grad(log_p_y_posterior, ligand_v_onehot, grad_outputs=torch.ones_like(log_p_y_posterior),retain_graph=True)[0]
                edge_guidence = None
                if self.bond_diffusion and edge_grad_w != 0:
                    edge_guidence = torch.autograd.grad(log_p_y_posterior, ligand_e_onehot, grad_outputs=torch.ones_like(log_p_y_posterior),retain_graph=True)[0]

                # 静电互补引导：最小化 E=sum q*phi（在原始坐标插值）
                esp_grad = torch.zeros_like(ligand_xt)
                if use_esp:
                    from utils.esp_complementarity import (
                        soft_charges_from_v_prob, batch_esp_energies,
                    )
                    v_prob = F.softmax(ligand_vt_logits.detach(), dim=-1)
                    charge = soft_charges_from_v_prob(v_prob, mode=ligand_atom_mode)
                    pos_orig = ligand_xt + offset[batch_ligand]
                    E, valid = batch_esp_energies(
                        pos_orig, charge, batch_ligand, protein_filenames, esp_cache)
                    if valid.any():
                        E_sum = E[valid].sum()
                        esp_grad = torch.autograd.grad(
                            E_sum, ligand_xt, retain_graph=True, allow_unused=True
                        )[0]
                        if esp_grad is None:
                            esp_grad = torch.zeros_like(ligand_xt)

                # 电子云占有引导：最小化 L=-mean(rho)（原始坐标插值）
                ed_grad = torch.zeros_like(ligand_xt)
                if use_ed:
                    from utils.ed_occupancy import batch_ed_occupancy
                    pos_orig_ed = ligand_xt + offset[batch_ligand]
                    E_ed, valid_ed = batch_ed_occupancy(
                        pos_orig_ed, batch_ligand, protein_filenames, ed_cache)
                    if valid_ed.any():
                        E_ed_sum = E_ed[valid_ed].sum()
                        ed_grad = torch.autograd.grad(
                            E_ed_sum, ligand_xt, retain_graph=True, allow_unused=True
                        )[0]
                        if ed_grad is None:
                            ed_grad = torch.zeros_like(ligand_xt)

                # 空腔半空间软引导
                side_grad = torch.zeros_like(ligand_xt)
                if use_side and side_grad_w != 0.0 and cavity_pc is not None:
                    from utils.cavity_side_constraint import cavity_side_loss
                    pos_orig_side = ligand_xt + offset[batch_ligand]
                    L_side = cavity_side_loss(
                        pos_orig_side, batch_ligand, cavity_pc, cavity_n, margin=side_margin)
                    side_grad = torch.autograd.grad(
                        L_side, ligand_xt, retain_graph=True, allow_unused=True
                    )[0]
                    if side_grad is None:
                        side_grad = torch.zeros_like(ligand_xt)

                # 位点中心引导：默认拉 COM → site；center_guide_mode=atom 时逐原子
                # 拉到 r_min 球内。center_guide_early_steps 只在前 N 步生效。
                # 先按分子约化再对分子求和：batch_size=5 时每个分子的拉力与 batch_size=1 相同。
                center_grad = torch.zeros_like(ligand_xt)
                if apply_center:
                    gate = getattr(self, '_site_prox_gate', None)
                    n_graph = int(batch_ligand.max().item()) + 1
                    if mode_i == 'atom':
                        site_x = site_centered[batch_ligand]
                        dist = (ligand_xt - site_x).norm(dim=-1)
                        excess = (dist - center_guide_r_min).clamp(min=0)
                        if gate is not None and gate.numel() == n_graph:
                            excess = excess * gate.to(device=excess.device, dtype=excess.dtype)[batch_ligand]
                        L_center = scatter_mean(excess, batch_ligand, dim=0, dim_size=n_graph).sum()
                    else:
                        com = scatter_mean(ligand_xt, batch_ligand, dim=0, dim_size=n_graph)
                        dist = (com - site_centered).norm(dim=-1)
                        if gate is not None and gate.numel() == dist.numel():
                            dist = dist * gate.to(device=dist.device, dtype=dist.dtype)
                        L_center = dist.sum()
                    center_grad = torch.autograd.grad(
                        L_center, ligand_xt, retain_graph=True, allow_unused=True
                    )[0]
                    if center_grad is None:
                        center_grad = torch.zeros_like(ligand_xt)

                bond_grad = torch.zeros_like(ligand_xt)
                if use_bond_budget and self.bond_diffusion:
                    edge_oh = F.one_hot(h_edge.detach(), self.num_edge_types).float()
                    bond_loss = compute_batch_atom_prox_loss(
                        ligand_xt, batch_ligand, edge_oh,
                        ligand_edge_index, ligand_edge_batch,
                        min_d=bond_budget_min_d, max_d=bond_budget_max_d,
                    )
                    if torch.is_tensor(bond_loss) and bond_loss.requires_grad:
                        g_bond = torch.autograd.grad(
                            bond_loss, ligand_xt, retain_graph=True, allow_unused=True
                        )[0]
                        if g_bond is not None:
                            bond_grad = g_bond

                # 防穿模：配体–蛋白 soft-sphere clash + burial
                if use_clash and (clash_grad_w != 0.0 or burial_grad_w != 0.0):
                    from models.lj_physics import (
                        compute_batch_clash_burial_energy,
                        resolve_protein_atomic_numbers,
                    )
                    import utils.transforms as _trans
                    prot_z = resolve_protein_atomic_numbers(protein_v, protein_element)
                    lig_z = torch.as_tensor(
                        _trans.get_atomic_number_from_index(
                            ligand_v.detach(), mode=ligand_atom_mode),
                        device=device, dtype=torch.long,
                    )
                    E_clash = compute_batch_clash_burial_energy(
                        ligand_xt, protein_pos, batch_ligand, batch_protein,
                        lig_z, prot_z,
                        clash_grad_w=clash_grad_w,
                        burial_grad_w=burial_grad_w,
                        clash_cutoff=clash_cutoff,
                        burial_r_max=burial_r_max,
                    )
                    g = torch.autograd.grad(
                        E_clash, ligand_xt, retain_graph=True, allow_unused=True
                    )[0]
                    if g is not None:
                        if clash_grad_clip is not None and clash_grad_clip > 0:
                            gn = g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                            g = g * (clash_grad_clip / gn).clamp(max=1.0)
                        clash_grad = g

                # MMFF94 能量引导：E = MMFF94(X) + EvdW(X,Y) + EQ(X,Y)
                # 默认在预测干净构象 x1 上算能量（对齐论文 E(X̂1, Y)），再减 λ∇E
                if use_mmff and step_i >= mmff_start_step:
                    from models.mmff94_energy import mmff94_guidance_grad
                    coords = x1_from_e if mmff_target == 'pred' else ligand_xt
                    edge_type_now = h_edge if self.bond_diffusion else None
                    g_mmff, _ = mmff94_guidance_grad(
                        coords, protein_pos, batch_ligand, batch_protein,
                        ligand_v, protein_v,
                        protein_element=protein_element,
                        ligand_atom_mode=ligand_atom_mode,
                        ligand_edge_index=ligand_edge_index,
                        ligand_edge_type=edge_type_now,
                        ligand_edge_batch=ligand_edge_batch,
                        intra_w=mmff_intra_w, vdw_w=mmff_vdw_w, elec_w=mmff_elec_w,
                        pl_cutoff=mmff_cutoff, grad_clip=mmff_grad_clip,
                    )
                    if g_mmff is not None:
                        mmff_grad = g_mmff
            
            a_bar_hat = self.a_bar_hat(delta_t, t, batch_ligand)
            para_x = a_bar_hat / (2 * (self.alphas_cumprod.index_select(0, t.int())))
            
            from torch_scatter import scatter
            molecule_norms = scatter(pos_guidance.pow(2).sum(dim=1), batch_ligand, dim=0, reduce='sum').sqrt()

            vp = self.VP_field(
                x1=x1_from_e, xt=ligand_xt, t=t, delta_t=delta_t, batch_ligand=batch_ligand,
            )
            center_term = (float(w_i) if apply_center else 0.0) * center_grad
            bond_term = bond_grad
            if use_guide_budget and apply_center:
                from utils.mode_paflow import scale_to_budget
                center_term = scale_to_budget(
                    center_grad, vp, batch_ligand, guide_budget_frac,
                )
            if use_bond_budget:
                from utils.mode_paflow import scale_to_budget
                bond_term = scale_to_budget(
                    bond_grad, vp, batch_ligand, bond_budget_frac,
                )
            center_term = center_term.detach()
            bond_term = bond_term.detach()

            # 末尾窗口：可选硬锁键（argmax）；几何 QRG 可不锁键，用当前 h_edge。
            qrg_window = (
                self.bond_diffusion and qrg_last_steps > 0 and int(i) < qrg_last_steps
            )
            edge_committed = False
            if qrg_window and qrg_commit_bonds and pred_bond is not None:
                log_edge_recon = F.log_softmax(pred_bond, dim=-1)
                log_edge_type = index_to_log_onehot(h_edge, self.num_edge_types)
                log_edge_prob = self.edge_transition.q_v_posterior(
                    log_edge_recon, log_edge_type, t, ligand_edge_batch, v0_prob=True,
                )
                if edge_guidence is not None:
                    log_edge_prob = log_edge_prob + edge_grad_w * edge_guidence
                h_edge = log_edge_prob.argmax(dim=-1)
                edge_committed = True

            qrg_term = torch.zeros_like(ligand_xt)
            prot_qrg_term = torch.zeros_like(ligand_xt)
            if qrg_window and int(i) > 0 and qrg_budget_frac > 0:
                from models.lj_physics import resolve_protein_atomic_numbers
                from utils.mode_paflow import scale_to_budget
                from utils.qrg_geom import flow_corrections
                pred_next = (ligand_xt + vp * delta_t).detach()
                prot_z = resolve_protein_atomic_numbers(protein_v, protein_element)
                geo_step, prot_step = flow_corrections(
                    pred_next, batch_ligand, ligand_v, ligand_edge_index, h_edge,
                    protein_pos, batch_protein, prot_z, ligand_atom_mode,
                )
                scale = 1.0 / float(delta_t)
                qrg_term = scale_to_budget(
                    geo_step * scale, vp, batch_ligand, qrg_budget_frac,
                )
                prot_qrg_term = scale_to_budget(
                    prot_step * scale, vp, batch_ligand, qrg_budget_frac,
                )

            dx = (
                vp
                + para_x[batch_ligand].unsqueeze(1) * pos_guidance * pos_grad_w
                - float(esp_grad_w) * esp_grad
                - float(ed_grad_w) * ed_grad
                - float(side_grad_w) * side_grad
                - center_term
                - bond_term
                - clash_grad
                - float(mmff_grad_w) * mmff_grad
                + qrg_term
                + prot_qrg_term
            )
            
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            if noise:
                pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
                ligand_pos_next = (
                    ligand_xt
                    + (dx * delta_t) * nonzero_mask
                    + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(ligand_xt)
                )
            else:
                ligand_pos_next = ligand_xt + (dx * delta_t) * nonzero_mask
            ligand_xt = ligand_pos_next

            # 硬推出仍穿模的原子（默认开；--clash_grad_w 0 且关 hard 则跳过）
            if use_clash and clash_hard_project:
                from models.lj_physics import (
                    push_ligand_away_from_protein,
                    resolve_protein_atomic_numbers,
                )
                import utils.transforms as _trans
                prot_z = resolve_protein_atomic_numbers(protein_v, protein_element)
                lig_z = torch.as_tensor(
                    _trans.get_atomic_number_from_index(
                        ligand_v.detach(), mode=ligand_atom_mode),
                    device=device, dtype=torch.long,
                )
                ligand_xt = push_ligand_away_from_protein(
                    ligand_xt, protein_pos, batch_ligand, batch_protein,
                    lig_z, prot_z,
                )

            if use_side and cavity_pc is not None and (side_project_every_step or side_flip_molecule):
                from utils.cavity_side_constraint import (
                    flip_molecule_if_wrong_side, project_to_cavity_side,
                )
                pos_orig_fix = ligand_xt + offset[batch_ligand]
                if side_flip_molecule:
                    pos_orig_fix = flip_molecule_if_wrong_side(
                        pos_orig_fix, batch_ligand, cavity_pc, cavity_n, num_graphs)
                if side_project_every_step:
                    pos_orig_fix = project_to_cavity_side(
                        pos_orig_fix, batch_ligand, cavity_pc, cavity_n, margin=side_margin)
                ligand_xt = pos_orig_fix - offset[batch_ligand]
            
            # ----------------------------------- 原子类型-----------------------------------
            if (t - delta_t * 1000)[0] < 0:
                alpha_v_cumprod_hat = (
                    self.alphas_cumprod_v_prev.index_select(0, t.int())
                    - self.alphas_cumprod_v.index_select(0, t.int())
                ) / delta_t
            else:
                alpha_v_cumprod_hat = (
                    self.alphas_cumprod_v.index_select(
                        0, (t - delta_t * 1000).int()
                    )
                    - self.alphas_cumprod_v.index_select(0, t.int())
                ) / delta_t
            v1_from_e_prob = F.softmax(v1_from_e, dim=-1)
            v1_from_e_index = torch.multinomial(v1_from_e_prob, num_samples=1).squeeze(-1)
            # 将索引转换为 one-hot 编码
            v1_from_e_one_hot = F.one_hot(v1_from_e_index, num_classes=self.num_classes)
            para_v = alpha_v_cumprod_hat * (
                (1 - self.alphas_cumprod_v.index_select(0, t.int()))
                / self.alphas_cumprod_v.index_select(0, t.int())
            )

            dv = (
                (v1_from_e_one_hot - init_ligand_v_onehot)
                * alpha_v_cumprod_hat[batch_ligand][:, None]
                + para_v[batch_ligand].unsqueeze(1) * v_guidance * v_grad_w
            )
            
            ligand_logits_v_next = ligand_vt_logits + (dv * delta_t) * nonzero_mask

            ligand_vt_prob = F.softmax(ligand_logits_v_next, dim=-1)
            ligand_v = ligand_vt_prob.argmax(dim=-1)
            ligand_vt_logits = ligand_logits_v_next

            if self.bond_diffusion and not edge_committed:
                log_edge_recon = F.log_softmax(pred_bond, dim=-1)
                log_edge_type = index_to_log_onehot(h_edge, self.num_edge_types)
                log_edge_prob = self.edge_transition.q_v_posterior(
                    log_edge_recon, log_edge_type,
                    t, ligand_edge_batch, v0_prob=True,
                )
                if edge_guidence is not None:
                    log_edge_prob = log_edge_prob + edge_grad_w * edge_guidence
                h_edge = log_sample_categorical(log_edge_prob)

            v1_pred_traj.append(v1_from_e_prob.detach().cpu())
            vt_pred_traj.append(ligand_vt_prob.detach().cpu())
            ori_ligand_pos = ligand_xt + offset[batch_ligand]
            v_traj[i + 1] = ligand_v.detach()
            pos_traj[i + 1] = ori_ligand_pos.detach()
            edge_traj[i + 1] = h_edge.detach()
            pos_traj_ori.append(ori_ligand_pos.detach().cpu())
            v_traj_ori.append(ligand_v.detach().cpu())
            edge_traj_ori.append(h_edge.detach().cpu())
            if pred_affinity is not None:
                exp_traj.append(pred_affinity.detach().cpu())
                exp_atom_traj.append(preds['atom_affinity'].detach().cpu())

        ligand_x1 = ligand_xt
        ligand_v1 = ligand_v
        ligand_x1 = ligand_x1 + offset[batch_ligand]

        if use_side and side_hard_project and cavity_pc is not None:
            from utils.cavity_side_constraint import (
                flip_molecule_if_wrong_side, project_to_cavity_side,
            )
            if side_flip_molecule:
                ligand_x1 = flip_molecule_if_wrong_side(
                    ligand_x1, batch_ligand, cavity_pc, cavity_n, num_graphs)
            ligand_x1 = project_to_cavity_side(
                ligand_x1, batch_ligand, cavity_pc, cavity_n, margin=side_margin)

        if hotspots_orig is not None:
            from utils.mode_paflow import hotspot_occupancy
            occ = hotspot_occupancy(
                ligand_x1.detach(), batch_ligand, hotspots_orig, hotspot_cutoff)
            self._last_mode_record = {
                'occupancy': occ.detach().cpu(),
                'hotspots': hotspots_orig.detach().cpu(),
                'assign': hotspot_assign.detach().cpu(),
                'guide_budget_frac': guide_budget_frac,
                'bond_budget_frac': bond_budget_frac,
                'hotspot_cutoff': hotspot_cutoff,
            }

        return {
            'pred': [ligand_v1, ligand_x1, h_edge],
            'traj': [v_traj, pos_traj, edge_traj], 
            'lig_info': [ligand_num_atoms, batch_ligand, 
                         ligand_edge_index, ligand_edge_batch],
            'pos': ligand_x1,
            'v': ligand_v1,
            'edge': h_edge,
            'exp': exp_traj[-1] if len(exp_traj) else [],
            'pos_traj': pos_traj_ori,
            'v_traj': v_traj_ori,
            'edge_traj': edge_traj_ori,
            'exp_traj': exp_traj,
            'exp_atom_traj': exp_atom_traj,
            'v0_traj': v1_pred_traj,
            'vt_traj': vt_pred_traj,
            'ligand_num_atoms': ligand_num_atoms, 
            'ligand_batch': batch_ligand, 
            'ligand_edge_index': ligand_edge_index, 
            'ligand_edge_batch': ligand_edge_batch
        }

    def sample_guided_flow_VP_mmff(self, *args, mmff_grad_w=1.0, **kwargs):
        """MMFF94 能量引导采样：E = MMFF94(X) + EvdW(X,Y) + EQ(X,Y)。

        不重训；只在推理 ODE 步上减 λ∇E。默认 λ=1；λ=0 退回无 MMFF 引导。
        其余参数与 sample_guided_flow_VP 相同。
        """
        return self.sample_guided_flow_VP(*args, mmff_grad_w=mmff_grad_w, **kwargs)

    @torch.no_grad()
    def likelihood_estimation(
            self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand, time_step
    ):
        protein_pos, ligand_pos, _ = center_pos(
            protein_pos, ligand_pos, batch_protein, batch_ligand, mode='protein')
        assert (time_step == self.num_timesteps).all() or (time_step < self.num_timesteps).all()
        if (time_step == self.num_timesteps).all():
            kl_pos_prior = self.kl_pos_prior(ligand_pos, batch_ligand)
            log_ligand_v0 = index_to_log_onehot(batch_ligand, self.num_classes)
            kl_v_prior = self.kl_v_prior(log_ligand_v0, batch_ligand)
            return kl_pos_prior, kl_v_prior

        # perturb pos and v
        a = self.alphas_cumprod.index_select(0, time_step)  # (num_graphs, )
        a_pos = a[batch_ligand].unsqueeze(-1)  # (num_ligand_atoms, 1)
        pos_noise = torch.zeros_like(ligand_pos)
        pos_noise.normal_()
        # Xt = a.sqrt() * X0 + (1-a).sqrt() * eps
        ligand_pos_perturbed = a_pos.sqrt() * ligand_pos + (1.0 - a_pos).sqrt() * pos_noise  # pos_noise * std
        # Vt = a * V0 + (1-a) / K
        log_ligand_v0 = index_to_log_onehot(ligand_v, self.num_classes)
        ligand_v_perturbed, log_ligand_vt = self.q_v_sample(log_ligand_v0, time_step, batch_ligand)

        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos_perturbed,
            init_ligand_v=ligand_v_perturbed,
            batch_ligand=batch_ligand,
            time_step=time_step
        )

        pred_ligand_pos, pred_ligand_v = preds['pred_ligand_pos'], preds['pred_ligand_v']
        if self.model_mean_type == 'C0':
            pos_model_mean = self.q_pos_posterior(
                x0=pred_ligand_pos, xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        else:
            raise ValueError

        # atom type
        log_ligand_v_recon = F.log_softmax(pred_ligand_v, dim=-1)
        log_v_model_prob = self.q_v_posterior(log_ligand_v_recon, log_ligand_vt, time_step, batch_ligand)
        log_v_true_prob = self.q_v_posterior(log_ligand_v0, log_ligand_vt, time_step, batch_ligand)

        # t = [T-1, ... , 0]
        kl_pos = self.compute_pos_Lt(pos_model_mean=pos_model_mean, x0=ligand_pos,
                                     xt=ligand_pos_perturbed, t=time_step, batch=batch_ligand)
        kl_v = self.compute_v_Lt(log_v_model_prob=log_v_model_prob, log_v0=log_ligand_v0,
                                 log_v_true_prob=log_v_true_prob, t=time_step, batch=batch_ligand)
        return kl_pos, kl_v

    @torch.no_grad()
    def fetch_embedding(self, protein_pos, protein_v, batch_protein, ligand_pos, ligand_v, batch_ligand):
        preds = self(
            protein_pos=protein_pos,
            protein_v=protein_v,
            batch_protein=batch_protein,

            init_ligand_pos=ligand_pos,
            init_ligand_v=ligand_v,
            batch_ligand=batch_ligand,
            fix_x=True
        )
        return preds
    
    @torch.no_grad()
    def sample_flow_VP(self, protein_pos, protein_v, batch_protein,
                         init_ligand_pos, init_ligand_v, batch_ligand,
                         num_steps=None, center_pos_mode=None, pos_only=False, noise=False):

        if num_steps is None:
            num_steps = self.num_timesteps
        num_graphs = batch_protein.max().item() + 1

        protein_pos, init_ligand_pos, offset = center_pos(
            protein_pos, init_ligand_pos, batch_protein, batch_ligand, mode=center_pos_mode)

        pos_traj, v_traj = [], []
        v1_pred_traj, vt_pred_traj = [], []
        ligand_xt, ligand_vt = init_ligand_pos, init_ligand_v
        # ligand_vt_onehot = (torch.ones(len(batch_ligand), self.num_classes) * (1 / self.num_classes)).to(protein_pos.device)
        init_ligand_v_onehot = F.one_hot(ligand_vt, self.num_classes)
        ligand_vt_logits = init_ligand_v_onehot
        # time sequence
        # time_seq = list(reversed(range(self.num_timesteps - num_steps, self.num_timesteps)))
        time_seq = list(reversed(range(0, 100)))
        # delta_t = 0.001
        delta_t = 0.01
        for i in tqdm(time_seq, desc='sampling', total=len(time_seq)):
            t = torch.full(size=(num_graphs,), fill_value=delta_t*i*1000, dtype=torch.long, device=protein_pos.device)
            ligand_vt = F.one_hot(ligand_vt, self.num_classes).float()
            preds = self(
                protein_pos=protein_pos,
                protein_v=protein_v,
                batch_protein=batch_protein,

                ligand_xt=ligand_xt,
                ligand_vt=ligand_vt,
                batch_ligand=batch_ligand,
                time_step=t
            )
            # Compute posterior mean and variance
            # pos0_from_e = preds['pred_ligand_pos']
            # v0_from_e = preds['pred_ligand_v']
            x1_from_e = preds['pred_ligand_pos']
            v1_from_e = preds['pred_ligand_v']

            dx = self.VP_field(x1=x1_from_e, xt=ligand_xt, t=t, delta_t = delta_t, batch_ligand=batch_ligand)
            nonzero_mask = (1 - (t == 0).float())[batch_ligand].unsqueeze(-1)
            if noise:
                pos_log_variance = extract(self.posterior_logvar, t, batch_ligand)
                ligand_pos_next = ligand_xt + (dx * delta_t) * nonzero_mask + nonzero_mask * (0.5 * pos_log_variance).exp() * torch.randn_like(
                ligand_xt)
            else:
                ligand_pos_next = ligand_xt + (dx * delta_t) * nonzero_mask
            ligand_xt = ligand_pos_next
            
            if (t-delta_t*1000)[0] < 0:
                alpha_v_cumprod_hat = (self.alphas_cumprod_v_prev.index_select(0, t.int()) - self.alphas_cumprod_v.index_select(0, t.int()))/delta_t
            else:
                alpha_v_cumprod_hat = (self.alphas_cumprod_v.index_select(0, (t-delta_t*1000).int()) - self.alphas_cumprod_v.index_select(0, t.int()))/delta_t
            v1_from_e_prob = F.softmax(v1_from_e, dim=-1)
            v1_from_e_index = torch.multinomial(v1_from_e_prob, num_samples=1).squeeze(-1)
            # 将索引转换为 one-hot 编码
            v1_from_e_one_hot = F.one_hot(v1_from_e_index, num_classes=self.num_classes)

            dv = (v1_from_e_one_hot - init_ligand_v_onehot) * alpha_v_cumprod_hat[batch_ligand][:, None]

            ligand_logits_v_next = ligand_vt_logits + (dv * delta_t) * nonzero_mask

            ligand_vt_prob = F.softmax(ligand_logits_v_next, dim=-1)
            ligand_v_next = ligand_vt_prob.argmax(dim=-1)
            ligand_vt = ligand_v_next
            ligand_vt_logits = ligand_logits_v_next
            
            ori_ligand_pos = ligand_xt + offset[batch_ligand]
            pos_traj.append(ori_ligand_pos.clone().cpu())
            v_traj.append(ligand_vt.clone().cpu())

        ligand_x1 = ligand_xt
        ligand_v1 = ligand_vt
        ligand_x1 = ligand_x1 + offset[batch_ligand]
        return {
            'pos': ligand_x1,
            'v': ligand_v1,
            'pos_traj': pos_traj,
            'v_traj': v_traj,
        }
    
    

class AtomCountPredictor(nn.Module):

    def __init__(self, dropout_rate=0.2):

        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(4, 128),    # input
            nn.BatchNorm1d(128),  
            ShiftedSoftplus(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            ShiftedSoftplus(),
            nn.Dropout(dropout_rate),
            
            nn.Linear(256, 128),
            ShiftedSoftplus(),
            
            nn.Linear(128, 1)    # output
        )
    
    def forward(self, x):
        return self.fc(x)
    
    def get_loss(self, pred, target):

        criterion = nn.CrossEntropyLoss()
        loss = criterion(pred, target)
        return loss


def extract(coef, t, batch):
    out = coef[t][batch]
    return out.unsqueeze(-1)
