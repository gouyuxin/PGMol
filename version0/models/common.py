import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import knn_graph
from torch_scatter import scatter, scatter_max, scatter_min


class GaussianSmearing(nn.Module):
    def __init__(self, start=0.0, stop=5.0, num_gaussians=50, fixed_offset=True):
        super(GaussianSmearing, self).__init__()
        self.start = start
        self.stop = stop
        self.num_gaussians = num_gaussians
        if fixed_offset:
            # customized offset
            offset = torch.tensor([0, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8, 9, 10])
        else:
            offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2
        self.register_buffer('offset', offset)

    def __repr__(self):
        return f'GaussianSmearing(start={self.start}, stop={self.stop}, num_gaussians={self.num_gaussians})'

    def forward(self, dist):
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(dist, 2))


class AngleExpansion(nn.Module):
    def __init__(self, start=1.0, stop=5.0, half_expansion=10):
        super(AngleExpansion, self).__init__()
        l_mul = 1. / torch.linspace(stop, start, half_expansion)
        r_mul = torch.linspace(start, stop, half_expansion)
        coeff = torch.cat([l_mul, r_mul], dim=-1)
        self.register_buffer('coeff', coeff)

    def forward(self, angle):
        return torch.cos(angle.view(-1, 1) * self.coeff.view(1, -1))


class Swish(nn.Module):
    def __init__(self):
        super(Swish, self).__init__()
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return x * torch.sigmoid(self.beta * x)


NONLINEARITIES = {
    "tanh": nn.Tanh(),
    "relu": nn.ReLU(),
    "softplus": nn.Softplus(),
    "elu": nn.ELU(),
    "swish": Swish(),
    'silu': nn.SiLU()
}


class MLP(nn.Module):
    """MLP with the same hidden dim across all layers."""

    def __init__(self, in_dim, out_dim, hidden_dim, num_layer=2, norm=True, act_fn='relu', act_last=False):
        super().__init__()
        layers = []
        for layer_idx in range(num_layer):
            if layer_idx == 0:
                layers.append(nn.Linear(in_dim, hidden_dim))
            elif layer_idx == num_layer - 1:
                layers.append(nn.Linear(hidden_dim, out_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
            if layer_idx < num_layer - 1 or act_last:
                if norm:
                    layers.append(nn.LayerNorm(hidden_dim))
                layers.append(NONLINEARITIES[act_fn])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def outer_product(*vectors):
    for index, vector in enumerate(vectors):
        if index == 0:
            out = vector.unsqueeze(-1)
        else:
            out = out * vector.unsqueeze(1)
            # 空边 (N=0) 时 view(N, -1) 会因 -1 不确定而报错；用显式展平
            out = out.flatten(start_dim=1).unsqueeze(-1)
    return out.squeeze()


def get_h_dist(dist_metric, hi, hj):
    if dist_metric == 'euclidean':
        h_dist = torch.sum((hi - hj) ** 2, -1, keepdim=True)
        return h_dist
    elif dist_metric == 'cos_sim':
        hi_norm = torch.norm(hi, p=2, dim=-1, keepdim=True)
        hj_norm = torch.norm(hj, p=2, dim=-1, keepdim=True)
        h_dist = torch.sum(hi * hj, -1, keepdim=True) / (hi_norm * hj_norm)
        return h_dist, hj_norm


def get_r_feat(r, r_exp_func, node_type=None, edge_index=None, mode='basic'):
    if mode == 'origin':
        r_feat = r
    elif mode == 'basic':
        r_feat = r_exp_func(r)
    elif mode == 'sparse':
        src, dst = edge_index
        nt_src = node_type[src]  # [n_edges, 8]
        nt_dst = node_type[dst]
        r_exp = r_exp_func(r)
        r_feat = outer_product(nt_src, nt_dst, r_exp)
    else:
        raise ValueError(mode)
    return r_feat


# def compose_context(h_protein, h_ligand, pos_protein, pos_ligand, batch_protein, batch_ligand):
#     # previous version has problems when ligand atom types are fixed
#     # (due to sorting randomly in case of same element)

#     batch_ctx = torch.cat([batch_protein, batch_ligand], dim=0)
#     # sort_idx = batch_ctx.argsort()
#     sort_idx = torch.sort(batch_ctx, stable=True).indices

#     mask_ligand = torch.cat([
#         torch.zeros([batch_protein.size(0)], device=batch_protein.device).bool(),
#         torch.ones([batch_ligand.size(0)], device=batch_ligand.device).bool(),
#     ], dim=0)[sort_idx]

#     batch_ctx = batch_ctx[sort_idx]
#     h_ctx = torch.cat([h_protein, h_ligand], dim=0)[sort_idx]  # (N_protein+N_ligand, H)
#     pos_ctx = torch.cat([pos_protein, pos_ligand], dim=0)[sort_idx]  # (N_protein+N_ligand, 3)

#     return h_ctx, pos_ctx, batch_ctx, mask_ligand


def find_index_after_sorting(size_all, size_p, size_l, sort_idx, device):
    ligand_index_in_ctx = torch.zeros(size_all, device=device)
    ligand_index_in_ctx[size_p:size_p + size_l] = torch.arange(1, size_l + 1, device=device)
    ligand_index_in_ctx = torch.sort(ligand_index_in_ctx[sort_idx], stable=True).indices[-size_l:]
    ligand_index_in_ctx = ligand_index_in_ctx.to(device)

    phore_index_in_ctx = torch.zeros(size_all, device=device)
    phore_index_in_ctx[:size_p] = torch.arange(1, size_p + 1, device=device)
    phore_index_in_ctx = torch.sort(phore_index_in_ctx[sort_idx], stable=True).indices[-size_p:]
    phore_index_in_ctx = phore_index_in_ctx.to(device)
    return phore_index_in_ctx, ligand_index_in_ctx


def compose_context(h_protein, h_ligand, pos_protein, pos_ligand, batch_protein, batch_ligand):
    # previous version has problems when ligand atom types are fixed
    # (due to sorting randomly in case of same element)

    batch_ctx = torch.cat([batch_protein, batch_ligand], dim=0)
    # sort_idx = batch_ctx.argsort()
    sort_idx = torch.sort(batch_ctx, stable=True).indices

    mask_ligand = torch.cat([
        torch.zeros([batch_protein.size(0)], device=batch_protein.device).bool(),
        torch.ones([batch_ligand.size(0)], device=batch_ligand.device).bool(),
    ], dim=0)[sort_idx]

    batch_ctx = batch_ctx[sort_idx]
    h_ctx = torch.cat([h_protein, h_ligand], dim=0)[sort_idx]  # (N_protein+N_ligand, H)
    pos_ctx = torch.cat([pos_protein, pos_ligand], dim=0)[sort_idx]  # (N_protein+N_ligand, 3)

    protein_index_in_ctx, ligand_index_in_ctx = find_index_after_sorting(
        len(h_ctx), len(h_protein), len(h_ligand), sort_idx, batch_protein.device)
    return h_ctx, pos_ctx, batch_ctx, mask_ligand, protein_index_in_ctx, ligand_index_in_ctx


def compose_context_bond(h_protein, h_ligand, pos_protein, pos_ligand, batch_protein, batch_ligand):
    batch_ctx = torch.cat([batch_protein, batch_ligand], dim=0)
    sort_idx = torch.sort(batch_ctx, stable=True).indices

    mask_ligand = torch.cat([
        torch.zeros([batch_protein.size(0)], device=batch_protein.device).bool(),
        torch.ones([batch_ligand.size(0)], device=batch_ligand.device).bool(),
    ], dim=0)[sort_idx]

    batch_ctx = batch_ctx[sort_idx]
    h_ctx = torch.cat([h_protein, h_ligand], dim=0)[sort_idx]
    pos_ctx = torch.cat([pos_protein, pos_ligand], dim=0)[sort_idx]

    protein_index_in_ctx, ligand_index_in_ctx = find_index_after_sorting(
        len(h_ctx), len(h_protein), len(h_ligand), sort_idx, batch_protein.device)
    return h_ctx, pos_ctx, batch_ctx, mask_ligand, protein_index_in_ctx, ligand_index_in_ctx


def get_edge_accuracy(edge_true, edge_recon, batch):
    not_match = (edge_recon.softmax(dim=-1).argmax(dim=-1) != edge_true).float()
    not_match_batch = (scatter(not_match, batch) == 0).int().sum().item()
    num_graphs = batch.unique().numel()
    return not_match_batch / num_graphs


# class AngularEncoding(nn.Module):
#     def __init__(self, num_funcs=3):
#         super().__init__()
#         self.num_funcs = num_funcs
#         self.register_buffer('freq_bands', 2.0 ** torch.arange(num_funcs))

#     def forward(self, x):
#         out = []
#         for freq in self.freq_bands:
#             out.append(torch.sin(x * freq))
#             out.append(torch.cos(x * freq))
#         return torch.cat(out, dim=-1)
class AngularEncoding(nn.Module):

    def __init__(self, num_funcs=3):
        super().__init__()
        self.num_funcs = num_funcs
        self.register_buffer('freq_bands', torch.FloatTensor(
            [i+1 for i in range(num_funcs)] + [1./(i+1) for i in range(num_funcs)]
        ))

    def get_out_dim(self, in_dim):
        return in_dim * (1 + 2*2*self.num_funcs)

    def forward(self, x):
        """
        Args:
            x:  (E, ).
        """
        x = x.unsqueeze(-1)  # (E, 1)
        code = torch.cat([x, torch.sin(x * self.freq_bands), torch.cos(x * self.freq_bands)], dim=-1)   # (E, 4f+1)

        return code

def get_direction_feat(x, phore_norm, edge_index, mask_ligand, batch):
    src, dst = edge_index
    vec_1 = x[src]
    vec_2 = x[dst]
    vec_3 = x[src] - x[dst]
    dot_1 = (vec_1 * vec_2).sum(-1, keepdim=True)
    dot_2 = (vec_1 * vec_3).sum(-1, keepdim=True)
    dot_3 = (vec_2 * vec_3).sum(-1, keepdim=True)
    return torch.cat([dot_1, dot_2, dot_3], dim=-1)


def qd_loss(y_true, y_l, y_u, a=0.05, s=160, nd=15, factor=1, epsilon=1e-12, mode='soft'):
    # captured samples
    n = y_true.shape[0]

    k_u_h = torch.relu(torch.sign(y_u - y_true))
    k_l_h = torch.relu(torch.sign(y_true - y_l))

    # soft uses sigmoid fn
    k_u_s = torch.sigmoid((y_u - y_true) * s)
    k_l_s = torch.sigmoid((y_true - y_l) * s)

    k_s = k_u_s * k_l_s
    k_h = k_u_h * k_l_h

    # combine for loss fn
    MPIW_c = torch.sum((y_u - y_l) * k_h) / (torch.sum(k_h) + epsilon) * factor
    PICP = torch.mean(k_s) if mode == 'soft' else torch.mean(k_h)

    # QD Loss
    loss = MPIW_c + (torch.relu((1-a) - PICP) ** 2) * (n ** 0.5) * nd
    return loss

def get_node_accuracy(h_true, h_recon, batch):
    ## compute the number of molecules in each batch with exactly the right atom type
    not_match = (h_recon.softmax(dim=-1).argmax(dim=-1) != h_true).float()
    not_match_batch = (scatter(not_match, batch) == 0).int().sum().item()
    num_graphs = batch.unique().numel()
    return not_match_batch / num_graphs


def get_edge_accuracy(edge_true, edge_recon, batch):
    ## compute the number of molecules in each batch with exactly the right bond type
    not_match = (edge_recon.softmax(dim=-1).argmax(dim=-1) != edge_true).float()
    not_match_batch = (scatter(not_match, batch) == 0).int().sum().item()
    num_graphs = batch.unique().numel()
    return not_match_batch / num_graphs


def compose_context_prop(h_protein, h_ligand, pos_protein, pos_ligand, batch_protein, batch_ligand):
    batch_ctx = torch.cat([batch_protein, batch_ligand], dim=0)
    sort_idx = batch_ctx.argsort()

    mask_protein = torch.cat([
        torch.ones([batch_protein.size(0)], device=batch_protein.device).bool(),
        torch.zeros([batch_ligand.size(0)], device=batch_ligand.device).bool(),
    ], dim=0)[sort_idx]

    batch_ctx = batch_ctx[sort_idx]
    h_ctx = torch.cat([h_protein, h_ligand], dim=0)[sort_idx]       # (N_protein+N_ligand, H)
    pos_ctx = torch.cat([pos_protein, pos_ligand], dim=0)[sort_idx]  # (N_protein+N_ligand, 3)

    return h_ctx, pos_ctx, batch_ctx

def compose_context_chem( h_ligand, pos_ligand, batch_ligand):
    batch_ctx = torch.cat([batch_ligand], dim=0)
    sort_idx = batch_ctx.argsort()

    batch_ctx = batch_ctx[sort_idx]
    h_ctx = torch.cat([h_ligand], dim=0)[sort_idx]       
    pos_ctx = torch.cat([pos_ligand], dim=0)[sort_idx]  

    return h_ctx, pos_ctx, batch_ctx


class ShiftedSoftplus(nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = torch.log(torch.tensor(2.0)).item()

    def forward(self, x):
        return F.softplus(x) - self.shift


def hybrid_edge_connection(ligand_pos, protein_pos, k, ligand_index, protein_index):
    # fully-connected for ligand atoms
    dst = torch.repeat_interleave(ligand_index, len(ligand_index))
    src = ligand_index.repeat(len(ligand_index))
    mask = dst != src
    dst, src = dst[mask], src[mask]
    ll_edge_index = torch.stack([src, dst])

    # knn for ligand-protein edges
    ligand_protein_pos_dist = torch.unsqueeze(ligand_pos, 1) - torch.unsqueeze(protein_pos, 0)
    ligand_protein_pos_dist = torch.norm(ligand_protein_pos_dist, p=2, dim=-1)
    knn_p_idx = torch.topk(ligand_protein_pos_dist, k=k, largest=False, dim=1).indices
    knn_p_idx = protein_index[knn_p_idx]
    knn_l_idx = torch.unsqueeze(ligand_index, 1)
    knn_l_idx = knn_l_idx.repeat(1, k)
    pl_edge_index = torch.stack([knn_p_idx, knn_l_idx], dim=0)
    pl_edge_index = pl_edge_index.view(2, -1)
    return ll_edge_index, pl_edge_index


def batch_hybrid_edge_connection(x, k, mask_ligand, batch, add_p_index=False):
    batch_size = batch.max().item() + 1
    batch_ll_edge_index, batch_pl_edge_index, batch_p_edge_index = [], [], []
    with torch.no_grad():
        for i in range(batch_size):
            ligand_index = ((batch == i) & (mask_ligand == 1)).nonzero()[:, 0]
            protein_index = ((batch == i) & (mask_ligand == 0)).nonzero()[:, 0]
            ligand_pos, protein_pos = x[ligand_index], x[protein_index]
            ll_edge_index, pl_edge_index = hybrid_edge_connection(
                ligand_pos, protein_pos, k, ligand_index, protein_index)
            batch_ll_edge_index.append(ll_edge_index)
            batch_pl_edge_index.append(pl_edge_index)
            if add_p_index:
                all_pos = torch.cat([protein_pos, ligand_pos], 0)
                p_edge_index = knn_graph(all_pos, k=k, flow='source_to_target')
                p_edge_index = p_edge_index[:, p_edge_index[1] < len(protein_pos)]
                p_src, p_dst = p_edge_index
                all_index = torch.cat([protein_index, ligand_index], 0)
                p_edge_index = torch.stack([all_index[p_src], all_index[p_dst]], 0)
                batch_p_edge_index.append(p_edge_index)

    if add_p_index:
        edge_index = [torch.cat([ll, pl, p], -1) for ll, pl, p in zip(
            batch_ll_edge_index, batch_pl_edge_index, batch_p_edge_index)]
    else:
        edge_index = [torch.cat([ll, pl], -1) for ll, pl in zip(batch_ll_edge_index, batch_pl_edge_index)]
    edge_index = torch.cat(edge_index, -1)
    return edge_index


def make_global_residue_id(local_residue_id: torch.Tensor, batch_id: torch.Tensor) -> torch.Tensor:
    """
    Convert per-graph residue ids to a single global 1D id space within a batch.

    Args:
        local_residue_id: (N,) int tensor, residue index within each graph (typically starts from 0).
        batch_id: (N,) int tensor, graph id for each atom.

    Returns:
        (N,) int tensor, unique residue id across the whole batch.
    """
    if local_residue_id.numel() == 0:
        return local_residue_id

    # num_res[g] = max(local_residue_id in graph g) + 1
    max_per_graph, _ = scatter_max(local_residue_id, batch_id, dim=0)
    num_res_per_graph = max_per_graph + 1

    # offsets[g] = sum_{k<g} num_res[k]
    offsets = torch.cumsum(num_res_per_graph, dim=0) - num_res_per_graph
    return local_residue_id + offsets[batch_id]


def add_batch_global_protein_residue_id(batch):
    """
    Attach `protein_residue_id_global` onto a PyG batch if possible.
    This is optional sugar for downstream modules; it does not affect existing code paths.
    """
    if hasattr(batch, 'protein_atom_to_residue') and hasattr(batch, 'protein_element_batch'):
        batch.protein_residue_id_global = make_global_residue_id(
            batch.protein_atom_to_residue.long(),
            batch.protein_element_batch.long(),
        )
    return batch

# ---- interaction pair builders (from DMDiff_PhoreGen) ----
def build_atom_pair_nodes(
    protein_pos: torch.Tensor,
    ligand_pos: torch.Tensor,
    batch_protein: torch.Tensor,
    batch_ligand: torch.Tensor,
    cutoff: float = 6.0,
    top_k=None,
):
    """
    Build atom-level interaction *pair-nodes* within each graph in the batch.

    Each node represents a (ligand_atom, protein_atom) pair whose distance <= cutoff.

    Returns:
        atomi:      (N_pairs,) long tensor, ligand atom indices in the original atom list
        atomj:      (N_pairs,) long tensor, protein atom indices in the original atom list
        posi:       (N_pairs, 3) ligand atom coordinates (from ligand_pos)
        posj:       (N_pairs, 3) protein atom coordinates
        dis:        (N_pairs,) pairwise distances
        pair_batch: (N_pairs,) long tensor, graph id (0..B-1) for each pair-node
    """
    device = protein_pos.device
    cutoff2 = cutoff ** 2
    batch_size = int(batch_protein.max().item()) + 1 if batch_protein.numel() > 0 else 0

    pair_atomi = []
    pair_atomj = []
    pair_posi = []
    pair_posj = []
    pair_dis = []
    pair_batch = []

    for g in range(batch_size):
        l_mask = batch_ligand == g
        p_mask = batch_protein == g
        if not l_mask.any() or not p_mask.any():
            continue

        l_idx = l_mask.nonzero(as_tuple=False).view(-1)
        p_idx = p_mask.nonzero(as_tuple=False).view(-1)
        l = ligand_pos[l_idx]
        p = protein_pos[p_idx]

        # all ligand–protein distances within graph g
        diff = l.unsqueeze(1) - p.unsqueeze(0)  # [Nl_g, Np_g, 3]
        dist2 = (diff * diff).sum(-1)          # [Nl_g, Np_g]

        # mask out pairs beyond cutoff
        dist2_masked = dist2.clone()
        dist2_masked[dist2_masked > cutoff2] = float("inf")

        if top_k is not None and top_k > 0:
            # per ligand atom, keep at most top_k closest protein atoms within cutoff
            # invalid positions (inf) will be sent to the end; we then mask them out
            dist_k, idx_k = torch.topk(
                dist2_masked, k=min(top_k, p_idx.numel()), dim=1, largest=False
            )  # [Nl_g, K]
            valid = dist_k < float("inf")
            if not valid.any():
                continue
            li_rel, k_rel = valid.nonzero(as_tuple=True)
            pj_rel = idx_k[li_rel, k_rel]
        else:
            # keep all pairs within cutoff
            mask = dist2 <= cutoff2
            if not mask.any():
                continue
            li_rel, pj_rel = mask.nonzero(as_tuple=True)  # relative indices

        cur_atomi = l_idx[li_rel]
        cur_atomj = p_idx[pj_rel]
        cur_posi = ligand_pos[cur_atomi]
        cur_posj = protein_pos[cur_atomj]
        cur_dis = (cur_posi - cur_posj).norm(dim=-1)
        cur_batch = torch.full_like(cur_dis, g, dtype=torch.long)

        pair_atomi.append(cur_atomi)
        pair_atomj.append(cur_atomj)
        pair_posi.append(cur_posi)
        pair_posj.append(cur_posj)
        pair_dis.append(cur_dis)
        pair_batch.append(cur_batch)

    if len(pair_atomi) == 0:
        return (
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, 3, dtype=protein_pos.dtype, device=device),
            torch.empty(0, 3, dtype=protein_pos.dtype, device=device),
            torch.empty(0, dtype=protein_pos.dtype, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )

    atomi = torch.cat(pair_atomi, dim=0)
    atomj = torch.cat(pair_atomj, dim=0)
    posi = torch.cat(pair_posi, dim=0)
    posj = torch.cat(pair_posj, dim=0)
    dis = torch.cat(pair_dis, dim=0)
    pair_batch = torch.cat(pair_batch, dim=0)

    return atomi, atomj, posi, posj, dis, pair_batch


def build_pair_edges_from_graphpep(atomi, atomj, posi, posj, include_pocket_edges=True):
    """
    Build edges between pair-nodes following GraphPep's rule:
      - 始终：共享 atomi（同一配体原子）的不同 pair 节点连边
      - 可选：共享 atomj（同一口袋原子/残基）的不同 pair 节点连边
        （include_pocket_edges 控制；旧 GraphPep / 默认 True）

    Args:
        atomi: (N_pairs,) long tensor
        atomj: (N_pairs,) long tensor
        posi:  (N_pairs, 3) tensor
        posj:  (N_pairs, 3) tensor
        include_pocket_edges: 是否加入共享口袋端的边

    Returns:
        edge_index: (2, E) long tensor
        edge_angle: (E,) tensor
        edge_dis:   (E,) tensor
    """
    N = atomi.size(0)
    if N == 0:
        device = atomi.device
        return (
            torch.empty(2, 0, dtype=torch.long, device=device),
            torch.empty(0, dtype=posi.dtype, device=device),
            torch.empty(0, dtype=posi.dtype, device=device),
        )

    idx = torch.arange(N, device=atomi.device)

    # shared atomi (ligand), i != j — 始终加入
    i1, j1 = torch.where(
        (atomi.view(-1, 1) == atomi.view(1, -1)) &
        (idx.view(-1, 1) != idx.view(1, -1))
    )
    if include_pocket_edges:
        # shared atomj (pocket), i != j
        i2, j2 = torch.where(
            (atomj.view(-1, 1) == atomj.view(1, -1)) &
            (idx.view(-1, 1) != idx.view(1, -1))
        )
        src = torch.cat([i1, i2], dim=0)
        dst = torch.cat([j1, j2], dim=0)
    else:
        src, dst = i1, j1

    if src.numel() == 0:
        device = atomi.device
        return (
            torch.empty(2, 0, dtype=torch.long, device=device),
            torch.empty(0, dtype=posi.dtype, device=device),
            torch.empty(0, dtype=posi.dtype, device=device),
        )

    v1 = posj[src] - posi[src]
    v2 = posj[dst] - posi[dst]
    x = (v1 * v2).sum(-1)
    y = torch.cross(v1, v2).norm(dim=-1)
    edge_angle = torch.atan2(y, x)
    edge_dis = (v1 - v2).norm(dim=-1)
    edge_index = torch.stack([src, dst], dim=0)
    return edge_index, edge_angle, edge_dis

def build_residue_atom_pairs(
    residue_pos: torch.Tensor,      # [N_res, 3]
    batch_residue: torch.Tensor,    # [N_res]
    ligand_pos: torch.Tensor,       # [N_lig, 3]
    batch_ligand: torch.Tensor,     # [N_lig]
    cutoff: float = 6.0,
    top_k=None,
):
    """
    为每个配体原子，寻找同一图内距离 <= cutoff 的蛋白残基 (用 residue_pos 表示)，
    构造 (ligand_atom, residue) 的 pair 节点。

    返回:
        pair_atom_idx:   (N_pairs,) long, 配体原子索引
        pair_res_idx:    (N_pairs,) long, 残基索引 (对应 residue_pos / batch_residue 的下标)
        pair_atom_pos:   (N_pairs, 3)
        pair_res_pos:    (N_pairs, 3)
        pair_dis:        (N_pairs,)
        pair_batch:      (N_pairs,) long, 图 id (0..B-1)
    """
    device = residue_pos.device
    cutoff2 = cutoff ** 2
    batch_size = int(batch_residue.max().item()) + 1 if batch_residue.numel() > 0 else 0

    pair_atom_idx = []
    pair_res_idx = []
    pair_atom_pos = []
    pair_res_pos = []
    pair_dis = []
    pair_batch = []

    for g in range(batch_size):
        res_mask = (batch_residue == g)
        lig_mask = (batch_ligand == g)
        if not res_mask.any() or not lig_mask.any():
            continue

        res_idx = res_mask.nonzero(as_tuple=False).view(-1)  # 这一图的残基 index
        lig_idx = lig_mask.nonzero(as_tuple=False).view(-1)  # 这一图的配体原子 index

        pos_r = residue_pos[res_idx]       # [N_res_g, 3]
        pos_l = ligand_pos[lig_idx]        # [N_lig_g, 3]

        # lig-残基 距离平方矩阵
        diff = pos_l.unsqueeze(1) - pos_r.unsqueeze(0)   # [N_lig_g, N_res_g, 3]
        dist2 = (diff * diff).sum(-1)                    # [N_lig_g, N_res_g]

        # 先用 cutoff 过滤
        dist2_masked = dist2.clone()
        dist2_masked[dist2_masked > cutoff2] = float("inf")

        if top_k is not None and top_k > 0:
            # 每个配体原子最多保留 top_k 个最近的残基
            k = min(top_k, res_idx.numel())
            dist_k, idx_k = torch.topk(dist2_masked, k=k, dim=1, largest=False)  # [N_lig_g, k]
            valid = dist_k < float("inf")
            if not valid.any():
                continue
            lig_rel, k_rel = valid.nonzero(as_tuple=True)
            res_rel = idx_k[lig_rel, k_rel]
        else:
            mask = dist2 <= cutoff2
            if not mask.any():
                continue
            lig_rel, res_rel = mask.nonzero(as_tuple=True)

        cur_atom_idx = lig_idx[lig_rel]        # 全局配体原子 index
        cur_res_idx = res_idx[res_rel]         # 全局残基 index (对 residue_pos 的下标)
        cur_atom_pos = ligand_pos[cur_atom_idx]
        cur_res_pos = residue_pos[cur_res_idx]
        cur_dis = (cur_atom_pos - cur_res_pos).norm(dim=-1)
        cur_batch = torch.full_like(cur_dis, g, dtype=torch.long)

        pair_atom_idx.append(cur_atom_idx)
        pair_res_idx.append(cur_res_idx)
        pair_atom_pos.append(cur_atom_pos)
        pair_res_pos.append(cur_res_pos)
        pair_dis.append(cur_dis)
        pair_batch.append(cur_batch)

    if not pair_atom_idx:
        return (
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, 3, dtype=residue_pos.dtype, device=device),
            torch.empty(0, 3, dtype=residue_pos.dtype, device=device),
            torch.empty(0, dtype=residue_pos.dtype, device=device),
            torch.empty(0, dtype=torch.long, device=device),
        )

    pair_atom_idx = torch.cat(pair_atom_idx, dim=0)
    pair_res_idx = torch.cat(pair_res_idx, dim=0)
    pair_atom_pos = torch.cat(pair_atom_pos, dim=0)
    pair_res_pos = torch.cat(pair_res_pos, dim=0)
    pair_dis = torch.cat(pair_dis, dim=0)
    pair_batch = torch.cat(pair_batch, dim=0)

    return pair_atom_idx, pair_res_idx, pair_atom_pos, pair_res_pos, pair_dis, pair_batch

def build_residue_atom_pair_edges(
    pair_atom_idx: torch.Tensor,
    pair_res_idx: torch.Tensor,
    pair_atom_pos: torch.Tensor,
    pair_res_pos: torch.Tensor,
    pair_batch: torch.Tensor,
):
    """
    在“残基–原子 pair 节点”之间建边：
      - 两个 pair 节点共享同一个 ligand 原子 (pair_atom_idx 相同) 且不是同一节点；或
      - 两个 pair 节点共享同一个 residue (pair_res_idx 相同) 且不是同一节点。

    按 batch 分图构造，保证不同图之间不会连边。

    Args:
        pair_atom_idx: (N_pairs,) long，配体原子索引
        pair_res_idx:  (N_pairs,) long，残基索引（对应 residue_pos 下标）
        pair_atom_pos: (N_pairs, 3)，配体原子坐标
        pair_res_pos:  (N_pairs, 3)，残基坐标
        pair_batch:    (N_pairs,) long，pair 节点所属图 id

    Returns:
        edge_index: (2, E) long
        edge_angle: (E,)
        edge_dis:   (E,)
    """
    device = pair_atom_idx.device
    N = pair_atom_idx.size(0)
    if N == 0:
        return (
            torch.empty(2, 0, dtype=torch.long, device=device),
            torch.empty(0, dtype=pair_atom_pos.dtype, device=device),
            torch.empty(0, dtype=pair_atom_pos.dtype, device=device),
        )

    all_src = []
    all_dst = []
    all_angle = []
    all_dis = []

    batch_size = int(pair_batch.max().item()) + 1 if pair_batch.numel() > 0 else 0
    for g in range(batch_size):
        mask_g = pair_batch == g
        if not mask_g.any():
            continue

        idx_g = mask_g.nonzero(as_tuple=False).view(-1)       # 本图的 pair 节点下标（全局）
        atom_g = pair_atom_idx[idx_g]
        res_g = pair_res_idx[idx_g]
        pos_atom_g = pair_atom_pos[idx_g]
        pos_res_g = pair_res_pos[idx_g]

        M = idx_g.numel()
        if M <= 1:
            continue

        loc_idx = torch.arange(M, device=device)

        # 共享配体原子
        i1, j1 = torch.where(
            (atom_g.view(-1, 1) == atom_g.view(1, -1)) &
            (loc_idx.view(-1, 1) != loc_idx.view(1, -1))
        )
        # 共享残基
        i2, j2 = torch.where(
            (res_g.view(-1, 1) == res_g.view(1, -1)) &
            (loc_idx.view(-1, 1) != loc_idx.view(1, -1))
        )

        if i1.numel() == 0 and i2.numel() == 0:
            continue

        src_loc = torch.cat([i1, i2], dim=0)
        dst_loc = torch.cat([j1, j2], dim=0)

        src = idx_g[src_loc]
        dst = idx_g[dst_loc]

        v1 = pair_res_pos[src] - pair_atom_pos[src]
        v2 = pair_res_pos[dst] - pair_atom_pos[dst]
        x = (v1 * v2).sum(-1)
        y = torch.cross(v1, v2).norm(dim=-1)
        angle = torch.atan2(y, x)
        dis = (v1 - v2).norm(dim=-1)

        all_src.append(src)
        all_dst.append(dst)
        all_angle.append(angle)
        all_dis.append(dis)

    if not all_src:
        return (
            torch.empty(2, 0, dtype=torch.long, device=device),
            torch.empty(0, dtype=pair_atom_pos.dtype, device=device),
            torch.empty(0, dtype=pair_atom_pos.dtype, device=device),
        )

    src = torch.cat(all_src, dim=0)
    dst = torch.cat(all_dst, dim=0)
    edge_index = torch.stack([src, dst], dim=0)
    edge_angle = torch.cat(all_angle, dim=0)
    edge_dis = torch.cat(all_dis, dim=0)
    return edge_index, edge_angle, edge_dis


class ShiftedSoftplus(nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = torch.log(torch.tensor(2.0)).item()

    def forward(self, x):
        return F.softplus(x) - self.shift


def hybrid_edge_connection(ligand_pos, protein_pos, k, ligand_index, protein_index):
    # fully-connected for ligand atoms
    dst = torch.repeat_interleave(ligand_index, len(ligand_index))
    src = ligand_index.repeat(len(ligand_index))
    mask = dst != src
    dst, src = dst[mask], src[mask]
    ll_edge_index = torch.stack([src, dst])

    # knn for ligand-protein edges
    ligand_protein_pos_dist = torch.unsqueeze(ligand_pos, 1) - torch.unsqueeze(protein_pos, 0)
    ligand_protein_pos_dist = torch.norm(ligand_protein_pos_dist, p=2, dim=-1)
    knn_p_idx = torch.topk(ligand_protein_pos_dist, k=k, largest=False, dim=1).indices
    knn_p_idx = protein_index[knn_p_idx]
    knn_l_idx = torch.unsqueeze(ligand_index, 1)
    knn_l_idx = knn_l_idx.repeat(1, k)
    pl_edge_index = torch.stack([knn_p_idx, knn_l_idx], dim=0)
    pl_edge_index = pl_edge_index.view(2, -1)
    return ll_edge_index, pl_edge_index


def batch_hybrid_edge_connection(x, k, mask_ligand, batch, add_p_index=False):
    batch_size = batch.max().item() + 1
    batch_ll_edge_index, batch_pl_edge_index, batch_p_edge_index = [], [], []
    with torch.no_grad():
        for i in range(batch_size):
            ligand_index = ((batch == i) & (mask_ligand == 1)).nonzero()[:, 0]
            protein_index = ((batch == i) & (mask_ligand == 0)).nonzero()[:, 0]
            ligand_pos, protein_pos = x[ligand_index], x[protein_index]
            ll_edge_index, pl_edge_index = hybrid_edge_connection(
                ligand_pos, protein_pos, k, ligand_index, protein_index)
            batch_ll_edge_index.append(ll_edge_index)
            batch_pl_edge_index.append(pl_edge_index)
            if add_p_index:
                all_pos = torch.cat([protein_pos, ligand_pos], 0)
                p_edge_index = knn_graph(all_pos, k=k, flow='source_to_target')
                p_edge_index = p_edge_index[:, p_edge_index[1] < len(protein_pos)]
                p_src, p_dst = p_edge_index
                all_index = torch.cat([protein_index, ligand_index], 0)
                p_edge_index = torch.stack([all_index[p_src], all_index[p_dst]], 0)
                batch_p_edge_index.append(p_edge_index)

    if add_p_index:
        edge_index = [torch.cat([ll, pl, p], -1) for ll, pl, p in zip(
            batch_ll_edge_index, batch_pl_edge_index, batch_p_edge_index)]
    else:
        edge_index = [torch.cat([ll, pl], -1) for ll, pl in zip(batch_ll_edge_index, batch_pl_edge_index)]
    edge_index = torch.cat(edge_index, -1)
    return edge_index
