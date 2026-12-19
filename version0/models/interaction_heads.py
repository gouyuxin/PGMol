"""相互作用图模块：
- AtomInteractionGNN / GraphPepInteractionHead：图级亲和力（phore4_3 / phore4_4）
- InteractionMessageGNN：仅消息传递，返回更新后的节点特征（phore4_5）
- PairPairGraphPepGNN：GraphPep 式 pair–pair 边（夹角+距离）GNN（phore4_8 / 9）
- ResidueSAGPool：Apo2Mol 风格残基聚合
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean
from torch_geometric.nn import (
    GINEConv, GCNConv, GATv2Conv, HypergraphConv, SAGPooling,
    global_mean_pool, global_add_pool, knn_graph,
)

from models.res_gated_graph_conv import ResGatedGraphConv
from models.common import build_pair_edges_from_graphpep


def disable_cuda_jit_fusion():
    """关闭 PyTorch CUDA JIT fusion。

    Ada (sm_89) + 旧版 PyTorch/CUDA（最高 sm_86）时，GATv2 的 softmax 等
    融合核会触发 nvrtc: invalid value for --gpu-architecture。
    """
    try:
        torch._C._jit_override_can_fuse_on_cpu(False)
        torch._C._jit_override_can_fuse_on_gpu(False)
    except Exception:
        pass


def build_pair_hyperedge_index(atomi, atomj, include_pocket_hyperedges=True):
    """由 pair 的 (配体原子, 口袋原子/残基) 索引构建超边 incidence。

    超边定义（相对 TSMGen 的距离超边）：
      - 每个配体原子 id：所有共享该配体原子的 pair 节点 → 一条超边（始终加入）
      - 每个口袋原子/残基 id：所有共享该口袋端的 pair 节点 → 一条超边
        （由 include_pocket_hyperedges 控制；旧变体默认 True，phore4_18 默认 False）

    Returns:
        hyperedge_index: [2, E]  PyG 格式，row0=pair节点下标，row1=超边 id
        num_hyperedges: int
    """
    device = atomi.device
    n_pairs = atomi.size(0)
    if n_pairs == 0:
        return atomi.new_zeros(2, 0), 0

    pair_ids = torch.arange(n_pairs, device=device)
    _, lig_inv = torch.unique(atomi, sorted=True, return_inverse=True)
    n_lig_he = int(lig_inv.max().item()) + 1 if lig_inv.numel() else 0

    if include_pocket_hyperedges:
        _, pkt_inv = torch.unique(atomj, sorted=True, return_inverse=True)
        n_pkt_he = int(pkt_inv.max().item()) + 1 if pkt_inv.numel() else 0
        node_idx = torch.cat([pair_ids, pair_ids], dim=0)
        he_idx = torch.cat([lig_inv, pkt_inv + n_lig_he], dim=0)
        hyperedge_index = torch.stack([node_idx, he_idx], dim=0)
        return hyperedge_index, n_lig_he + n_pkt_he

    hyperedge_index = torch.stack([pair_ids, lig_inv], dim=0)
    return hyperedge_index, n_lig_he


def bond_angle_cos_sin(pos_a, pos_vertex, pos_b, eps=1e-8):
    """顶点为 pos_vertex 的键角，返回 (cos, sin)，各 [N]。"""
    v1 = pos_a - pos_vertex
    v2 = pos_b - pos_vertex
    v1 = v1 / v1.norm(dim=-1, keepdim=True).clamp(min=eps)
    v2 = v2 / v2.norm(dim=-1, keepdim=True).clamp(min=eps)
    cos = (v1 * v2).sum(-1).clamp(-1.0, 1.0)
    sin = torch.cross(v1, v2, dim=-1).norm(dim=-1)
    return cos, sin


def interaction_pair_extra_dim(use_angle=False, use_lj=False):
    """可选角度 (cos,sin)=2 + LJ (energy,attr,rep)=3。"""
    return (2 if use_angle else 0) + (3 if use_lj else 0)


def _rbf_1d(d, D_min=0.0, D_max=12.0, D_count=16):
    """距离 RBF，d: [...] -> [..., D_count]。"""
    device, dtype = d.device, d.dtype
    mu = torch.linspace(D_min, D_max, D_count, device=device, dtype=dtype).view(*([1] * d.dim()), -1)
    sigma = (D_max - D_min) / D_count
    return torch.exp(-((d.unsqueeze(-1) - mu) / sigma) ** 2)


def compose_graphpep_pair_edge_attr(
    edge_angle, edge_dis, num_angle_bin=8, rbf_dim=16,
    rbf_min=0.0, rbf_max=12.0,
):
    """GraphPep 边特征：[RBF(edge_dis) ‖ angle one-hot]，dim = rbf_dim + num_angle_bin。"""
    if edge_angle.numel() == 0:
        return edge_angle.new_zeros(0, rbf_dim + num_angle_bin)
    edge_rbf = _rbf_1d(edge_dis, D_min=rbf_min, D_max=rbf_max, D_count=rbf_dim)
    angle_bin = (edge_angle / math.pi * num_angle_bin).long().clamp(max=num_angle_bin - 1)
    angle_oh = F.one_hot(angle_bin, num_classes=num_angle_bin).to(dtype=edge_rbf.dtype)
    return torch.cat([edge_rbf, angle_oh], dim=-1)


class InteractionHypergraphGNN(nn.Module):
    """pair 超图消息传递（TSMGen 风格 HypergraphConv），只返回节点特征。

    超边由 build_pair_hyperedge_index 按「共享配体原子 / 共享口袋原子(残基)」构建。
    use_attention=True 时，超边特征取入射节点特征的 mean（PyG 要求传 hyperedge_attr）。
    use_jk=True 时对每层输出做 Jumping Knowledge（默认 max，对齐 TSMGen）。
    """

    def __init__(
        self, in_node_dim, hidden_dim=128, num_layers=2, drop_rate=0.1,
        use_attention=False, use_jk=False, jk_mode='max',
    ):
        super().__init__()
        self.use_attention = bool(use_attention)
        self.use_jk = bool(use_jk)
        self.input_proj = nn.Linear(in_node_dim, hidden_dim)
        # attention 时用 heads=1,concat=True，输出维仍为 hidden_dim
        self.convs = nn.ModuleList([
            HypergraphConv(
                hidden_dim, hidden_dim,
                use_attention=self.use_attention,
                heads=1, concat=True, dropout=drop_rate,
            )
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(drop_rate)
        self.jk = None
        if self.use_jk:
            from models.jumping_knowledge import JumpingKnowledge
            self.jk = JumpingKnowledge(
                mode=jk_mode, hidden_dim=hidden_dim, num_layers=num_layers,
            )

    def forward(self, x, hyperedge_index):
        if x.numel() == 0:
            return x
        h = self.input_proj(x)
        if hyperedge_index.numel() == 0:
            return h
        layer_hs = []
        for conv, norm in zip(self.convs, self.norms):
            h_res = h
            if self.use_attention:
                num_he = int(hyperedge_index[1].max().item()) + 1
                # 超边特征 = 属于该超边的 pair 节点特征均值
                he_attr = scatter_mean(
                    h[hyperedge_index[0]], hyperedge_index[1],
                    dim=0, dim_size=num_he,
                )
                h = conv(h, hyperedge_index, hyperedge_attr=he_attr)
            else:
                h = conv(h, hyperedge_index)
            h = norm(h)
            h = F.relu(h)
            h = self.dropout(h) + h_res
            layer_hs.append(h)
        if self.use_jk and self.jk is not None and len(layer_hs) > 1:
            from models.jumping_knowledge import maybe_apply_jk
            return maybe_apply_jk(self.jk, layer_hs, enabled=True)
        return h


class InteractionMessageGNN(nn.Module):
    """配体–蛋白二部图消息传递：只更新节点特征，不做亲和力读出。

    backbone:
      - 'gine'     : 与 AtomInteractionGNN 同构的 GINE（无 global pool）
      - 'resgated' : 与 GraphPepInteractionHead 同构的 ResGated（无 contact/fnat）
      - 'gat'      : GATv2Conv
    """

    def __init__(
        self,
        in_node_dim,
        in_edge_dim,
        hidden_dim=128,
        num_layers=3,
        backbone='gine',
        heads=4,
        drop_rate=0.1,
        edge_h_dim=32,
        use_jk=False,
        jk_mode='max',
    ):
        super().__init__()
        self.backbone = backbone.lower()
        self.num_layers = num_layers
        self.use_jk = bool(use_jk)
        self.input_proj = nn.Linear(in_node_dim, hidden_dim)
        self.dropout = nn.Dropout(drop_rate)

        if self.backbone == 'gine':
            self.convs = nn.ModuleList()
            self.norms = nn.ModuleList()
            for _ in range(num_layers):
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.convs.append(GINEConv(mlp, edge_dim=in_edge_dim))
                self.norms.append(nn.LayerNorm(hidden_dim))
            self.edge_lin = None
        elif self.backbone == 'resgated':
            self.edge_lin = nn.Linear(in_edge_dim, edge_h_dim)
            self.convs = nn.ModuleList([
                ResGatedGraphConv(hidden_dim, hidden_dim, act=nn.ReLU(), edge_dim=edge_h_dim)
                for _ in range(num_layers)
            ])
            self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        elif self.backbone == 'gat':
            # Ada + 旧 torch 上 GATv2 softmax 融合会 NVRTC 失败
            disable_cuda_jit_fusion()
            assert hidden_dim % heads == 0, 'hidden_dim must be divisible by GAT heads'
            self.edge_lin = nn.Linear(in_edge_dim, edge_h_dim)
            self.convs = nn.ModuleList()
            self.norms = nn.ModuleList()
            for _ in range(num_layers):
                self.convs.append(
                    GATv2Conv(
                        hidden_dim, hidden_dim // heads, heads=heads,
                        edge_dim=edge_h_dim, concat=True, dropout=drop_rate,
                    )
                )
                self.norms.append(nn.LayerNorm(hidden_dim))
        else:
            raise ValueError(f'Unknown interaction backbone: {backbone}')

        self.jk = None
        if self.use_jk:
            from models.jumping_knowledge import JumpingKnowledge
            self.jk = JumpingKnowledge(
                mode=jk_mode, hidden_dim=hidden_dim, num_layers=num_layers,
            )

    def forward(self, x, edge_index, edge_attr):
        """
        Args:
            x: [N, in_node_dim]
            edge_index: [2, E]
            edge_attr: [E, in_edge_dim]
        Returns:
            h: [N, hidden_dim]
        """
        if x.numel() == 0:
            return x

        h = self.input_proj(x)
        layer_hs = []
        if self.backbone == 'gine':
            for conv, norm in zip(self.convs, self.norms):
                h_res = h
                h = conv(h, edge_index, edge_attr)
                h = norm(h)
                h = F.relu(h)
                h = h + h_res
                layer_hs.append(h)
        elif self.backbone == 'resgated':
            e = self.edge_lin(edge_attr)
            for conv, norm in zip(self.convs, self.norms):
                h = norm(self.dropout(conv(h, edge_index, e)))
                layer_hs.append(h)
        else:  # gat
            e = self.edge_lin(edge_attr)
            for conv, norm in zip(self.convs, self.norms):
                h_res = h
                h = conv(h, edge_index, e)
                h = norm(h)
                h = F.elu(h)
                h = self.dropout(h) + h_res
                layer_hs.append(h)
        if self.use_jk and self.jk is not None and len(layer_hs) > 1:
            from models.jumping_knowledge import maybe_apply_jk
            return maybe_apply_jk(self.jk, layer_hs, enabled=True)
        return h


class PairPairGraphPepGNN(nn.Module):
    """在 pair 节点上跑 GraphPep 式二元边 GNN（边上带夹角）。

    建边：
      - 始终：共享配体端的 pair 连边
      - 可选：共享口袋端的 pair 连边（include_pocket_edges，默认 False）

    用于超图之前的预处理：更新 pair 特征后再进 HypergraphConv。
    """

    def __init__(
        self,
        in_node_dim,
        hidden_dim=128,
        num_layers=2,
        num_angle_bin=8,
        rbf_dim=16,
        drop_rate=0.1,
        edge_h_dim=32,
        backbone='resgated',
        include_pocket_edges=False,
        use_jk=False,
        jk_mode='max',
    ):
        super().__init__()
        self.num_angle_bin = int(num_angle_bin)
        self.rbf_dim = int(rbf_dim)
        self.hidden_dim = int(hidden_dim)
        self.include_pocket_edges = bool(include_pocket_edges)
        in_edge_dim = self.rbf_dim + self.num_angle_bin
        self.gnn = InteractionMessageGNN(
            in_node_dim=in_node_dim,
            in_edge_dim=in_edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            backbone=backbone,
            drop_rate=drop_rate,
            edge_h_dim=edge_h_dim,
            use_jk=use_jk,
            jk_mode=jk_mode,
        )

    def forward(self, x_pair, left_idx, right_idx, posi, posj):
        """
        Args:
            x_pair: [N_pairs, in_node_dim]
            left_idx / right_idx: 配体端 / 口袋端原始索引（用于建边）
            posi / posj: pair 两端坐标 [N_pairs, 3]
        Returns:
            h_pair: [N_pairs, hidden_dim]
        """
        if x_pair.size(0) == 0:
            return x_pair.new_zeros(0, self.hidden_dim)

        edge_index, edge_angle, edge_dis = build_pair_edges_from_graphpep(
            atomi=left_idx, atomj=right_idx, posi=posi, posj=posj,
            include_pocket_edges=self.include_pocket_edges,
        )
        if edge_index.numel() == 0:
            edge_index = left_idx.new_zeros(2, 0)
            edge_attr = x_pair.new_zeros(0, self.rbf_dim + self.num_angle_bin)
        else:
            edge_attr = compose_graphpep_pair_edge_attr(
                edge_angle, edge_dis,
                num_angle_bin=self.num_angle_bin,
                rbf_dim=self.rbf_dim,
            )
        return self.gnn(x_pair, edge_index, edge_attr)


class SAGPoolNet(nn.Module):
    """Apo2Mol: GCNConv -> SAGPooling -> global_mean_pool -> Linear。"""

    def __init__(self, in_dim, hidden_dim, ratio=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.pool1 = SAGPooling(hidden_dim, ratio=ratio)
        self.lin = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, edge_index, batch, return_perm=False, return_score=False):
        x = F.relu(self.conv1(x, edge_index))
        x, edge_index, _, batch, perm, score = self.pool1(x, edge_index, None, batch)
        x = global_mean_pool(x, batch)
        out = self.lin(x)
        if return_perm and return_score:
            return out, perm, score
        if return_perm:
            return out, perm
        if return_score:
            return out, score
        return out


class ResidueSAGPool(nn.Module):
    """原子特征 -> 残基特征（残基内图 + SAGPool）。

    边在**每个残基内部**构建（`knn_graph(..., batch=residue_batch)`），
    不再对整蛋白做 k=16 再过滤。氨基酸重原子通常只有几个到十几个，
    `knn_k<=0` 表示残基内全连接。
    """

    def __init__(self, hidden_dim, ratio=0.5, knn_k=-1, use_pos=True):
        super().__init__()
        self.use_pos = use_pos
        self.knn_k = int(knn_k)
        in_dim = hidden_dim + 3 if use_pos else hidden_dim
        self.sag = SAGPoolNet(in_dim, in_dim, ratio=ratio)
        self.out_proj = nn.Linear(in_dim, hidden_dim) if use_pos else nn.Identity()

    def _build_intra_residue_edges(self, protein_pos, residue_batch):
        """在残基内建边；knn_k<=0 时全连接，否则每个原子最多 knn_k 个同残基邻居。"""
        num_res = int(residue_batch.max().item()) + 1 if residue_batch.numel() else 0
        if num_res == 0:
            return protein_pos.new_zeros(2, 0, dtype=torch.long)

        counts = torch.bincount(residue_batch, minlength=num_res)
        max_n = int(counts.max().item())
        if max_n <= 1:
            return protein_pos.new_zeros(2, 0, dtype=torch.long)

        # 全连接：k = n-1；否则不超过残基内原子数-1
        full_k = max_n - 1
        k = full_k if self.knn_k <= 0 else min(self.knn_k, full_k)
        return knn_graph(protein_pos, k=k, batch=residue_batch, loop=False)

    def forward(
        self, protein_h, protein_pos, residue_batch, batch_protein=None,
        return_perm=False, return_score=False,
    ):
        """
        Args:
            protein_h: [N_atoms, H]
            protein_pos: [N_atoms, 3]
            residue_batch: [N_atoms] 全局连续残基 id（0..R-1）
            batch_protein: 保留参数以兼容调用方，残基内建边不再使用
            return_perm: True 时额外返回 SAGPooling 选中的原子下标
            return_score: True 时额外返回选中原子的 SAG 分数（与 perm 对齐）
        Returns:
            residue_feat: [R, H]
            （可选）perm: [N_keep] long
            （可选）score: [N_keep] float，与 perm 一一对应
        """
        if self.use_pos:
            x = torch.cat([protein_h, protein_pos], dim=-1)
        else:
            x = protein_h

        edge_index = self._build_intra_residue_edges(protein_pos, residue_batch)
        if return_perm or return_score:
            residue_feat, perm, score = self.sag(
                x, edge_index, residue_batch, return_perm=True, return_score=True)
            residue_feat = self.out_proj(residue_feat)
            if return_perm and return_score:
                return residue_feat, perm, score
            if return_perm:
                return residue_feat, perm
            return residue_feat, score
        residue_feat = self.sag(x, edge_index, residue_batch, return_perm=False)
        return self.out_proj(residue_feat)


class AtomInteractionGNN(nn.Module):
    """phore4_3：GINE 相互作用图 -> 图级亲和力分数。"""

    def __init__(self, in_node_dim, in_edge_dim, hidden_dim=128, num_layers=3):
        super().__init__()
        self.num_layers = num_layers
        self.input_proj = nn.Linear(in_node_dim, hidden_dim)
        convs = []
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            convs.append(GINEConv(mlp, edge_dim=in_edge_dim))
        self.convs = nn.ModuleList(convs)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch, num_graphs=None):
        if x.numel() == 0:
            device = batch.device if batch.numel() > 0 else x.device
            size = num_graphs if num_graphs is not None else 0
            return torch.zeros(size, device=device)

        h = self.input_proj(x)
        for conv, norm in zip(self.convs, self.norms):
            h_res = h
            h = conv(h, edge_index, edge_attr)
            h = norm(h)
            h = F.relu(h)
            h = h + h_res
        if num_graphs is None:
            num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        hg = global_mean_pool(h, batch, size=num_graphs)
        return self.out_mlp(hg).squeeze(-1)


class GraphPepInteractionHead(nn.Module):
    """phore4_4：ResGatedGraphConv + contact pooling -> (score, contact_logits)。"""

    def __init__(self, node_in_dim, edge_in_dim, node_h_dim=128, edge_h_dim=32, num_layers=3, drop_rate=0.1):
        super().__init__()
        self.node_lin = nn.Linear(node_in_dim, node_h_dim)
        self.edge_lin = nn.Linear(edge_in_dim, edge_h_dim)
        self.layers = nn.ModuleList([
            ResGatedGraphConv(node_h_dim, node_h_dim, act=nn.ReLU(), edge_dim=edge_h_dim)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(node_h_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(drop_rate)
        self.edge_fc = nn.Linear(node_h_dim, 2)

    def forward(self, x, edge_index, edge_feat, batch, num_graphs):
        if x.numel() == 0:
            device = batch.device if batch.numel() > 0 else x.device
            zeros = torch.zeros(num_graphs, device=device)
            empty_logits = torch.empty(0, 2, device=device)
            return zeros, empty_logits

        h = self.node_lin(x)
        e = self.edge_lin(edge_feat)
        for conv, norm in zip(self.layers, self.norms):
            h_next = conv(h, edge_index, e)
            h_next = self.dropout(h_next)
            h = norm(h_next)

        contact_label = self.edge_fc(h)  # [N_nodes, 2]
        contact_score = torch.softmax(contact_label, dim=1)[:, 1]

        one = torch.ones_like(contact_score, dtype=torch.float32).unsqueeze(-1)
        zero = torch.zeros_like(contact_score, dtype=torch.float32).unsqueeze(-1)
        contact5 = torch.where(contact_score.unsqueeze(-1) > 0.5, one, zero)
        contact7 = torch.where(contact_score.unsqueeze(-1) > 0.7, one, zero)
        contact9 = torch.where(contact_score.unsqueeze(-1) > 0.9, one, zero)

        fnat = (
            4.0 * global_add_pool(contact9, batch, size=num_graphs).squeeze(-1) +
            2.0 * global_add_pool(contact7, batch, size=num_graphs).squeeze(-1) +
            1.0 * global_add_pool(contact5, batch, size=num_graphs).squeeze(-1)
        ) / 7.0
        return fnat, contact_label
