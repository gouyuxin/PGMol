#!/usr/bin/env python
"""用真实口袋–配体复合物可视化 phore4_9 相互作用图结构（不跑权重前向）。

流程对应模型 update_pocket_ligand_features（串行）：
  Stage1: 原子 pair → PP-GNN 边 → 超图 incidence
  Stage2: 残基 meta (CA) → 残基–配体 pair → PP-GNN 边 → 超图

示例输出目录默认: results/viz_phore4_9/<complex_name>/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import networkx as nx
import numpy as np
import torch
from rdkit import Chem

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.common import (
    build_atom_pair_nodes,
    build_pair_edges_from_graphpep,
    build_residue_atom_pairs,
)
from models.interaction_heads import build_pair_hyperedge_index


ELEMENT_COLORS = {
    1: '#aaaaaa', 6: '#333333', 7: '#3050f8', 8: '#ff0d0d',
    9: '#90e050', 15: '#ff8000', 16: '#ffff30', 17: '#1ff01f',
}


def parse_pdb_protein(pdb_path: str):
    """简单 PDB 解析：重原子坐标 / 元素 / 残基号 / 原子名。"""
    pos, elements, res_ids, atom_names, res_names = [], [], [], [], []
    with open(pdb_path) as f:
        for line in f:
            if not (line.startswith('ATOM') or line.startswith('HETATM')):
                continue
            name = line[12:16].strip()
            resname = line[17:20].strip()
            try:
                resid = int(line[22:26])
            except ValueError:
                continue
            try:
                x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
            except ValueError:
                continue
            elem = line[76:78].strip()
            if not elem:
                elem = ''.join(c for c in name if c.isalpha())[:1]
            # 跳过氢（与常见口袋特征一致）
            if elem.upper() == 'H' or name.startswith('H'):
                continue
            znum = Chem.GetPeriodicTable().GetAtomicNumber(elem.capitalize())
            pos.append([x, y, z])
            elements.append(znum)
            res_ids.append(resid)
            atom_names.append(name)
            res_names.append(resname)
    return {
        'pos': np.asarray(pos, dtype=np.float32),
        'element': np.asarray(elements, dtype=np.int64),
        'residue_id': np.asarray(res_ids, dtype=np.int64),
        'atom_name': atom_names,
        'res_name': res_names,
    }


def parse_sdf_ligand(sdf_path: str):
    mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
    if mol is None:
        raise RuntimeError(f'Failed to read ligand: {sdf_path}')
    conf = mol.GetConformer()
    pos = np.asarray(conf.GetPositions(), dtype=np.float32)
    element = np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64)
    bonds = []
    for b in mol.GetBonds():
        bonds.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
    return {'pos': pos, 'element': element, 'bonds': bonds, 'mol': mol}


def build_residue_ca(protein):
    """每个残基用 CA 坐标；无 CA 则用原子均值。与 phore4_9 _build_residue_meta 一致思路。"""
    res_ids = protein['residue_id']
    pos = protein['pos']
    names = protein['atom_name']
    unique, inverse = np.unique(res_ids, return_inverse=True)
    ca_pos = np.zeros((len(unique), 3), dtype=np.float32)
    for i, rid in enumerate(unique):
        mask = res_ids == rid
        idxs = np.where(mask)[0]
        ca_idx = [j for j in idxs if names[j] == 'CA']
        if ca_idx:
            ca_pos[i] = pos[ca_idx[0]]
        else:
            ca_pos[i] = pos[idxs].mean(axis=0)
    return unique, inverse, ca_pos


def to_torch_batch(protein, ligand):
    p_pos = torch.from_numpy(protein['pos'])
    l_pos = torch.from_numpy(ligand['pos'])
    batch_p = torch.zeros(p_pos.size(0), dtype=torch.long)
    batch_l = torch.zeros(l_pos.size(0), dtype=torch.long)
    return p_pos, l_pos, batch_p, batch_l


def build_phore4_9_graphs(protein, ligand, cutoff=6.0, top_k=5, include_pocket_hyperedges=True):
    p_pos, l_pos, batch_p, batch_l = to_torch_batch(protein, ligand)
    unique_res, inverse_res, ca_pos = build_residue_ca(protein)
    res_pos_t = torch.from_numpy(ca_pos)
    batch_res = torch.zeros(res_pos_t.size(0), dtype=torch.long)

    # Stage 1: atom pairs
    atomi, atomj, posi, posj, dis, _ = build_atom_pair_nodes(
        protein_pos=p_pos, ligand_pos=l_pos,
        batch_protein=batch_p, batch_ligand=batch_l,
        cutoff=cutoff, top_k=top_k,
    )
    pp_ei, pp_ang, pp_edis = build_pair_edges_from_graphpep(atomi, atomj, posi, posj)
    he_idx, n_he = build_pair_hyperedge_index(
        atomi, atomj, include_pocket_hyperedges=include_pocket_hyperedges)
    n_lig_he = int(torch.unique(atomi).numel()) if atomi.numel() else 0
    n_pkt_atoms = int(torch.unique(atomj).numel()) if atomj.numel() else 0
    n_pkt_he = n_pkt_atoms if include_pocket_hyperedges else 0

    # Stage 2: residue–ligand pairs
    pair_atom, pair_res, ra_posi, ra_posj, ra_dis, _ = build_residue_atom_pairs(
        residue_pos=res_pos_t, batch_residue=batch_res,
        ligand_pos=l_pos, batch_ligand=batch_l,
        cutoff=cutoff, top_k=None,
    )
    ra_ei, ra_ang, ra_edis = build_pair_edges_from_graphpep(
        pair_atom, pair_res, ra_posi, ra_posj)
    ra_he, n_ra_he = build_pair_hyperedge_index(
        pair_atom, pair_res, include_pocket_hyperedges=include_pocket_hyperedges)
    n_ra_lig_he = int(torch.unique(pair_atom).numel()) if pair_atom.numel() else 0
    n_ra_pkt_he = (
        int(torch.unique(pair_res).numel()) if (include_pocket_hyperedges and pair_res.numel())
        else 0
    )

    stats = {
        'complex': None,
        'include_pocket_hyperedges': bool(include_pocket_hyperedges),
        'n_protein_atoms': int(p_pos.size(0)),
        'n_ligand_atoms': int(l_pos.size(0)),
        'n_residues': int(len(unique_res)),
        'cutoff': cutoff,
        'top_k': top_k,
        'stage1_n_pairs': int(atomi.numel()),
        'stage1_n_pp_edges': int(pp_ei.size(1)),
        'stage1_n_hyperedges': int(n_he),
        'stage1_n_lig_hyperedges': n_lig_he,
        'stage1_n_pkt_hyperedges': n_pkt_he,
        'stage1_dis_mean': float(dis.mean()) if dis.numel() else 0.0,
        'stage1_dis_min': float(dis.min()) if dis.numel() else 0.0,
        'stage1_dis_max': float(dis.max()) if dis.numel() else 0.0,
        'stage2_n_pairs': int(pair_atom.numel()),
        'stage2_n_pp_edges': int(ra_ei.size(1)),
        'stage2_n_hyperedges': int(n_ra_he),
        'stage2_n_lig_hyperedges': n_ra_lig_he,
        'stage2_n_pkt_hyperedges': n_ra_pkt_he,
        'stage2_dis_mean': float(ra_dis.mean()) if ra_dis.numel() else 0.0,
    }
    return {
        'stats': stats,
        'protein': protein,
        'ligand': ligand,
        'unique_res': unique_res,
        'inverse_res': inverse_res,
        'ca_pos': ca_pos,
        'atomi': atomi.numpy(),
        'atomj': atomj.numpy(),
        'dis': dis.numpy(),
        'pp_ei': pp_ei.numpy(),
        'pp_ang': pp_ang.numpy(),
        'he_idx': he_idx.numpy(),
        'n_lig_he': n_lig_he,
        'pair_atom': pair_atom.numpy(),
        'pair_res': pair_res.numpy(),
        'ra_dis': ra_dis.numpy(),
        'ra_ei': ra_ei.numpy(),
        'ra_he': ra_he.numpy(),
    }


def _scatter_atoms(ax, pos, elements, alpha=0.55, s=12, zorder=2):
    for z in np.unique(elements):
        m = elements == z
        ax.scatter(
            pos[m, 0], pos[m, 1], pos[m, 2],
            c=ELEMENT_COLORS.get(int(z), '#888888'),
            s=s, alpha=alpha, depthshade=False, zorder=zorder,
        )


def _elem_symbol(z):
    try:
        return Chem.GetPeriodicTable().GetElementSymbol(int(z))
    except Exception:
        return str(z)


def plot_2d_bipartite_interaction(g, out_path, stage='atom'):
    """二维二分相互作用图：左=配体原子，右=口袋原子/残基，边=模型建的 pair。"""
    protein, ligand = g['protein'], g['ligand']
    if stage == 'atom':
        left_idx = g['atomi']
        right_idx = g['atomj']
        dis = g['dis']
        # 右侧只保留出现在 pair 里的口袋原子
        right_nodes = sorted(set(int(i) for i in right_idx))
        right_labels = {
            i: f"P{i}\n{_elem_symbol(protein['element'][i])}"
            for i in right_nodes
        }
        title = (
            f'Stage1 二维相互作用图（配体原子 ↔ 口袋原子）\n'
            f'cutoff={g["stats"]["cutoff"]}Å, top_k={g["stats"]["top_k"]}, '
            f'{len(dis)} pairs'
        )
        edge_cmap = plt.cm.Reds
    else:
        left_idx = g['pair_atom']
        right_idx = g['pair_res']
        dis = g['ra_dis']
        right_nodes = sorted(set(int(i) for i in right_idx))
        unique_res = g['unique_res']
        res_names = protein['res_name']
        # 每个残基取一个原子名作标签
        right_labels = {}
        for ri in right_nodes:
            rid = int(unique_res[ri])
            # 找该残基任一原子的 resname
            rname = '?'
            for j, pid in enumerate(protein['residue_id']):
                if int(pid) == rid:
                    rname = res_names[j]
                    break
            right_labels[ri] = f'{rname}{rid}'
        title = (
            f'Stage2 二维相互作用图（配体原子 ↔ 残基 CA）\n'
            f'cutoff={g["stats"]["cutoff"]}Å, {len(dis)} pairs'
        )
        edge_cmap = plt.cm.Blues

    left_nodes = sorted(set(int(i) for i in left_idx))
    if not left_nodes or not right_nodes:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, 'no pairs', ha='center')
        ax.axis('off')
        fig.savefig(out_path)
        plt.close(fig)
        return

    # 二分坐标：左列配体，右列口袋/残基；按 y 均匀排布
    pos = {}
    for k, i in enumerate(left_nodes):
        y = 1.0 - k / max(len(left_nodes) - 1, 1)
        pos[('L', i)] = (0.0, y)
    for k, i in enumerate(right_nodes):
        y = 1.0 - k / max(len(right_nodes) - 1, 1)
        pos[('R', i)] = (1.0, y)

    fig_h = max(7.0, 0.28 * max(len(left_nodes), len(right_nodes)))
    fig, ax = plt.subplots(figsize=(10, fig_h))

    # 边：颜色=距离，线宽随距离略变
    dmin, dmax = float(dis.min()), float(dis.max())
    norm = plt.Normalize(vmin=dmin, vmax=dmax)
    # 先画远的、再画近的，近的在上层
    order = np.argsort(-dis)
    for k in order:
        li, ri = int(left_idx[k]), int(right_idx[k])
        p0, p1 = pos[('L', li)], pos[('R', ri)]
        c = edge_cmap(norm(float(dis[k])))
        lw = 0.6 + 2.2 * (1.0 - (float(dis[k]) - dmin) / max(dmax - dmin, 1e-6))
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], c=c, lw=lw, alpha=0.75, zorder=1)

    # 配体节点 + 键（仅在 left 内）
    left_set = set(left_nodes)
    for a, b in ligand['bonds']:
        if a in left_set and b in left_set:
            p0, p1 = pos[('L', a)], pos[('L', b)]
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], c='#444444', lw=1.4, zorder=2, alpha=0.7)

    for i in left_nodes:
        x, y = pos[('L', i)]
        z = int(ligand['element'][i])
        ax.scatter([x], [y], s=220, c=ELEMENT_COLORS.get(z, '#888'),
                   edgecolors='#111', linewidths=0.8, zorder=3)
        ax.text(x - 0.04, y, f'L{i}:{_elem_symbol(z)}', ha='right', va='center',
                fontsize=8, zorder=4)

    for i in right_nodes:
        x, y = pos[('R', i)]
        if stage == 'atom':
            z = int(protein['element'][i])
            color = ELEMENT_COLORS.get(z, '#888')
            lab = right_labels[i]
        else:
            color = '#2ca02c'
            lab = right_labels[i]
        ax.scatter([x], [y], s=200, c=color, edgecolors='#111', linewidths=0.8, zorder=3)
        ax.text(x + 0.04, y, lab, ha='left', va='center', fontsize=8, zorder=4)

    sm = plt.cm.ScalarMappable(cmap=edge_cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label('pair distance (Å)')

    ax.set_xlim(-0.35, 1.45)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(['Ligand atoms', 'Pocket atoms' if stage == 'atom' else 'Residues (CA)'])
    ax.set_yticks([])
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_2d_xy_projection(g, out_path, stage='atom', max_pairs=None):
    """把 3D 坐标投影到 xy 平面，画相互作用边（补充几何语境）。"""
    protein, ligand = g['protein'], g['ligand']
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.scatter(protein['pos'][:, 0], protein['pos'][:, 1],
               s=8, c='#bbbbbb', alpha=0.35, label='pocket', zorder=1)
    colors = [ELEMENT_COLORS.get(int(z), '#888') for z in ligand['element']]
    ax.scatter(ligand['pos'][:, 0], ligand['pos'][:, 1],
               s=55, c=colors, edgecolors='#111', linewidths=0.5, zorder=3, label='ligand')
    for a, b in ligand['bonds']:
        p = ligand['pos'][[a, b]]
        ax.plot(p[:, 0], p[:, 1], c='#222', lw=1.1, zorder=2)

    if stage == 'atom':
        left, right, dis = g['atomi'], g['atomj'], g['dis']
        rpos = protein['pos']
        title = 'Stage1 xy 投影：配体–口袋原子相互作用'
    else:
        left, right, dis = g['pair_atom'], g['pair_res'], g['ra_dis']
        rpos = g['ca_pos']
        ax.scatter(g['ca_pos'][:, 0], g['ca_pos'][:, 1],
                   s=40, c='#2ca02c', alpha=0.8, zorder=2, label='CA')
        title = 'Stage2 xy 投影：配体–残基(CA) 相互作用'

    order = np.argsort(dis)
    if max_pairs is not None:
        order = order[:max_pairs]
    for k in order:
        li, ri = int(left[k]), int(right[k])
        p0, p1 = ligand['pos'][li], rpos[ri]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]],
                c='#c44e52' if stage == 'atom' else '#1f77b4',
                lw=0.8, alpha=0.65, zorder=2)

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x (Å)'); ax.set_ylabel('y (Å)')
    ax.set_title(f'{title}\n{len(order)} / {len(dis)} pairs shown')
    ax.legend(loc='best', fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_3d_atom_pairs(g, out_path, max_pairs=80):
    protein, ligand = g['protein'], g['ligand']
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    _scatter_atoms(ax, protein['pos'], protein['element'], alpha=0.25, s=8)
    _scatter_atoms(ax, ligand['pos'], ligand['element'], alpha=0.95, s=40, zorder=5)
    for a, b in ligand['bonds']:
        p = ligand['pos'][[a, b]]
        ax.plot(p[:, 0], p[:, 1], p[:, 2], c='#222222', lw=1.2, zorder=4)

    n = min(len(g['atomi']), max_pairs)
    # 按距离排序画最近的
    order = np.argsort(g['dis'])[:n]
    for k in order:
        li, pj = g['atomi'][k], g['atomj'][k]
        p0, p1 = ligand['pos'][li], protein['pos'][pj]
        ax.plot(
            [p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
            c='#c44e52', lw=0.9, alpha=0.75, zorder=3,
        )
    ax.set_title(
        f"Stage1 atom pairs (cutoff={g['stats']['cutoff']}Å, top_k={g['stats']['top_k']})\n"
        f"{g['stats']['stage1_n_pairs']} pairs; showing {n} nearest"
    )
    ax.set_xlabel('x (Å)'); ax.set_ylabel('y (Å)'); ax.set_zlabel('z (Å)')
    ax.set_box_aspect([1, 1, 1])
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_3d_residue_pairs(g, out_path, max_pairs=60):
    protein, ligand = g['protein'], g['ligand']
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    _scatter_atoms(ax, protein['pos'], protein['element'], alpha=0.15, s=6)
    ax.scatter(g['ca_pos'][:, 0], g['ca_pos'][:, 1], g['ca_pos'][:, 2],
               c='#2ca02c', s=35, alpha=0.85, label='CA', depthshade=False)
    _scatter_atoms(ax, ligand['pos'], ligand['element'], alpha=0.95, s=40)
    n = min(len(g['pair_atom']), max_pairs)
    order = np.argsort(g['ra_dis'])[:n]
    for k in order:
        li, rj = g['pair_atom'][k], g['pair_res'][k]
        p0, p1 = ligand['pos'][li], g['ca_pos'][rj]
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]],
                c='#1f77b4', lw=0.9, alpha=0.7)
    ax.set_title(
        f"Stage2 residue–ligand pairs (CA)\n"
        f"{g['stats']['stage2_n_pairs']} pairs; showing {n} nearest"
    )
    ax.set_xlabel('x (Å)'); ax.set_ylabel('y (Å)'); ax.set_zlabel('z (Å)')
    ax.set_box_aspect([1, 1, 1])
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pp_gnn_graph(g, out_path, stage='atom', max_nodes=60):
    """pair 节点图：共享配体端或口袋端连边（PP-GNN 输入图）。"""
    if stage == 'atom':
        left, right, ei, dis = g['atomi'], g['atomj'], g['pp_ei'], g['dis']
        title = 'Stage1 PP-GNN graph (pair nodes; edge = share lig or pocket atom)'
    else:
        left, right, ei, dis = g['pair_atom'], g['pair_res'], g['ra_ei'], g['ra_dis']
        title = 'Stage2 PP-GNN graph (pair nodes; edge = share lig atom or residue)'

    n = len(left)
    if n == 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, 'no pairs', ha='center'); ax.axis('off')
        fig.savefig(out_path); plt.close(fig); return

    # 取度数最高的子图，避免完全图爆炸
    deg = np.zeros(n, dtype=np.int64)
    if ei.size:
        for s, d in zip(ei[0], ei[1]):
            deg[s] += 1; deg[d] += 1
    keep = np.argsort(-deg)[:min(max_nodes, n)]
    keep_set = set(keep.tolist())
    G = nx.Graph()
    for i in keep:
        G.add_node(int(i), label=f'L{left[i]}-P{right[i]}', d=float(dis[i]))
    for s, d in zip(ei[0], ei[1]) if ei.size else []:
        if int(s) in keep_set and int(d) in keep_set:
            G.add_edge(int(s), int(d))

    fig, ax = plt.subplots(figsize=(9, 7))
    pos = nx.spring_layout(G, seed=0, k=1.2 / max(np.sqrt(len(G)), 1))
    node_color = [G.nodes[n]['d'] for n in G.nodes]
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.25, width=0.6)
    nodes = nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=90, node_color=node_color,
        cmap=plt.cm.viridis, vmin=dis.min(), vmax=dis.max(),
    )
    # 标注少量高亮节点
    labels = {n: G.nodes[n]['label'] for n in list(G.nodes)[:12]}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=7)
    cb = fig.colorbar(nodes, ax=ax, fraction=0.04)
    cb.set_label('pair distance (Å)')
    ax.set_title(f'{title}\nkept {G.number_of_nodes()}/{n} nodes, {G.number_of_edges()} edges shown')
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_hypergraph_incidence(g, out_path, stage='atom', max_pairs=40):
    """超图 incidence：行=pair，列=超边（配体端；可选口袋端）。"""
    include_pkt = bool(g['stats'].get('include_pocket_hyperedges', True))
    if stage == 'atom':
        left, right = g['atomi'], g['atomj']
        he = g['he_idx']
        n_lig_he = g['n_lig_he']
        n_pkt_he = g['stats'].get('stage1_n_pkt_hyperedges', 0)
        title = 'Stage1 hypergraph incidence (rows=pairs, cols=hyperedges)'
    else:
        left, right = g['pair_atom'], g['pair_res']
        he = g['ra_he']
        n_lig_he = int(g['stats'].get('stage2_n_lig_hyperedges', len(np.unique(left))))
        n_pkt_he = int(g['stats'].get('stage2_n_pkt_hyperedges', 0))
        title = 'Stage2 hypergraph incidence (rows=pairs, cols=hyperedges)'

    mode = 'ligand+pocket HE' if include_pkt else 'ligand-only HE (phore4_18 default)'
    title = f'{title}\n{mode}'

    n = len(left)
    if n == 0 or he.size == 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, 'empty', ha='center'); ax.axis('off')
        fig.savefig(out_path); plt.close(fig); return

    # 取前 max_pairs 个 pair（按距离）
    dis = g['dis'] if stage == 'atom' else g['ra_dis']
    keep = np.argsort(dis)[:min(max_pairs, n)]
    keep_set = set(keep.tolist())
    # remap
    pair_map = {old: i for i, old in enumerate(keep)}
    he_ids_used = sorted({int(he[1, k]) for k in range(he.shape[1]) if int(he[0, k]) in keep_set})
    he_map = {old: i for i, old in enumerate(he_ids_used)}
    mat = np.zeros((len(keep), len(he_ids_used)), dtype=np.float32)
    for k in range(he.shape[1]):
        p, h = int(he[0, k]), int(he[1, k])
        if p in pair_map and h in he_map:
            mat[pair_map[p], he_map[h]] = 1.0 if (not include_pkt or h < n_lig_he) else 0.55

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(mat, aspect='auto', cmap='Blues', interpolation='nearest')
    if include_pkt and n_lig_he > 0:
        # 虚线位置按「可见列」中配体超边数量估算
        n_lig_visible = sum(1 for hid in he_ids_used if hid < n_lig_he)
        if 0 < n_lig_visible < len(he_ids_used):
            ax.axvline(n_lig_visible - 0.5, color='#c44e52', lw=1.2, linestyle='--')
        ax.set_xlabel(
            f'hyperedge id  | ligand-shared ({n_lig_he}) + pocket-shared ({n_pkt_he})')
        cbar_label = 'membership (1=lig HE, 0.55=pkt HE)'
    else:
        ax.set_xlabel(f'hyperedge id  | ligand-shared only ({n_lig_he})')
        cbar_label = 'membership (ligand HE)'
    ax.set_ylabel('pair node (nearest first)')
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03, label=cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pipeline_schematic(g, out_path):
    s = g['stats']
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.axis('off')
    variant = 'phore4_18' if not s.get('include_pocket_hyperedges', True) else 'phore4_9'
    he_note = 'ligand-only HE' if variant == 'phore4_18' else 'ligand+pocket HE'
    ax.set_title(
        f'{variant} interaction block (serial): RefineNet → this block once [{he_note}]',
        pad=12,
    )

    boxes = [
        (0.3, 2.2, 2.2, 1.4, f"Atom pairs\n{s['stage1_n_pairs']} nodes\nd≤{s['cutoff']}Å top{s['top_k']}"),
        (2.9, 2.2, 2.2, 1.4, f"PP-GNN\n{s['stage1_n_pp_edges']} edges\nshare L or P"),
                (5.5, 2.2, 2.2, 1.4,
                 f"Hypergraph\n{s['stage1_n_hyperedges']} HE\n"
                 f"(L{s['stage1_n_lig_hyperedges']}+P{s['stage1_n_pkt_hyperedges']})"),
        (8.1, 2.2, 2.0, 1.4, f"SAG / pool\n{s['n_residues']} residues\nCA meta"),
        (0.3, 0.35, 2.2, 1.4, f"Res–lig pairs\n{s['stage2_n_pairs']} nodes"),
        (2.9, 0.35, 2.2, 1.4, f"PP-GNN\n{s['stage2_n_pp_edges']} edges"),
                (5.5, 0.35, 2.2, 1.4,
                 f"Hypergraph\n{s['stage2_n_hyperedges']} HE\n"
                 f"(L{s['stage2_n_lig_hyperedges']}+P{s['stage2_n_pkt_hyperedges']})"),
        (8.1, 0.35, 3.2, 1.4, f"Output\nlig {s['n_ligand_atoms']} + prot {s['n_protein_atoms']}\nupdated h (x unchanged)"),
    ]
    colors = ['#ffe6e6', '#fff4d6', '#e6f0ff', '#e8f8e8',
              '#ffe6e6', '#fff4d6', '#e6f0ff', '#f0e6ff']
    for (x, y, w, h, text), c in zip(boxes, colors):
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=c, edgecolor='#333', lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=9)

    # arrows stage1
    for x0, x1 in [(2.5, 2.9), (5.1, 5.5), (7.7, 8.1)]:
        ax.annotate('', xy=(x1, 2.9), xytext=(x0, 2.9),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=1.4))
    # down then stage2
    ax.annotate('', xy=(9.1, 1.75), xytext=(9.1, 2.2),
                arrowprops=dict(arrowstyle='->', color='#333', lw=1.4))
    ax.annotate('', xy=(2.5, 1.05), xytext=(9.1, 1.05),
                arrowprops=dict(arrowstyle='->', color='#333', lw=1.0, connectionstyle='arc3,rad=0'))
    # Actually draw leftward then into stage2 start — simplify with text
    ax.text(10.5, 1.9, 'then', fontsize=9, color='#555')
    for x0, x1 in [(2.5, 2.9), (5.1, 5.5), (7.7, 8.1)]:
        ax.annotate('', xy=(x1, 1.05), xytext=(x0, 1.05),
                    arrowprops=dict(arrowstyle='->', color='#333', lw=1.4))

    ax.text(0.3, 3.75, 'Stage 1 (atom-level)', fontsize=10, fontweight='bold', color='#a33')
    ax.text(0.3, 1.9, 'Stage 2 (residue-level, after pooling)', fontsize=10, fontweight='bold', color='#246')
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_interactive_html(g, out_path):
    """不依赖 plotly 包：用 CDN 画 3D 原子 pair。"""
    protein, ligand = g['protein'], g['ligand']
    # 降采样口袋点，避免 HTML 过大
    p_idx = np.arange(len(protein['pos']))
    if len(p_idx) > 800:
        p_idx = np.random.RandomState(0).choice(p_idx, 800, replace=False)
    ppos = protein['pos'][p_idx]
    lpos = ligand['pos']
    pairs = []
    order = np.argsort(g['dis'])[:120]
    for k in order:
        li, pj = int(g['atomi'][k]), int(g['atomj'][k])
        pairs.append({
            'x': [float(lpos[li, 0]), float(protein['pos'][pj, 0])],
            'y': [float(lpos[li, 1]), float(protein['pos'][pj, 1])],
            'z': [float(lpos[li, 2]), float(protein['pos'][pj, 2])],
            'd': float(g['dis'][k]),
        })
    stats = g['stats']
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<title>phore4_9 interaction viz</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #fafafa; color: #222; }}
h1 {{ font-size: 20px; }}
.meta {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 12px; }}
.meta div {{ background: #fff; border: 1px solid #ddd; padding: 8px 12px; border-radius: 6px; }}
</style></head><body>
<h1>phore4_9 interaction graph — {stats.get('complex','')}</h1>
<div class="meta">
  <div>ligand atoms: <b>{stats['n_ligand_atoms']}</b></div>
  <div>pocket atoms: <b>{stats['n_protein_atoms']}</b></div>
  <div>residues: <b>{stats['n_residues']}</b></div>
  <div>stage1 pairs: <b>{stats['stage1_n_pairs']}</b></div>
  <div>PP edges: <b>{stats['stage1_n_pp_edges']}</b></div>
  <div>hyperedges: <b>{stats['stage1_n_hyperedges']}</b></div>
  <div>stage2 pairs: <b>{stats['stage2_n_pairs']}</b></div>
</div>
<div id="plot" style="width:100%;height:720px;"></div>
<script>
const pocket = {{
  x: {json.dumps(ppos[:,0].tolist())},
  y: {json.dumps(ppos[:,1].tolist())},
  z: {json.dumps(ppos[:,2].tolist())},
  mode: 'markers', type: 'scatter3d', name: 'pocket',
  marker: {{ size: 2, color: '#888', opacity: 0.35 }}
}};
const lig = {{
  x: {json.dumps(lpos[:,0].tolist())},
  y: {json.dumps(lpos[:,1].tolist())},
  z: {json.dumps(lpos[:,2].tolist())},
  mode: 'markers', type: 'scatter3d', name: 'ligand',
  marker: {{ size: 5, color: '#c44e52' }}
}};
const pairTraces = {json.dumps(pairs)}.map((p, i) => ({{
  x: p.x, y: p.y, z: p.z, mode: 'lines', type: 'scatter3d',
  line: {{ color: 'rgba(31,119,180,0.55)', width: 3 }},
  name: i === 0 ? 'atom pairs' : undefined,
  showlegend: i === 0,
  hovertext: 'd=' + p.d.toFixed(2) + ' Å',
  hoverinfo: 'text'
}}));
Plotly.newPlot('plot', [pocket, lig, ...pairTraces], {{
  title: 'Stage1 atom–atom pairs (nearest 120)',
  scene: {{ aspectmode: 'data', xaxis: {{ title: 'x (Å)' }}, yaxis: {{ title: 'y (Å)' }}, zaxis: {{ title: 'z (Å)' }} }},
  margin: {{ l: 0, r: 0, t: 40, b: 0 }}
}});
</script></body></html>
"""
    with open(out_path, 'w') as f:
        f.write(html)


def resolve_paths(args):
    if args.protein and args.ligand:
        return args.protein, args.ligand, args.name or 'custom'
    # 默认：testset 第 idx 条
    path_list = args.path_list
    lines = [ln.strip() for ln in open(path_list) if ln.strip() and not ln.startswith('#')]
    # header may be first
    rows = []
    for ln in lines:
        parts = ln.split('\t')
        if len(parts) < 5 or parts[0] == 'idx':
            continue
        rows.append(parts)
    if args.idx < 0 or args.idx >= len(rows):
        raise IndexError(f'idx={args.idx} out of range (n={len(rows)})')
    row = rows[args.idx]
    return row[3], row[4], os.path.basename(row[4]).replace('.sdf', '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--path_list', default='data/testset_100_pocket_paths.txt')
    ap.add_argument('--idx', type=int, default=0, help='testset 行号')
    ap.add_argument('--protein', default=None)
    ap.add_argument('--ligand', default=None)
    ap.add_argument('--name', default=None)
    ap.add_argument('--cutoff', type=float, default=6.0)
    ap.add_argument('--top_k', type=int, default=5)
    ap.add_argument('--out_dir', default=None,
                    help='默认：include_pocket 时 viz_phore4_9，否则 viz_phore4_18')
    ap.add_argument('--include_pocket_hyperedges', action='store_true',
                    help='同时建口袋/残基侧超边（phore4_9 行为）')
    ap.add_argument('--no_pocket_hyperedges', action='store_true',
                    help='仅配体侧超边（phore4_18 默认；与 --include_pocket_hyperedges 互斥时优先生效）')
    args = ap.parse_args()

    # 默认按 phore4_18：不建口袋侧超边
    include_pocket = bool(args.include_pocket_hyperedges) and not args.no_pocket_hyperedges
    if not args.include_pocket_hyperedges and not args.no_pocket_hyperedges:
        include_pocket = False
    if args.out_dir is None:
        args.out_dir = 'results/viz_phore4_9' if include_pocket else 'results/viz_phore4_18'

    pdb_path, sdf_path, name = resolve_paths(args)
    out_dir = os.path.join(args.out_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    protein = parse_pdb_protein(pdb_path)
    ligand = parse_sdf_ligand(sdf_path)
    g = build_phore4_9_graphs(
        protein, ligand, cutoff=args.cutoff, top_k=args.top_k,
        include_pocket_hyperedges=include_pocket,
    )
    g['stats']['complex'] = name
    g['stats']['protein_path'] = pdb_path
    g['stats']['ligand_path'] = sdf_path
    g['n_lig_he'] = g['stats']['stage1_n_lig_hyperedges']

    plot_pipeline_schematic(g, os.path.join(out_dir, '00_pipeline.png'))
    # 二维相互作用图（建模的 pair 二分图）
    plot_2d_bipartite_interaction(g, os.path.join(out_dir, '01a_stage1_2d_interaction.png'), stage='atom')
    plot_2d_xy_projection(g, os.path.join(out_dir, '01b_stage1_2d_xy.png'), stage='atom')
    plot_2d_bipartite_interaction(g, os.path.join(out_dir, '01c_stage2_2d_interaction.png'), stage='res')
    plot_2d_xy_projection(g, os.path.join(out_dir, '01d_stage2_2d_xy.png'), stage='res')
    plot_3d_atom_pairs(g, os.path.join(out_dir, '01_stage1_3d_atom_pairs.png'))
    plot_pp_gnn_graph(g, os.path.join(out_dir, '02_stage1_pp_gnn.png'), stage='atom')
    plot_hypergraph_incidence(g, os.path.join(out_dir, '03_stage1_hypergraph.png'), stage='atom')
    plot_3d_residue_pairs(g, os.path.join(out_dir, '04_stage2_3d_residue_pairs.png'))
    plot_pp_gnn_graph(g, os.path.join(out_dir, '05_stage2_pp_gnn.png'), stage='res')
    plot_hypergraph_incidence(g, os.path.join(out_dir, '06_stage2_hypergraph.png'), stage='res')
    write_interactive_html(g, os.path.join(out_dir, 'interactive_3d.html'))

    with open(os.path.join(out_dir, 'stats.json'), 'w') as f:
        json.dump(g['stats'], f, indent=2)

    print('Wrote:', out_dir)
    for k, v in g['stats'].items():
        print(f'  {k}: {v}')


if __name__ == '__main__':
    main()
