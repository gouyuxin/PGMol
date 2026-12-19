"""
独立预训练结合位点模型：VoteNet + 静电势（ESP）→ 多个候选位点。

不修改既有 guide_bond / esp_vote 源码；本文件自包含。

输出：每个口袋 top-K 位点中心 + 分数，供主模型定点初始化和采样。

训练：
  python scripts/train_site_votenet.py \\
    --config configs/training_site_votenet.yml

推理（返回多位点）：
  model.predict_sites(..., top_k=3) → centers [G,K,3], scores [G,K]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import knn_graph
from torch_scatter import scatter_mean, scatter_min, scatter_sum

from models.common import GaussianSmearing
from models.interaction_heads import ResidueSAGPool
from models.uni_transformer import BaseX2HAttLayer
from utils.esp_complementarity import (
    cavity_oriented_plane_from_coords,
    pocket_plane_from_coords,
    trilinear_interpolate,
)


def _flatten_protein_atom_names(protein_atom_name):
    if protein_atom_name is None:
        return None
    if isinstance(protein_atom_name, (list, tuple)):
        if len(protein_atom_name) > 0 and isinstance(protein_atom_name[0], (list, tuple)):
            out = []
            for names in protein_atom_name:
                out.extend(list(names))
            return out
        return list(protein_atom_name)
    return None


class ProteinEncoder(nn.Module):
    """口袋原子 KNN 图 + X2H 注意力编码。"""

    def __init__(
        self, hidden_dim, n_heads, num_r_gaussian, k, r_max, num_layers=2,
        act_fn='relu', norm=True, ew_net_type='r', x2h_out_fc=True,
    ):
        super().__init__()
        self.k = k
        self.distance_expansion = GaussianSmearing(0., r_max, num_gaussians=num_r_gaussian)
        self.x2h_layers = nn.ModuleList([
            BaseX2HAttLayer(
                hidden_dim, hidden_dim, hidden_dim, n_heads,
                edge_feat_dim=0,
                r_feat_dim=num_r_gaussian,
                act_fn=act_fn, norm=norm,
                ew_net_type=ew_net_type, out_fc=x2h_out_fc,
            )
            for _ in range(num_layers)
        ])

    def forward(self, h, pos, batch):
        edge_index = knn_graph(pos, k=self.k, batch=batch, flow='source_to_target')
        src, dst = edge_index
        dist = torch.norm(pos[dst] - pos[src], p=2, dim=-1, keepdim=True)
        dist_feat = self.distance_expansion(dist)
        h_in = h
        for layer in self.x2h_layers:
            h_in = layer(h_in, dist_feat, None, edge_index)
        return h_in


class SiteVoteNetESP(nn.Module):
    """
    预训练位点头：蛋白口袋 → 残基投票 → 多峰聚类 → ESP/空腔定侧。

    与生成 flow 完全解耦；主模型只消费 predict_sites() 的中心。
    """

    def __init__(self, config, protein_atom_feature_dim, device=None):
        super().__init__()
        self.config = config
        m = config.model if hasattr(config, 'model') else config

        self.hidden_dim = int(getattr(m, 'hidden_dim', 128))
        self.node_indicator = bool(getattr(m, 'node_indicator', True))
        emb_dim = self.hidden_dim - 1 if self.node_indicator else self.hidden_dim
        self.protein_atom_emb = nn.Linear(protein_atom_feature_dim, emb_dim)

        self.residue_vote_factor = int(getattr(m, 'residue_vote_factor', 1))
        self.residue_vote_num_types = int(getattr(m, 'residue_vote_num_types', 4))
        self.residue_vote_cutoff = float(getattr(m, 'residue_vote_cutoff', 4.0))
        self.residue_vote_offset_clamp = float(getattr(m, 'residue_vote_offset_clamp', 12.0))
        self.vote_conf_temperature = float(getattr(m, 'vote_conf_temperature', 1.0))

        self.loss_vote_weight = float(getattr(m, 'loss_residue_vote_weight', 1.0))
        self.loss_vote_type_weight = float(getattr(m, 'loss_residue_vote_type_weight', 0.5))
        self.loss_vote_conf_weight = float(getattr(m, 'loss_residue_vote_conf_weight', 0.5))
        self.loss_site_center_weight = float(getattr(m, 'loss_site_center_weight', 1.0))

        self.site_meanshift_iters = int(getattr(m, 'site_meanshift_iters', 2))
        self.site_meanshift_bandwidth = float(getattr(m, 'site_meanshift_bandwidth', 2.0))
        self.site_nms_radius = float(getattr(m, 'site_nms_radius', 3.5))
        self.site_top_k = int(getattr(m, 'site_top_k', 3))
        self.site_gt_project_cavity = bool(getattr(m, 'site_gt_project_cavity', True))

        # 侧向：空腔主规则 + 可选 ESP tie-break
        self.use_cavity_side_select = bool(getattr(m, 'use_cavity_side_select', True))
        self.cavity_side_offset = float(getattr(m, 'cavity_side_offset', 2.0))
        # full=原强外推；soft=只翻侧+少外推（采样默认在 twostage 里设为 soft）
        self.cavity_project_mode = str(
            getattr(m, 'cavity_project_mode', 'full')).lower()
        self.cavity_side_min_offset = float(getattr(m, 'cavity_side_min_offset', 1.0))
        self.cavity_side_max_offset = float(getattr(m, 'cavity_side_max_offset', 4.0))
        self.cavity_probe_offset = float(getattr(m, 'cavity_probe_offset', 2.5))
        self.cavity_plane_radius = float(getattr(m, 'cavity_plane_radius', 5.0))
        self.cavity_n_radial = int(getattr(m, 'cavity_n_radial', 8))
        self.cavity_n_angular = int(getattr(m, 'cavity_n_angular', 16))
        self.cavity_crowding_cutoff = float(getattr(m, 'cavity_crowding_cutoff', 4.0))
        self.cavity_crowd_tie_eps = float(getattr(m, 'cavity_crowd_tie_eps', 0.25))
        self.use_esp_cavity_tiebreak = bool(getattr(m, 'use_esp_cavity_tiebreak', True))

        # 残基级 ESP 特征（有网格时）
        self.use_esp_residue_feat = bool(getattr(m, 'use_esp_residue_feat', True))
        self.esp_feat_dim = int(getattr(m, 'esp_feat_dim', 16))

        self.pocket_encoder = ProteinEncoder(
            hidden_dim=self.hidden_dim,
            n_heads=int(getattr(m, 'n_heads', 16)),
            num_r_gaussian=int(getattr(m, 'num_r_gaussian', 20)),
            k=int(getattr(m, 'pocket_encoder_knn', getattr(m, 'knn', 32))),
            r_max=float(getattr(m, 'r_max', 10.0)),
            num_layers=int(getattr(m, 'pocket_encoder_layers', 2)),
            act_fn=getattr(m, 'act_fn', 'relu'),
            norm=bool(getattr(m, 'norm', True)),
            ew_net_type=getattr(m, 'ew_net_type', 'r'),
            x2h_out_fc=True,
        )

        if bool(getattr(m, 'use_residue_sag_pool', True)):
            self.residue_sag_pool = ResidueSAGPool(
                self.hidden_dim,
                ratio=float(getattr(m, 'residue_sag_ratio', 0.5)),
                knn_k=int(getattr(m, 'residue_knn_k', -1)),
            )
        else:
            self.residue_sag_pool = None

        if self.use_esp_residue_feat:
            self.esp_res_mlp = nn.Sequential(
                nn.Linear(1, self.esp_feat_dim),
                nn.ReLU(),
                nn.Linear(self.esp_feat_dim, self.hidden_dim),
            )
        else:
            self.esp_res_mlp = None

        vf = self.residue_vote_factor
        nt = self.residue_vote_num_types
        vote_out = (3 + nt + 1) * vf
        self.residue_vote_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, vote_out),
        )
        nn.init.zeros_(self.residue_vote_mlp[-1].weight)
        nn.init.zeros_(self.residue_vote_mlp[-1].bias)
        self.residue_vote_type_emb = nn.Embedding(nt, self.hidden_dim)

    # ------------------------------------------------------------------
    # 编码 / 投票
    # ------------------------------------------------------------------
    def encode_pocket(self, protein_v, protein_pos, batch_protein):
        h = self.protein_atom_emb(protein_v)
        if self.node_indicator:
            h = torch.cat(
                [h, torch.zeros(len(h), 1, device=h.device, dtype=h.dtype)], dim=-1)
        return self.pocket_encoder(h, protein_pos, batch_protein)

    def _build_residue_meta(
        self, protein_pos, batch_protein, protein_residue_id_global, protein_atom_name=None,
    ):
        residue_id_global = protein_residue_id_global.long()
        unique_residue_id, inverse_residue_index = torch.unique(
            residue_id_global, sorted=True, return_inverse=True,
        )
        residue_pos = scatter_mean(protein_pos, inverse_residue_index, dim=0)
        batch_residue = scatter_min(batch_protein, inverse_residue_index, dim=0)[0]
        atom_name_list = _flatten_protein_atom_names(protein_atom_name)
        if atom_name_list is not None and len(atom_name_list) == residue_id_global.size(0):
            ca_mask = torch.tensor(
                [str(n).strip().upper() == 'CA' for n in atom_name_list],
                device=protein_pos.device, dtype=torch.bool,
            )
            if ca_mask.any():
                residue_pos = residue_pos.clone()
                residue_pos[inverse_residue_index[ca_mask]] = protein_pos[ca_mask]
        return residue_pos, batch_residue, inverse_residue_index, unique_residue_id

    def _pool_residue_feat(self, protein_h, protein_pos, inverse_residue_index):
        if self.residue_sag_pool is not None:
            return self.residue_sag_pool(
                protein_h, protein_pos, residue_batch=inverse_residue_index,
            )
        return scatter_sum(protein_h, inverse_residue_index, dim=0)

    def _esp_at_residues(
        self, residue_pos, batch_residue, protein_filenames, esp_cache, num_graphs,
    ):
        """残基 CA 处插值 φ → [N_res, 1]；无网格则为 0。"""
        phi = residue_pos.new_zeros(residue_pos.size(0), 1)
        if esp_cache is None or protein_filenames is None:
            return phi
        fns = [protein_filenames] if isinstance(protein_filenames, str) else list(protein_filenames)
        for g in range(num_graphs):
            if g >= len(fns):
                continue
            pack = esp_cache.get_torch(fns[g], residue_pos.device)
            if pack is None:
                continue
            origin, spacing, grid, _, _ = pack
            m = batch_residue == g
            if not m.any():
                continue
            phi[m, 0] = trilinear_interpolate(origin, spacing, grid, residue_pos[m])
        return phi

    def _predict_residue_votes(self, residue_feat, residue_pos):
        n_res = residue_feat.size(0)
        vf = self.residue_vote_factor
        nt = self.residue_vote_num_types
        raw = self.residue_vote_mlp(residue_feat).view(n_res, vf, 3 + nt + 1)
        offset = raw[..., :3]
        clamp = float(self.residue_vote_offset_clamp or 0.0)
        if clamp > 0:
            offset = offset.clamp(-clamp, clamp)
        type_logits = raw[..., 3:3 + nt]
        conf = raw[..., -1]
        type_id = type_logits.argmax(dim=-1)
        vote_xyz = residue_pos.unsqueeze(1) + offset
        type_emb = self.residue_vote_type_emb(type_id)
        vote_feat = residue_feat.unsqueeze(1) + type_emb
        return {
            'vote_offset': offset,
            'vote_type_logits': type_logits,
            'vote_conf': conf,
            'vote_xyz': vote_xyz,
            'vote_feat': vote_feat,
            'vote_type_id': type_id,
        }

    def forward_votes(
        self, protein_v, protein_pos, batch_protein,
        protein_residue_id_global, protein_atom_name=None,
        protein_filenames=None, esp_cache=None,
    ):
        if protein_residue_id_global is None:
            return None
        h_p = self.encode_pocket(protein_v, protein_pos, batch_protein)
        residue_pos, batch_residue, inverse_res, _ = self._build_residue_meta(
            protein_pos, batch_protein, protein_residue_id_global, protein_atom_name,
        )
        residue_feat = self._pool_residue_feat(h_p, protein_pos, inverse_res)

        G = int(batch_protein.max().item()) + 1
        if self.use_esp_residue_feat and self.esp_res_mlp is not None:
            phi = self._esp_at_residues(
                residue_pos, batch_residue, protein_filenames, esp_cache, G)
            residue_feat = residue_feat + self.esp_res_mlp(phi)

        pred = self._predict_residue_votes(residue_feat, residue_pos)
        pred['batch_residue'] = batch_residue
        pred['residue_pos'] = residue_pos
        return pred

    # ------------------------------------------------------------------
    # GT / Loss
    # ------------------------------------------------------------------
    @staticmethod
    def compute_residue_vote_gt(
        residue_pos, batch_residue, ligand_pos, batch_ligand,
        ligand_atomic_nums=None, cutoff=4.0, num_types=4,
    ):
        """正样本：残基距任意配体原子 ≤ cutoff；offset → 配体 COM。"""
        device = residue_pos.device
        n_res = residue_pos.size(0)
        gt_offset = residue_pos.new_zeros(n_res, 3)
        gt_mask = residue_pos.new_zeros(n_res)
        gt_type = torch.zeros(n_res, dtype=torch.long, device=device)
        if n_res == 0 or ligand_pos.numel() == 0:
            return gt_offset, gt_mask, gt_type

        if ligand_atomic_nums is None:
            lig_type = torch.zeros(ligand_pos.size(0), dtype=torch.long, device=device)
        else:
            z = ligand_atomic_nums.long()
            lig_type = torch.zeros_like(z)
            lig_type = torch.where(z == 7, torch.ones_like(z), lig_type)
            lig_type = torch.where(z == 8, torch.full_like(z, 2), lig_type)
            lig_type = torch.where(z == 6, torch.full_like(z, 3), lig_type)
            lig_type = lig_type.clamp(0, num_types - 1)

        for g in torch.unique(batch_residue):
            r_mask = batch_residue == g
            l_mask = batch_ligand == g
            if (not r_mask.any()) or (not l_mask.any()):
                continue
            rp = residue_pos[r_mask]
            lp = ligand_pos[l_mask]
            lt = lig_type[l_mask]
            site_center = lp.mean(dim=0)
            dist = torch.cdist(rp, lp)
            min_d, nn_idx = dist.min(dim=-1)
            pos_mask = min_d <= cutoff
            idxs = torch.nonzero(r_mask, as_tuple=False).view(-1)
            for li, gi in enumerate(idxs.tolist()):
                if not bool(pos_mask[li]):
                    continue
                gt_mask[gi] = 1.0
                gt_offset[gi] = site_center - residue_pos[gi]
                gt_type[gi] = lt[nn_idx[li]]
        return gt_offset, gt_mask, gt_type

    def compute_vote_loss(
        self, vote_offset, vote_type_logits, vote_conf,
        batch_residue, residue_pos, ligand_pos, batch_ligand,
        ligand_atomic_nums=None,
    ):
        zero = residue_pos.new_zeros(())
        if vote_offset is None or residue_pos.numel() == 0:
            return zero, zero, zero
        gt_offset, gt_mask, gt_type = self.compute_residue_vote_gt(
            residue_pos, batch_residue, ligand_pos, batch_ligand,
            ligand_atomic_nums=ligand_atomic_nums,
            cutoff=self.residue_vote_cutoff,
            num_types=self.residue_vote_num_types,
        )
        if vote_offset.dim() == 3:
            vf = vote_offset.size(1)
            gt_o = gt_offset.unsqueeze(1).expand(-1, vf, -1)
            gt_m = gt_mask.unsqueeze(1).expand(-1, vf)
            gt_t = gt_type.unsqueeze(1).expand(-1, vf)
            pred_o, logits = vote_offset, vote_type_logits
        else:
            gt_o, gt_m, gt_t = gt_offset, gt_mask, gt_type
            pred_o, logits = vote_offset, vote_type_logits

        denom = gt_m.sum().clamp_min(1.0)
        loss_vote = ((pred_o - gt_o).pow(2).sum(dim=-1) * gt_m).sum() / denom

        loss_type = zero
        if logits is not None and logits.numel() > 0:
            flat_logits = logits.reshape(-1, logits.size(-1))
            flat_type = gt_t.reshape(-1)
            flat_mask = gt_m.reshape(-1) > 0.5
            if flat_mask.any():
                loss_type = F.cross_entropy(flat_logits[flat_mask], flat_type[flat_mask])

        loss_conf = zero
        if vote_conf is not None:
            if vote_conf.dim() == 2:
                gt_c = gt_mask.unsqueeze(1).expand_as(vote_conf)
                conf_flat = vote_conf.reshape(-1)
                gt_flat = gt_c.reshape(-1)
            else:
                conf_flat = vote_conf.reshape(-1)
                gt_flat = gt_mask.reshape(-1)
            loss_conf = F.binary_cross_entropy_with_logits(conf_flat, gt_flat)
        return loss_vote, loss_type, loss_conf

    # ------------------------------------------------------------------
    # 空腔 / ESP 定侧
    # ------------------------------------------------------------------
    def _cavity_plane(self, protein_pos_g, origin=None, spacing=None, grid=None):
        pc, n_cav, info = cavity_oriented_plane_from_coords(
            protein_pos_g,
            probe_offset=self.cavity_probe_offset,
            plane_radius=self.cavity_plane_radius,
            n_radial=self.cavity_n_radial,
            n_angular=self.cavity_n_angular,
            crowding_cutoff=self.cavity_crowding_cutoff,
        )
        crowd_gap = abs(
            float(info['crowding_cavity']) - float(info['crowding_opposite']))
        if (
            self.use_esp_cavity_tiebreak
            and crowd_gap < self.cavity_crowd_tie_eps
            and origin is not None and spacing is not None and grid is not None
        ):
            n_cav = self._esp_tiebreak_normal(
                protein_pos_g, pc, n_cav, origin, spacing, grid)
        return pc, n_cav

    def _esp_tiebreak_normal(self, protein_pos_g, pc, n_cav, origin, spacing, grid):
        x = protein_pos_g - pc
        cov = (x.t() @ x) / max(protein_pos_g.size(0), 1)
        _, evecs = torch.linalg.eigh(cov)
        u, v = evecs[:, 1], evecs[:, 2]
        xs = torch.linspace(-6.0, 6.0, 13, device=pc.device, dtype=pc.dtype)
        ys = torch.linspace(-6.0, 6.0, 13, device=pc.device, dtype=pc.dtype)
        base = []
        for a in xs:
            for b in ys:
                if float(a * a + b * b) <= 36.0:
                    base.append(pc + a * u + b * v)
        if not base:
            return n_cav
        base = torch.stack(base, dim=0)
        off = float(self.cavity_probe_offset)

        def _mean_abs_phi(sign):
            pts = base + sign * off * n_cav
            dmin = torch.cdist(pts, protein_pos_g).min(dim=-1).values
            m = (dmin > 2.0) & (dmin < 5.5)
            if not m.any():
                return pts.new_zeros(())
            return trilinear_interpolate(origin, spacing, grid, pts[m]).mean().abs()

        if float(_mean_abs_phi(-1.0)) > float(_mean_abs_phi(+1.0)):
            return -n_cav
        return n_cav

    def _project_cavity_center(self, c0_pt, pc, n_cav):
        """
        单点空腔定心。
        - full: foot + max(|d|, cavity_side_offset) * n_cav（原强外推）
        - soft: foot + clamp(|d|, min_off, max_off) * n_cav（只翻侧 + 少外推）
        """
        d = ((c0_pt - pc) * n_cav).sum()
        foot = c0_pt - d * n_cav
        mode = str(getattr(self, 'cavity_project_mode', 'full') or 'full').lower()
        if mode in ('soft', 'option2', 'flip_soft', 'cap'):
            min_off = float(getattr(self, 'cavity_side_min_offset', 1.0))
            max_off = float(getattr(self, 'cavity_side_max_offset', 4.0))
            mag = torch.clamp(d.abs(), min=min_off, max=max_off)
        else:
            # full（默认训练行为）
            eps = float(self.cavity_side_offset)
            mag = torch.maximum(d.abs(), c0_pt.new_tensor(eps))
        return foot + mag * n_cav

    def _cavity_side_select_centers(
        self, c0, batch_protein, protein_pos, num_graphs,
        protein_filenames=None, esp_cache=None,
    ):
        """空腔定心。c0: [G,3] 或 [G,K,3]。模式见 cavity_project_mode。"""
        multi = c0.dim() == 3
        if multi:
            G, K, _ = c0.shape
            flat = c0.reshape(G * K, 3)
            out = flat.clone()
            for g in range(G):
                m = batch_protein == g
                if not m.any():
                    continue
                prot_g = protein_pos[m]
                origin = spacing = grid = None
                if esp_cache is not None and protein_filenames is not None:
                    fns = [protein_filenames] if isinstance(protein_filenames, str) else list(protein_filenames)
                    if g < len(fns):
                        pack = esp_cache.get_torch(fns[g], c0.device)
                        if pack is not None:
                            origin, spacing, grid, _, _ = pack
                try:
                    pc, n_cav = self._cavity_plane(
                        prot_g, origin=origin, spacing=spacing, grid=grid)
                except Exception:
                    continue
                for k in range(K):
                    idx = g * K + k
                    out[idx] = self._project_cavity_center(flat[idx], pc, n_cav)
            return out.view(G, K, 3)

        out = c0.clone()
        for g in range(num_graphs):
            m = batch_protein == g
            if not m.any():
                continue
            prot_g = protein_pos[m]
            origin = spacing = grid = None
            if esp_cache is not None and protein_filenames is not None:
                fns = [protein_filenames] if isinstance(protein_filenames, str) else list(protein_filenames)
                if g < len(fns):
                    pack = esp_cache.get_torch(fns[g], c0.device)
                    if pack is not None:
                        origin, spacing, grid, _, _ = pack
            try:
                pc, n_cav = self._cavity_plane(
                    prot_g, origin=origin, spacing=spacing, grid=grid)
            except Exception:
                continue
            out[g] = self._project_cavity_center(c0[g], pc, n_cav)
        return out

    def push_sites_away_nn(
        self, sites, protein_pos, batch_protein, tau=2.2, max_push=6.0,
    ):
        """
        定侧后间隙回推：若 site 距最近蛋白原子 < tau，沿远离该原子方向推开。
        禁止推回空腔错侧（保持与空腔平面同号 signed）。
        sites: [G,3]
        """
        tau = float(tau)
        if tau <= 0 or sites is None:
            return sites
        out = sites.clone()
        G = out.size(0)
        max_push = float(max_push)
        for g in range(G):
            m = batch_protein == g
            if not m.any():
                continue
            prot = protein_pos[m]
            c = out[g]
            d = (prot - c.unsqueeze(0)).norm(dim=-1)
            j = int(d.argmin().item())
            dmin = float(d[j].item())
            if dmin >= tau:
                continue
            nn = prot[j]
            direction = c - nn
            nrm = float(direction.norm().item())
            if nrm < 1e-6:
                # 几乎重合：用空腔法向外推
                try:
                    pc, n_cav = self._cavity_plane(prot)
                    n_away = n_cav
                    s0 = ((c - pc) * n_cav).sum()
                    if float(s0.item()) < 0:
                        n_away = -n_cav
                except Exception:
                    continue
            else:
                n_away = direction / direction.norm().clamp_min(1e-6)
            push = min(tau - dmin, max_push)
            c_new = c + push * n_away
            # 禁止跨到空腔错侧
            try:
                pc, n_cav = self._cavity_plane(prot)
                s0 = ((c - pc) * n_cav).sum()
                s1 = ((c_new - pc) * n_cav).sum()
                if float((s0 * s1).item()) < 0:
                    foot = c_new - s1 * n_cav
                    mag = torch.clamp(s0.abs(), min=c.new_tensor(0.5))
                    c_new = foot + mag * torch.sign(s0) * n_cav
            except Exception:
                pass
            out[g] = c_new
        return out

    # ------------------------------------------------------------------
    # 多峰聚合
    # ------------------------------------------------------------------
    def _soft_meanshift_from_seed(self, pts, ww, seed, bandwidth, n_iters):
        c = seed
        inv_2b2 = 1.0 / (2.0 * bandwidth * bandwidth)
        for _ in range(max(n_iters, 0)):
            d2 = ((pts - c.unsqueeze(0)) ** 2).sum(dim=-1)
            k = torch.exp(-d2 * inv_2b2) * ww
            ksum = k.sum().clamp_min(1e-8)
            c = (pts * k.unsqueeze(-1)).sum(dim=0) / ksum
        return c

    def _soft_meanshift(self, xyz, w, batch_v, num_graphs, bandwidth, n_iters):
        """加权 soft mean-shift → [G, 3]（与 esp_vote_site / cavity_mse 一致）。"""
        if n_iters <= 0 or bandwidth <= 0:
            w_sum = scatter_sum(w, batch_v, dim=0, dim_size=num_graphs).clamp_min(1e-6)
            return scatter_sum(xyz * w.unsqueeze(-1), batch_v, dim=0, dim_size=num_graphs) / w_sum.unsqueeze(-1)

        centers = []
        for g in range(num_graphs):
            m = batch_v == g
            if not m.any():
                centers.append(xyz.new_zeros(3))
                continue
            pts = xyz[m]
            ww = w[m].clamp_min(1e-8)
            c = (pts * ww.unsqueeze(-1)).sum(dim=0) / ww.sum()
            inv_2b2 = 1.0 / (2.0 * bandwidth * bandwidth)
            for _ in range(n_iters):
                d2 = ((pts - c.unsqueeze(0)) ** 2).sum(dim=-1)
                k = torch.exp(-d2 * inv_2b2) * ww
                ksum = k.sum().clamp_min(1e-8)
                c = (pts * k.unsqueeze(-1)).sum(dim=0) / ksum
            centers.append(c)
        return torch.stack(centers, dim=0)

    def aggregate_site_centers(
        self, vote_xyz, vote_conf, batch_residue, num_graphs,
        protein_pos=None, batch_protein=None,
        protein_filenames=None, esp_cache=None,
    ):
        """
        训练/推理单中心：mean-shift → 空腔侧定心。
        与 guide_bond_esp_vote_cavity_mse / site_hier 对齐（不用多峰 NMS）。
        """
        vf = vote_xyz.size(1)
        xyz = vote_xyz.reshape(-1, 3)
        conf = vote_conf.reshape(-1)
        batch_v = batch_residue.unsqueeze(1).expand(-1, vf).reshape(-1)
        w = F.softplus(conf / max(self.vote_conf_temperature, 1e-6))

        c0 = self._soft_meanshift(
            xyz, w, batch_v, num_graphs,
            bandwidth=self.site_meanshift_bandwidth,
            n_iters=self.site_meanshift_iters,
        )

        if (
            not self.use_cavity_side_select
            or protein_pos is None
            or batch_protein is None
        ):
            return c0

        return self._cavity_side_select_centers(
            c0, batch_protein, protein_pos, num_graphs,
            protein_filenames=protein_filenames, esp_cache=esp_cache,
        )

    def cluster_vote_peaks(
        self, vote_xyz, vote_conf, batch_residue, num_graphs,
        top_k=None, nms_radius=None,
    ):
        """
        置信度加权多峰：贪心取 seed → mean-shift → NMS。
        返回 centers [G,K,3], scores [G,K]（无效峰 score=0，center=口袋投票均值）。
        """
        top_k = int(top_k if top_k is not None else self.site_top_k)
        nms_radius = float(nms_radius if nms_radius is not None else self.site_nms_radius)
        bandwidth = float(self.site_meanshift_bandwidth)
        n_iters = int(self.site_meanshift_iters)

        vf = vote_xyz.size(1)
        xyz = vote_xyz.reshape(-1, 3)
        conf = vote_conf.reshape(-1)
        batch_v = batch_residue.unsqueeze(1).expand(-1, vf).reshape(-1)
        w = F.softplus(conf / max(self.vote_conf_temperature, 1e-6))

        centers = xyz.new_zeros(num_graphs, top_k, 3)
        scores = xyz.new_zeros(num_graphs, top_k)

        for g in range(num_graphs):
            m = batch_v == g
            if not m.any():
                continue
            pts = xyz[m]
            ww = w[m].clamp_min(1e-8)
            # 兜底：加权均值
            fallback = (pts * ww.unsqueeze(-1)).sum(dim=0) / ww.sum()

            remaining = torch.ones(pts.size(0), dtype=torch.bool, device=pts.device)
            found = 0
            while found < top_k and remaining.any():
                idx = torch.nonzero(remaining, as_tuple=False).view(-1)
                local_w = ww[idx]
                seed_i = idx[local_w.argmax()]
                seed = pts[seed_i]
                c = self._soft_meanshift_from_seed(pts, ww, seed, bandwidth, n_iters)
                # 峰分数：半径内权重和
                d = (pts - c.unsqueeze(0)).norm(dim=-1)
                in_peak = d <= nms_radius
                score = (ww * in_peak.float()).sum()
                centers[g, found] = c
                scores[g, found] = score
                # NMS：抑制该峰邻域
                remaining = remaining & (~in_peak)
                found += 1

            # 未找满：用 fallback 填充
            for k in range(found, top_k):
                centers[g, k] = fallback
                scores[g, k] = 0.0

        return centers, scores

    def aggregate_best_center(
        self, vote_xyz, vote_conf, batch_residue, num_graphs,
        protein_pos=None, batch_protein=None,
        protein_filenames=None, esp_cache=None,
    ):
        """单中心（top-1），兼容旧接口。"""
        centers, scores = self.predict_sites(
            vote_xyz, vote_conf, batch_residue, num_graphs,
            protein_pos=protein_pos, batch_protein=batch_protein,
            protein_filenames=protein_filenames, esp_cache=esp_cache,
            top_k=1,
        )
        return centers[:, 0], scores[:, 0]

    def predict_sites(
        self, vote_xyz, vote_conf, batch_residue, num_graphs,
        protein_pos=None, batch_protein=None,
        protein_filenames=None, esp_cache=None,
        top_k=None,
    ):
        """多位点：聚类 → 空腔/ESP 定侧。centers [G,K,3], scores [G,K]。"""
        centers, scores = self.cluster_vote_peaks(
            vote_xyz, vote_conf, batch_residue, num_graphs, top_k=top_k,
        )
        if (
            self.use_cavity_side_select
            and protein_pos is not None
            and batch_protein is not None
        ):
            centers = self._cavity_side_select_centers(
                centers, batch_protein, protein_pos, num_graphs,
                protein_filenames=protein_filenames, esp_cache=esp_cache,
            )
        return centers, scores

    @torch.no_grad()
    def predict_sites_from_protein(
        self, protein_v, protein_pos, batch_protein,
        protein_residue_id_global, protein_atom_name=None,
        protein_filenames=None, esp_cache=None, top_k=None,
        mode='single',
    ):
        """
        端到端：口袋 → 位点。失败回退口袋质心。

        mode:
          - 'single'（默认，与训练一致）：mean-shift → 空腔/ESP 定侧
            返回 centers [G,1,3], scores [G,1]（score 恒为 1）
          - 'multi'：多峰 NMS → 定侧；返回 centers [G,K,3], scores [G,K]
        """
        num_graphs = int(batch_protein.max().item()) + 1
        pocket_com = scatter_mean(protein_pos, batch_protein, dim=0)
        mode = str(mode or 'single').lower()
        use_multi = mode in ('multi', 'multipeak', 'peaks', 'nms')

        if not use_multi:
            # ---- 训练同款：单中心 ----
            fallback = pocket_com
            if protein_residue_id_global is None:
                if self.use_cavity_side_select:
                    fallback = self._cavity_side_select_centers(
                        fallback, batch_protein, protein_pos, num_graphs,
                        protein_filenames=protein_filenames, esp_cache=esp_cache,
                    )
                return fallback.unsqueeze(1), pocket_com.new_ones(num_graphs, 1)
            try:
                pred = self.forward_votes(
                    protein_v, protein_pos, batch_protein,
                    protein_residue_id_global, protein_atom_name,
                    protein_filenames=protein_filenames, esp_cache=esp_cache,
                )
                if pred is None:
                    c = fallback
                else:
                    c = self.aggregate_site_centers(
                        pred['vote_xyz'], pred['vote_conf'], pred['batch_residue'],
                        num_graphs,
                        protein_pos=protein_pos, batch_protein=batch_protein,
                        protein_filenames=protein_filenames, esp_cache=esp_cache,
                    )
                bad = ~torch.isfinite(c).all(dim=-1)
                if bad.any():
                    c = c.clone()
                    c[bad] = pocket_com[bad]
                return c.unsqueeze(1), pocket_com.new_ones(num_graphs, 1)
            except Exception:
                if self.use_cavity_side_select:
                    fallback = self._cavity_side_select_centers(
                        fallback, batch_protein, protein_pos, num_graphs,
                        protein_filenames=protein_filenames, esp_cache=esp_cache,
                    )
                return fallback.unsqueeze(1), pocket_com.new_ones(num_graphs, 1)

        # ---- 可选：多峰按 score ----
        k = int(top_k if top_k is not None else self.site_top_k)
        fallback_c = pocket_com.unsqueeze(1).expand(-1, k, -1).contiguous()
        fallback_s = pocket_com.new_zeros(num_graphs, k)

        if protein_residue_id_global is None:
            if self.use_cavity_side_select:
                fallback_c = self._cavity_side_select_centers(
                    fallback_c, batch_protein, protein_pos, num_graphs,
                    protein_filenames=protein_filenames, esp_cache=esp_cache,
                )
            return fallback_c, fallback_s

        try:
            pred = self.forward_votes(
                protein_v, protein_pos, batch_protein,
                protein_residue_id_global, protein_atom_name,
                protein_filenames=protein_filenames, esp_cache=esp_cache,
            )
            if pred is None:
                return fallback_c, fallback_s
            centers, scores = self.predict_sites(
                pred['vote_xyz'], pred['vote_conf'], pred['batch_residue'], num_graphs,
                protein_pos=protein_pos, batch_protein=batch_protein,
                protein_filenames=protein_filenames, esp_cache=esp_cache,
                top_k=k,
            )
            bad = ~torch.isfinite(centers).all(dim=-1)  # [G,K]
            if bad.any():
                centers = centers.clone()
                for g in range(num_graphs):
                    centers[g, bad[g]] = pocket_com[g]
            return centers, scores
        except Exception:
            return fallback_c, fallback_s

    def gt_site_center(
        self, ligand_pos, batch_ligand, protein_pos=None, batch_protein=None,
        protein_filenames=None, esp_cache=None, num_graphs=None,
    ):
        if num_graphs is None:
            num_graphs = int(batch_ligand.max().item()) + 1
        gt = scatter_mean(ligand_pos, batch_ligand, dim=0, dim_size=num_graphs)
        if (
            self.site_gt_project_cavity
            and self.use_cavity_side_select
            and protein_pos is not None
            and batch_protein is not None
        ):
            gt = self._cavity_side_select_centers(
                gt, batch_protein, protein_pos, num_graphs,
                protein_filenames=protein_filenames, esp_cache=esp_cache,
            )
        return gt

    # ------------------------------------------------------------------
    # 训练一步
    # ------------------------------------------------------------------
    def get_site_loss(
        self, protein_pos, protein_v, batch_protein,
        ligand_pos, batch_ligand,
        protein_residue_id_global, protein_atom_name=None,
        protein_filenames=None, esp_cache=None,
        ligand_atomic_nums=None,
    ):
        zero = protein_pos.new_zeros(())
        results = {
            'loss': zero,
            'loss_residue_vote': zero,
            'loss_residue_vote_type': zero,
            'loss_residue_vote_conf': zero,
            'loss_site_center': zero,
            'site_center_rmse': zero,
        }
        if protein_residue_id_global is None:
            return results

        pred = self.forward_votes(
            protein_v, protein_pos, batch_protein,
            protein_residue_id_global, protein_atom_name,
            protein_filenames=protein_filenames, esp_cache=esp_cache,
        )
        if pred is None:
            return results

        loss_vote, loss_type, loss_conf = self.compute_vote_loss(
            pred['vote_offset'], pred['vote_type_logits'], pred['vote_conf'],
            pred['batch_residue'], pred['residue_pos'],
            ligand_pos, batch_ligand,
            ligand_atomic_nums=ligand_atomic_nums,
        )
        results['loss_residue_vote'] = loss_vote
        results['loss_residue_vote_type'] = loss_type
        results['loss_residue_vote_conf'] = loss_conf

        G = int(batch_protein.max().item()) + 1
        gt_center = self.gt_site_center(
            ligand_pos, batch_ligand, protein_pos, batch_protein,
            protein_filenames=protein_filenames, esp_cache=esp_cache, num_graphs=G,
        )
        pred_center = self.aggregate_site_centers(
            pred['vote_xyz'], pred['vote_conf'], pred['batch_residue'], G,
            protein_pos=protein_pos, batch_protein=batch_protein,
            protein_filenames=protein_filenames, esp_cache=esp_cache,
        )

        valid = (
            torch.isfinite(pred_center).all(dim=-1)
            & torch.isfinite(gt_center).all(dim=-1)
        )
        if valid.any():
            loss_site = (pred_center[valid] - gt_center[valid]).pow(2).sum(dim=-1).mean()
            rmse = (pred_center[valid] - gt_center[valid]).pow(2).sum(dim=-1).sqrt().mean()
        else:
            loss_site = zero
            rmse = zero

        results['loss_site_center'] = loss_site
        results['site_center_rmse'] = rmse
        results['pred_site_center'] = pred_center.detach()
        results['gt_site_center'] = gt_center.detach()

        results['loss'] = (
            self.loss_vote_weight * loss_vote
            + self.loss_vote_type_weight * loss_type
            + self.loss_vote_conf_weight * loss_conf
            + self.loss_site_center_weight * loss_site
        )
        return results
