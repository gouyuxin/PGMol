"""
SiteVoteNetESP + 口袋级配体原子数预测（独立新文件，不改 site_votenet_esp.py）。

共享 VoteNet 口袋/残基表征，额外接一个 atom-num head：
  residue_feat + vote_conf 加权池化 → MLP → 归一化原子数。

训练：
  python scripts/train_site_votenet_atomnum.py \\
    --config configs/training_site_votenet_atomnum.yml \\
    --pretrained /path/to/site_votenet/best.pt

推理：
  centers, scores, atom_nums = model.predict_sites_and_atom_num(...)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_mean, scatter_sum

from models.site_votenet_esp import SiteVoteNetESP


def normalize_atom_num(atom_num, min_val=3.0, max_val=106.0):
    return (atom_num - min_val) / (max_val - min_val)


def denormalize_atom_num(atom_num_norm, min_val=3.0, max_val=106.0):
    return atom_num_norm * (max_val - min_val) + min_val


class SiteVoteNetESPAtomNum(SiteVoteNetESP):
    """
    在 SiteVoteNetESP 上增加口袋级配体原子数头。

    新增参数（可通过 config.model 配置）：
      - atom_num_min / atom_num_max: 标签归一化范围（默认 3 / 106）
      - loss_atom_num_weight: 原子数损失权重（默认 0.3）
      - atom_num_dropout: head dropout（默认 0.1）
    """

    def __init__(self, config, protein_atom_feature_dim, device=None):
        super().__init__(config, protein_atom_feature_dim, device=device)
        m = config.model if hasattr(config, 'model') else config

        self.atom_num_min = float(getattr(m, 'atom_num_min', 3.0))
        self.atom_num_max = float(getattr(m, 'atom_num_max', 106.0))
        self.loss_atom_num_weight = float(getattr(m, 'loss_atom_num_weight', 0.3))
        atom_num_dropout = float(getattr(m, 'atom_num_dropout', 0.1))

        self.atom_num_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Dropout(atom_num_dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(atom_num_dropout),
            nn.Linear(self.hidden_dim // 2, 1),
        )
        # 末层零初始化，避免扰动已有预训练位点头的初期梯度
        nn.init.zeros_(self.atom_num_mlp[-1].weight)
        nn.init.zeros_(self.atom_num_mlp[-1].bias)

    # ------------------------------------------------------------------
    # forward：额外带回 residue_feat，避免训练/推理重复 encode
    # ------------------------------------------------------------------
    def forward_votes(
        self, protein_v, protein_pos, batch_protein,
        protein_residue_id_global, protein_atom_name=None,
        protein_filenames=None, esp_cache=None,
    ):
        pred = super().forward_votes(
            protein_v, protein_pos, batch_protein,
            protein_residue_id_global, protein_atom_name,
            protein_filenames=protein_filenames, esp_cache=esp_cache,
        )
        if pred is None:
            return None

        # 与父类 forward_votes 同步再取一次 residue_feat 成本高；
        # 这里直接复用父类路径的中间结果：父类未返回 residue_feat，
        # 故用 vote_feat - type_emb 反推（vote_feat = residue_feat + type_emb）。
        type_emb = self.residue_vote_type_emb(pred['vote_type_id'])  # [N,V,H]
        residue_feat = (pred['vote_feat'] - type_emb).mean(dim=1)    # [N,H]
        pred['residue_feat'] = residue_feat
        return pred

    # ------------------------------------------------------------------
    # 口袋级池化 + 原子数预测
    # ------------------------------------------------------------------
    def pool_pocket_feat(self, residue_feat, vote_conf, batch_residue, num_graphs):
        """
        用 vote_conf 对残基特征做加权平均 → [G, H]。
        vote_conf: [N_res] 或 [N_res, V]
        """
        if vote_conf.dim() == 2:
            w = F.softplus(vote_conf / max(self.vote_conf_temperature, 1e-6)).mean(dim=-1)
        else:
            w = F.softplus(vote_conf / max(self.vote_conf_temperature, 1e-6))
        w = w.clamp_min(1e-6)
        feat_sum = scatter_sum(
            residue_feat * w.unsqueeze(-1), batch_residue, dim=0, dim_size=num_graphs,
        )
        w_sum = scatter_sum(w, batch_residue, dim=0, dim_size=num_graphs).clamp_min(1e-6)
        return feat_sum / w_sum.unsqueeze(-1)

    def predict_atom_num_from_votes(self, residue_feat, vote_conf, batch_residue, num_graphs):
        """返回归一化原子数 [G]。"""
        h_pocket = self.pool_pocket_feat(residue_feat, vote_conf, batch_residue, num_graphs)
        return self.atom_num_mlp(h_pocket).squeeze(-1)

    @staticmethod
    def ligand_atom_num_gt(batch_ligand, num_graphs):
        ones = torch.ones(batch_ligand.size(0), device=batch_ligand.device, dtype=torch.float)
        return scatter_sum(ones, batch_ligand, dim=0, dim_size=num_graphs)

    def compute_atom_num_loss(self, pred_norm, gt_atom_num):
        gt_norm = normalize_atom_num(
            gt_atom_num.float(), self.atom_num_min, self.atom_num_max,
        )
        return F.smooth_l1_loss(pred_norm, gt_norm)

    # ------------------------------------------------------------------
    # 训练：站点损失 + 原子数损失（单次 forward）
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
            'loss_atom_num': zero,
            'atom_num_mae': zero,
            'pred_atom_num': None,
            'gt_atom_num': None,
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

        pred_norm = self.predict_atom_num_from_votes(
            pred['residue_feat'], pred['vote_conf'], pred['batch_residue'], G,
        )
        gt_atom_num = self.ligand_atom_num_gt(batch_ligand, G)
        loss_atom = self.compute_atom_num_loss(pred_norm, gt_atom_num)
        pred_atom = denormalize_atom_num(
            pred_norm.detach(), self.atom_num_min, self.atom_num_max,
        )
        results['loss_atom_num'] = loss_atom
        results['atom_num_mae'] = (pred_atom - gt_atom_num).abs().mean()
        results['pred_atom_num'] = pred_atom
        results['gt_atom_num'] = gt_atom_num.detach()

        results['loss'] = (
            self.loss_vote_weight * loss_vote
            + self.loss_vote_type_weight * loss_type
            + self.loss_vote_conf_weight * loss_conf
            + self.loss_site_center_weight * loss_site
            + self.loss_atom_num_weight * loss_atom
        )
        return results

    # ------------------------------------------------------------------
    # 推理：中心 + 原子数（单次 forward）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_sites_and_atom_num(
        self, protein_v, protein_pos, batch_protein,
        protein_residue_id_global, protein_atom_name=None,
        protein_filenames=None, esp_cache=None,
        top_k=None, mode='single',
        atom_num_std=0.0, round_atom_num=True,
    ):
        """
        返回:
          centers [G,K,3], scores [G,K], atom_nums [G] (int 或 float)
        """
        num_graphs = int(batch_protein.max().item()) + 1
        pocket_com = scatter_mean(protein_pos, batch_protein, dim=0)
        mode_l = str(mode or 'single').lower()
        use_multi = mode_l in ('multi', 'multipeak', 'peaks', 'nms')
        k = int(top_k if top_k is not None else self.site_top_k)

        fallback_atom = (
            scatter_sum(
                torch.ones(protein_pos.size(0), device=protein_pos.device),
                batch_protein, dim=0, dim_size=num_graphs,
            ) * 0.1 + 20.0
        )

        if protein_residue_id_global is None:
            centers = pocket_com.unsqueeze(1)
            scores = pocket_com.new_ones(num_graphs, 1)
            atom_nums = fallback_atom
        else:
            try:
                pred = self.forward_votes(
                    protein_v, protein_pos, batch_protein,
                    protein_residue_id_global, protein_atom_name,
                    protein_filenames=protein_filenames, esp_cache=esp_cache,
                )
                if pred is None:
                    centers = pocket_com.unsqueeze(1)
                    scores = pocket_com.new_ones(num_graphs, 1)
                    atom_nums = fallback_atom
                else:
                    if use_multi:
                        centers, scores = self.predict_sites(
                            pred['vote_xyz'], pred['vote_conf'], pred['batch_residue'],
                            num_graphs,
                            protein_pos=protein_pos, batch_protein=batch_protein,
                            protein_filenames=protein_filenames, esp_cache=esp_cache,
                            top_k=k,
                        )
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
                        centers = c.unsqueeze(1)
                        scores = pocket_com.new_ones(num_graphs, 1)

                    pred_norm = self.predict_atom_num_from_votes(
                        pred['residue_feat'], pred['vote_conf'],
                        pred['batch_residue'], num_graphs,
                    )
                    if atom_num_std and atom_num_std > 0:
                        pred_norm = pred_norm + torch.randn_like(pred_norm) * float(atom_num_std)
                    pred_norm = pred_norm.clamp(0.0, 1.0)
                    atom_nums = denormalize_atom_num(
                        pred_norm, self.atom_num_min, self.atom_num_max,
                    )
            except Exception:
                centers = pocket_com.unsqueeze(1)
                scores = pocket_com.new_ones(num_graphs, 1)
                atom_nums = fallback_atom

        if round_atom_num:
            atom_nums = atom_nums.round().clamp(min=1).long()
        return centers, scores, atom_nums

    def freeze_backbone(self):
        """只训练 atom_num_mlp，冻住 VoteNet 主体。"""
        for name, param in self.named_parameters():
            if name.startswith('atom_num_mlp'):
                param.requires_grad = True
            else:
                param.requires_grad = False

    def unfreeze_all(self):
        for param in self.parameters():
            param.requires_grad = True

    def load_pretrained_site_ckpt(self, ckpt_path, map_location='cpu', strict_backbone=False):
        """
        加载原 SiteVoteNetESP ckpt；atom_num_mlp 保持随机/零初始化。
        返回 (missing_keys, unexpected_keys)。
        """
        ckpt = torch.load(ckpt_path, map_location=map_location)
        state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
        # 去掉 DDP 前缀
        if any(k.startswith('module.') for k in state):
            state = {k.replace('module.', '', 1): v for k, v in state.items()}
        # 过滤掉不属于本模型的键
        model_keys = set(self.state_dict().keys())
        filtered = {k: v for k, v in state.items() if k in model_keys}
        incompatible = self.load_state_dict(filtered, strict=False)
        if strict_backbone:
            missing_backbone = [
                k for k in incompatible.missing_keys if not k.startswith('atom_num_mlp')
            ]
            if missing_backbone:
                raise RuntimeError(
                    f'backbone missing keys when loading pretrained: {missing_backbone[:10]}'
                )
        return incompatible
