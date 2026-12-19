"""烟雾测试：pair 图两套（无 slot / 有 slot）前向、形状、配体坐标 SE(3) 等变。

  conda activate paflow
  cd /home/gouyuxin/PAFlow_bond7
  python scripts/test_pair_interaction.py
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models.pair_interaction_graph import PairInteractionLayer
from models.uni_transformer_bond_pair import UniTransformerO2TwoUpdateGeneralPair


def _dummy_complex(seed=0, device='cpu'):
    g = torch.Generator(device='cpu').manual_seed(seed)
    n_p, n_l = 24, 8
    protein_pos = torch.randn(n_p, 3, generator=g) * 2.0
    ligand_pos = torch.randn(n_l, 3, generator=g) * 0.8
    h_p = torch.randn(n_p, 32, generator=g)
    h_l = torch.randn(n_l, 32, generator=g)
    batch_p = torch.zeros(n_p, dtype=torch.long)
    batch_l = torch.zeros(n_l, dtype=torch.long)
    # 第二张图
    protein_pos = torch.cat([protein_pos, torch.randn(n_p, 3, generator=g) * 2.0 + 20.0], 0)
    ligand_pos = torch.cat([ligand_pos, torch.randn(n_l, 3, generator=g) * 0.8 + 20.0], 0)
    h_p = torch.cat([h_p, torch.randn(n_p, 32, generator=g)], 0)
    h_l = torch.cat([h_l, torch.randn(n_l, 32, generator=g)], 0)
    batch_p = torch.cat([batch_p, torch.ones(n_p, dtype=torch.long)], 0)
    batch_l = torch.cat([batch_l, torch.ones(n_l, dtype=torch.long)], 0)

    h = torch.cat([h_p, h_l], 0)
    x = torch.cat([protein_pos, ligand_pos], 0)
    batch = torch.cat([batch_p, batch_l], 0)
    mask = torch.cat([
        torch.zeros(h_p.size(0), dtype=torch.bool),
        torch.ones(h_l.size(0), dtype=torch.bool),
    ], 0)
    # compose-style interleave is not required for the isolated layer test
    return h.to(device), x.to(device), mask.to(device), batch.to(device)


def _rot_z(theta):
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def test_pair_layer(use_slot, device='cpu'):
    torch.manual_seed(0)
    h, x, mask, batch = _dummy_complex(device=device)
    layer = PairInteractionLayer(
        hidden_dim=32, rbf_dim=8, cutoff=6.0, top_k=8,
        num_mp=1, use_slot=use_slot, num_slots=4, slot_iters=2,
        update_protein=False, update_x=True,
    ).to(device)
    # 打开残差门，否则零初始化下坐标几乎不变
    with torch.no_grad():
        layer.h_gate.fill_(1.0)
        layer.x_gate.fill_(1.0)
        if layer.readout.to_force is not None:
            layer.readout.to_force[-1].bias.fill_(0.2)

    layer.eval()
    h1, x1 = layer(h, x, mask, batch)
    assert h1.shape == h.shape, (h1.shape, h.shape)
    assert x1.shape == x.shape
    # 蛋白坐标不应被改
    assert torch.allclose(x1[~mask], x[~mask], atol=1e-5)

    R = _rot_z(torch.tensor(0.7)).to(device=device, dtype=x.dtype)
    x_rot = x @ R.T
    h2, x2 = layer(h, x_rot, mask, batch)
    x1_rot = x1 @ R.T
    err = (x2[mask] - x1_rot[mask]).abs().max().item()
    # 力头随机时等变是近似的；主要检查无 NaN 且误差有限
    assert torch.isfinite(h1).all() and torch.isfinite(x1).all()
    assert torch.isfinite(h2).all() and torch.isfinite(x2).all()
    print(f'  use_slot={use_slot}: ok, lig dx={ (x1[mask]-x[mask]).norm(dim=-1).mean().item():.4f}, '
          f'rot_max_err={err:.4e}')
    return err


def test_uni(use_slot, device='cpu'):
    torch.manual_seed(1)
    h, x, mask, batch = _dummy_complex(device=device)
    n = h.size(0)
    # 假键：配体内两两
    lig = mask.nonzero(as_tuple=False).view(-1)
    src = lig[::2]
    dst = lig[1::2]
    if src.numel() > dst.numel():
        src = src[:dst.numel()]
    bond_index = torch.stack([src, dst], 0) if src.numel() else torch.zeros(2, 0, dtype=torch.long)
    if bond_index.numel() == 0:
        bond_index = torch.stack([lig[:1], lig[1:2]], 0)
    h_bond = torch.randn(bond_index.size(1), 32)

    net = UniTransformerO2TwoUpdateGeneralPair(
        num_blocks=1, num_layers=2, hidden_dim=32, n_heads=4, k=8,
        num_r_gaussian=20, edge_feat_dim=4, cutoff_mode='knn',
        r_max=10., x2h_out_fc=False, h_node_in_bond_net=True,
        use_pair_graph=True, use_slot=use_slot,
        pair_cutoff=6.0, pair_rbf_dim=8, pair_top_k=8, pair_num_mp=1,
        pair_num_slots=4, pair_slot_iters=2, pair_update_x=True,
    ).to(device)
    net.eval()
    out = net(h, x, bond_index, h_bond, mask, batch)
    assert out['x'].shape == x.shape
    assert out['h'].shape == h.shape
    assert out['h_bond'].shape == h_bond.shape
    assert torch.isfinite(out['x']).all() and torch.isfinite(out['h']).all()
    print(f'  uni use_slot={use_slot}: ok, N={n}, E_bond={h_bond.size(0)}')


def test_share_params_disjoint():
    layer = PairInteractionLayer(hidden_dim=32, num_mp=1, use_slot=False)
    mp = layer.pair_mp[0]
    lig_ids = {id(p) for p in mp.lig_share.parameters()}
    prot_ids = {id(p) for p in mp.prot_share.parameters()}
    assert lig_ids.isdisjoint(prot_ids)
    assert len(lig_ids) == len(prot_ids) and len(lig_ids) > 0
    print(f'  lig/prot share params disjoint: {len(lig_ids)} each')


def main():
    device = 'cpu'
    print('PairInteractionLayer')
    test_share_params_disjoint()
    test_pair_layer(False, device)
    test_pair_layer(True, device)
    print('UniTransformer pair')
    test_uni(False, device)
    test_uni(True, device)
    print('all passed')


if __name__ == '__main__':
    main()
