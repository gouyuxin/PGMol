"""按当前分子自行决定要不要换键图、要不要再修一轮坐标。

不读口袋编号。现有采样、预算和 pv 搜索都不改。

- 边重建失败：从最后一次键头 logits 再抽几张图，留下能重建且稠合原子最少的一张。
  都重建失败就保持原图。
- 原图能重建：不换键。小步搜索之后距离违反还在，只对违反原子再降一轮，
  步长仍是 0.08 Å、上限 0.35 Å。违反变多或蛋白冲突变多就退回。
"""
from __future__ import annotations

import torch
from rdkit import Chem

_DRAWS = 4
_RECON = {
    "max_strict_atoms": 8,
    "max_permutations": 256,
    "max_actions_per_perm": 64,
    "skip_strict_aromatic_fix": False,
}


def inject_sample_source(src: str) -> str:
    """在采样脚本源码里挂上本模块。不改磁盘上的原文件。"""
    imp = "from rdkit import Chem\n"
    if imp not in src:
        raise RuntimeError("未找到采样脚本的 rdkit 导入，无法挂自适应")
    src = src.replace(
        imp,
        imp + "from utils.adaptive_bond import adapt_refine, capture_bond_logits, stash_bond_logits\n",
        1,
    )
    call = "    r = model.sample_guided_flow_VP("
    if call not in src:
        raise RuntimeError("未找到 sample_guided_flow_VP 调用")
    src = src.replace(call, "    capture_bond_logits(model)\n" + call, 1)
    ret = "    return batch, batch_data\n"
    if ret not in src:
        raise RuntimeError("未找到采样 batch 返回")
    src = src.replace(
        ret,
        "    stash_bond_logits(model, batch_data, r['ligand_edge_batch'])\n" + ret,
        1,
    )
    old = (
        "                pv_info = _maybe_pv_refine(\n"
        "                    model, output_mol, batch_data, k, ligand_atom_mode, verbose_recon,\n"
        "                )\n"
    )
    new = (
        "                pv_info = adapt_refine(\n"
        "                    model, output_mol, batch_data, k, ligand_atom_mode, verbose_recon,\n"
        "                    base_refine=_maybe_pv_refine,\n"
        "                )\n"
    )
    if old not in src:
        raise RuntimeError("未找到 _maybe_pv_refine 调用")
    return src.replace(old, new, 1)


def capture_bond_logits(model):
    """记下键头最后一次输出，供重建失败时重抽。"""
    if getattr(model, "_adapt_hooked", False):
        return
    def _hook(_module, _inputs, output):
        model._adapt_bond_logits = output.detach()
    model.bond_inference.register_forward_hook(_hook)
    model._adapt_hooked = True


def stash_bond_logits(model, batch_data, edge_batch):
    logits = getattr(model, "_adapt_bond_logits", None)
    if logits is None:
        return
    edge_batch = edge_batch.detach().cpu().long().view(-1)
    logits = logits.detach().cpu()
    if logits.shape[0] != edge_batch.shape[0]:
        return
    for i, output_mol in enumerate(batch_data["outputs_list"]):
        output_mol["bond_logits"] = logits[edge_batch == i]


def _fused_atoms(mol) -> int:
    ri = mol.GetRingInfo()
    return sum(1 for atom in mol.GetAtoms() if ri.NumAtomRings(atom.GetIdx()) > 1)


def _reconstruct(output_mol):
    from utils import data as utils_data
    from utils.sample_utils import MolReconsError, decode_data_discrete_ligand
    from utils.sample_utils_safe_recon import reconstruct_from_generated_with_edges_safe

    mol_info = decode_data_discrete_ligand(
        pred_info=output_mol["pred"],
        edge_index=output_mol["edge_index"],
        include_bond=True,
        ligand_atom_mode="add_aromatic",
        num_bond_classes=len(utils_data.BOND_TYPES),
    )
    try:
        mol = reconstruct_from_generated_with_edges_safe(
            mol_info, add_edge="predicted", **_RECON,
        )
    except MolReconsError:
        return None
    smiles = Chem.MolToSmiles(mol)
    if "." in smiles:
        return None
    return mol


def _draw(logits: torch.Tensor) -> torch.Tensor:
    uniform = torch.rand_like(logits)
    gumbel = -torch.log(-torch.log(uniform.clamp_min(1e-30)) + 1e-30)
    return (logits + gumbel).argmax(dim=-1)


def _maybe_resample(output_mol, verbose: bool) -> bool:
    """当前图重建失败时才换键。成功则保持原图。"""
    if _reconstruct(output_mol) is not None:
        return False
    logits = output_mol.get("bond_logits")
    current = output_mol["pred"][2]
    if logits is None or logits.shape[0] != current.shape[0]:
        return False
    best_edge = None
    best_fused = None
    seen = {tuple(int(x) for x in current.view(-1).tolist())}
    for _ in range(_DRAWS):
        drawn = _draw(logits).to(dtype=current.dtype)
        key = tuple(int(x) for x in drawn.view(-1).tolist())
        if key in seen:
            continue
        seen.add(key)
        trial = {
            "pred": [output_mol["pred"][0], output_mol["pred"][1], drawn],
            "edge_index": output_mol["edge_index"],
        }
        mol = _reconstruct(trial)
        if mol is None:
            continue
        fused = _fused_atoms(mol)
        if best_fused is None or fused < best_fused:
            best_fused = fused
            best_edge = drawn
    if best_edge is None:
        if verbose:
            print("[adapt] resample none", flush=True)
        return False
    output_mol["pred"][2] = best_edge
    if verbose:
        print(f"[adapt] resample fused={best_fused}", flush=True)
    return True


def _protein_of(batch_data, k):
    prot_batch = batch_data.get("protein_batch")
    if prot_batch is None or batch_data.get("protein_pos") is None:
        return None, None
    sel = prot_batch == k
    return batch_data["protein_pos"][sel], batch_data["protein_z"][sel]


def _state_of(output_mol, ligand_atom_mode):
    from utils.pv_geom_search import MolState, _undirected_bonds
    from utils.transforms import get_atomic_number_from_index

    pred = output_mol["pred"]
    v_cls = pred[0]
    if v_cls.dim() > 1:
        v_cls = v_cls.argmax(dim=-1)
    v_cls = v_cls.long().view(-1).cpu()
    pos = pred[1].detach().float().cpu()
    edge_type = pred[2].detach().long().cpu().view(-1)
    edge_index = output_mol["edge_index"].detach().long().cpu()
    elements = torch.tensor(
        get_atomic_number_from_index(v_cls, mode=ligand_atom_mode), dtype=torch.long,
    )
    bond_ij, orders, _slots = _undirected_bonds(edge_index, edge_type)
    if pos.shape[0] < 2 or orders.numel() == 0:
        return None
    return MolState(pos, bond_ij, orders), elements


def _extra_pass(output_mol, batch_data, k, ligand_atom_mode, config, verbose: bool):
    """图能重建且违反还在时，对违反原子再降一轮。变差则退回。"""
    from utils.pv_geom_search import MolState, coord_descent, verify
    from utils.qrg_geom import protein_clash_count

    if _reconstruct(output_mol) is None:
        return
    built = _state_of(output_mol, ligand_atom_mode)
    if built is None:
        return
    state, elements = built
    loss, detail = verify(state, elements)
    mask = detail.get("mask")
    if loss <= 0 or mask is None or not bool(mask.any()):
        return
    protein_pos, protein_z = _protein_of(batch_data, k)
    prot_before = 0
    if protein_pos is not None and protein_z is not None and protein_pos.numel():
        prot_before = protein_clash_count(
            state.pos, protein_pos.detach().float().cpu(), elements, protein_z.detach().long().cpu().view(-1),
        )
    new_pos = coord_descent(
        state, elements, mask, steps=config.coord_steps, lr=config.coord_lr, clip=config.step_clip,
    )
    trial = MolState(new_pos, state.bond_ij, state.orders)
    trial_loss, _trial_detail = verify(trial, elements)
    prot_after = prot_before
    if protein_pos is not None and protein_z is not None and protein_pos.numel():
        prot_after = protein_clash_count(
            trial.pos, protein_pos.detach().float().cpu(), elements, protein_z.detach().long().cpu().view(-1),
        )
    if trial_loss < loss and prot_after <= prot_before:
        output_mol["pred"][1] = new_pos.to(
            dtype=output_mol["pred"][1].dtype, device=output_mol["pred"][1].device,
        )
        sl = slice(
            int(batch_data["ligand_cum_atoms"][k]),
            int(batch_data["ligand_cum_atoms"][k + 1]),
        )
        batch_data["ligand_pos_array"][sl] = new_pos.numpy().astype("float64")
        if verbose:
            print(
                f"[adapt] extra {loss:.0f}->{trial_loss:.0f} prot {prot_before}->{prot_after}",
                flush=True,
            )
        return
    if verbose:
        print(
            f"[adapt] extra revert {loss:.0f}->{trial_loss:.0f} prot {prot_before}->{prot_after}",
            flush=True,
        )


def adapt_refine(
    model, output_mol, batch_data, k, ligand_atom_mode, verbose_recon, base_refine,
):
    """先按重建结果决定键图，再走原来的小步搜索，最后按剩余违反决定要不要再修一轮。"""
    from utils.pv_geom_search import PVConfig

    if not getattr(model, "pv_geom_search", False):
        return None
    config = getattr(model, "pv_config", None) or PVConfig()
    _maybe_resample(output_mol, verbose_recon)
    info = base_refine(model, output_mol, batch_data, k, ligand_atom_mode, verbose_recon)
    _extra_pass(output_mol, batch_data, k, ligand_atom_mode, config, verbose_recon)
    return info


def _self_check():
    from rdkit.Chem import AllChem

    benzene = Chem.MolFromSmiles("c1ccccc1")
    naph = Chem.MolFromSmiles("c1ccc2ccccc2c1")
    assert _fused_atoms(benzene) == 0
    assert _fused_atoms(naph) > 0

    from utils.pv_geom_search import MolState, PVConfig, verify

    stretched = MolState(
        torch.tensor([[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]]),
        torch.tensor([[0, 1]]),
        torch.tensor([1]),
    )
    carbon = torch.tensor([6, 6])
    before, detail = verify(stretched, carbon)
    assert before > 0 and bool(detail["mask"].any())
    config = PVConfig()
    from utils.pv_geom_search import coord_descent
    moved = coord_descent(
        stretched, carbon, detail["mask"], steps=config.coord_steps, lr=config.coord_lr, clip=config.step_clip,
    )
    after, _ = verify(MolState(moved, stretched.bond_ij, stretched.orders), carbon)
    assert after < before, (before, after)

    class _Logits:
        def __init__(self):
            self.bond_inference = torch.nn.Linear(1, 1)
            self._adapt_hooked = False
            self.pv_geom_search = False

    model = _Logits()
    capture_bond_logits(model)
    assert model._adapt_hooked
    print("adaptive_bond ok")


if __name__ == "__main__":
    import os
    import sys
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    _self_check()
