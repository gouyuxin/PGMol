"""采样后的提案–验证几何搜索。

对应 ProteoCraft（提案梯度与完整验证分开，粗到细分配验证预算）：

- 提案：只在末端坐标上求 PoseBusters 距离界、双键平面和过平饱和环的梯度，前缀停止梯度。
  键级 logits 的变化量定义单键编辑收益，与 mutation_proposer 的
  ``Δ = (θ'新 - θ新) - (θ'旧 - θ旧)`` 相同。
- Stage A：整树 UCB，一次展开同时放入坐标提案、argmax 键级提案和多位点键编辑。
  ``U = -W/N + C * sqrt(log N_total / N)``，与 ``stage_a_tree.StageATree.ucb_score`` 一致。
- Stage B：从 Stage A 的最优状态出发，只做单原子或单键编辑。
  ``U = q + C * P * sqrt(N) / (1 + n)``，与 ``stage_b_tree.StageBTree.puct_score`` 一致。
- 验证：无梯度的违反计数，尺子是放宽后的 RDKit 距离几何界，不是 109.5°/120°/180°。
  该计数不写回生成器。官方 PoseBusters 仍在采样之外评估。
  蛋白最小距离在搜索之后单独推开，不并进键角损失。

不读取 ProLIF，也不改动流模型权重。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from utils.transforms import get_atomic_number_from_index

# 共价半径（Å）。理想键长 = (r_i + r_j) * 键级缩放。
_COVALENT = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02}
_BOND_SCALE = {1: 1.00, 2: 0.86, 3: 0.78, 4: 0.92}
_VDW = {1: 1.20, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47, 15: 1.80, 16: 1.80, 17: 1.75}
_MAX_VALENCE = {1: 1.0, 6: 4.0, 7: 3.0, 8: 2.0, 9: 1.0, 15: 5.0, 16: 6.0, 17: 1.0}
_ORDER_VALENCE = {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0, 4: 1.5}
_ORDERS = (1, 2, 3, 4)

_LEN_TOL = 0.25
_ANG_TOL = 15.0
_CLASH_FRAC = 0.75


@dataclass
class PVConfig:
    stage_a_rounds: int = 4
    stage_b_rounds: int = 4
    coord_steps: int = 8
    logit_steps: int = 4
    coord_lr: float = 0.08
    logit_lr: float = 0.8
    step_clip: float = 0.35
    ucb_c: float = 1.0
    puct_c: float = 1.5
    k_max: int = 4
    rho: float = 0.3
    max_actions: int = 4


@dataclass
class MolState:
    pos: torch.Tensor
    bond_ij: torch.Tensor
    orders: torch.Tensor

    def clone(self) -> "MolState":
        return MolState(self.pos.detach().clone(), self.bond_ij.detach().clone(), self.orders.detach().clone())


@dataclass
class _Node:
    node_id: int
    state: MolState
    loss: float
    detail: dict
    prior: float = 1.0
    w: float = 0.0
    visit: int = 1
    parent: "_Node | None" = None
    children: list = field(default_factory=list)
    expanded: bool = False
    untried: list = field(default_factory=list)

    @property
    def q(self) -> float:
        return -self.w / max(self.visit, 1)


def _lookup(z, table, default):
    out = torch.full(z.shape, float(default), dtype=torch.float32)
    for elem, value in table.items():
        out = torch.where(z == int(elem), torch.full_like(out, float(value)), out)
    return out


def ideal_bond_length(z_i, z_j, order):
    scale = _BOND_SCALE[int(order)]
    return (_lookup(z_i, _COVALENT, 0.77) + _lookup(z_j, _COVALENT, 0.77)) * scale


def _ideal_angle_deg(orders, bond_ij, center, n_atom):
    """中心原子的理想键角：三键 180°，双键或芳香键 120°，否则 109.5°。"""
    max_order = torch.zeros(n_atom, dtype=torch.long)
    if bond_ij.numel():
        for endpoint in (bond_ij[:, 0], bond_ij[:, 1]):
            for atom, order in zip(endpoint.tolist(), orders.tolist()):
                if int(order) > int(max_order[atom]):
                    max_order[atom] = int(order)
    local = max_order[center]
    ideal = torch.full((center.shape[0],), 109.5)
    ideal = torch.where(local >= 2, torch.full_like(ideal, 120.0), ideal)
    ideal = torch.where(local >= 3, torch.full_like(ideal, 180.0), ideal)
    return ideal


def _adjacency(n_atom, bond_ij):
    adj = [[] for _ in range(n_atom)]
    for i, j in bond_ij.tolist():
        adj[i].append(j)
        adj[j].append(i)
    return adj


def build_geometry(state: MolState, elements: torch.Tensor):
    """PoseBusters 距离界。键图不变时由 qrg_geom 缓存。"""
    from utils.qrg_geom import graph_bounds, tensors_on

    bounds = graph_bounds(
        elements.detach().cpu().tolist(),
        state.bond_ij.detach().cpu().tolist(),
        state.orders.detach().cpu().tolist(),
    )
    spec = tensors_on(bounds, state.pos.device, state.pos.dtype)
    spec["orders"] = state.orders
    spec["elements"] = elements
    return spec


def _distances(pos, pair_ij):
    if pair_ij.numel() == 0:
        return pos.new_zeros(0)
    return (pos[pair_ij[:, 0]] - pos[pair_ij[:, 1]]).norm(dim=-1)


def _cosines(pos, triples):
    if triples.numel() == 0:
        return pos.new_zeros(0)
    v1 = pos[triples[:, 0]] - pos[triples[:, 1]]
    v2 = pos[triples[:, 2]] - pos[triples[:, 1]]
    cos = (v1 * v2).sum(-1) / v1.norm(dim=-1).clamp_min(1e-8) / v2.norm(dim=-1).clamp_min(1e-8)
    return cos.clamp(-1.0 + 1e-5, 1.0 - 1e-5)


_DETAIL_KEYS = ("n_len", "n_ang", "n_clash", "n_flat", "n_ring")


def verify(state: MolState, elements: torch.Tensor):
    """完整验证：超出 PoseBusters 放宽距离界的条数。梯度不回传。"""
    from utils.qrg_geom import violation_counts, violation_mask

    with torch.no_grad():
        geom = build_geometry(state, elements)
        counts = violation_counts(state.pos, geom)
        mask = violation_mask(state.pos, geom, counts)
        if bool(mask.any()) and geom["bond_ij"].numel():
            grown = mask.clone()
            for i, j in geom["bond_ij"].tolist():
                if mask[i]:
                    grown[j] = True
                if mask[j]:
                    grown[i] = True
            mask = grown
    total = float(sum(counts[k] for k in _DETAIL_KEYS))
    counts["mask"] = mask
    return total, counts


def _energy_terms(pos, geom, pos_ref, mask):
    from utils.qrg_geom import hinge_loss

    geometry = hinge_loss(pos, geom)
    anchor = (((pos - pos_ref) ** 2).sum(-1) * mask.float()).mean()
    return geometry, anchor


def _normalized_grad(loss, pos, mask):
    if not loss.requires_grad:
        return torch.zeros_like(pos)
    grad = torch.autograd.grad(loss, pos, retain_graph=True, allow_unused=True)[0]
    if grad is None:
        return torch.zeros_like(pos)
    grad = torch.nan_to_num(grad) * mask.float().unsqueeze(-1)
    norm = grad.norm()
    if float(norm) < 1e-8:
        return torch.zeros_like(pos)
    return grad / norm


def _break_collinear(pos, geom, mask):
    """180° 附近余弦损失的一阶梯度为零，沿键的垂向推开 0.05 Å。"""
    pos = pos.clone()
    triples = geom["triples"]
    if triples.numel() == 0:
        return pos
    v1 = pos[triples[:, 0]] - pos[triples[:, 1]]
    v2 = pos[triples[:, 2]] - pos[triples[:, 1]]
    cross = torch.cross(v1, v2, dim=-1).norm(dim=-1)
    scale = v1.norm(dim=-1) * v2.norm(dim=-1)
    straight = (cross < 1e-3 * scale) & (geom["ideal_deg"] < 150)
    if not bool(straight.any()):
        return pos
    idx = int(straight.nonzero()[0])
    a, j, b = (int(x) for x in triples[idx].tolist())
    direction = pos[a] - pos[j]
    axis = pos.new_tensor([0.0, 0.0, 1.0])
    if direction.norm() < 1e-6 or abs(float(direction[2])) > 0.9 * float(direction.norm()):
        axis = pos.new_tensor([0.0, 1.0, 0.0])
    nudge = torch.cross(direction, axis, dim=0)
    if float(nudge.norm()) < 1e-8:
        return pos
    nudge = nudge / nudge.norm() * 0.05
    target = a if bool(mask[a]) else (b if bool(mask[b]) else j)
    pos[target] = pos[target] + nudge
    return pos


def coord_descent(state, elements, mask, steps, lr, clip):
    """截断一步：坐标前缀停止梯度，只更新掩码原子。步长仍是 pv1 的绝对尺度。"""
    if steps <= 0 or not bool(mask.any()):
        return state.pos.detach().clone()
    geom = build_geometry(state, elements)
    if not geom["ok"]:
        return state.pos.detach().clone()
    pos_ref = state.pos.detach()
    pos = pos_ref.clone().requires_grad_(True)
    weights = (1.0, 0.05)
    for _ in range(int(steps)):
        terms = _energy_terms(pos, geom, pos_ref, mask)
        grad = torch.zeros_like(pos)
        for weight, term in zip(weights, terms):
            grad = grad + float(weight) * _normalized_grad(term, pos, mask)
        step = -float(lr) * grad
        norm = step.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        step = step * (float(clip) / norm).clamp(max=1.0)
        step = step * mask.float().unsqueeze(-1)
        if int(mask.sum()) >= 2:
            mean = step.sum(dim=0, keepdim=True) / mask.float().sum().clamp_min(1.0)
            step = (step - mean) * mask.float().unsqueeze(-1)
        pos = (pos.detach() + step).requires_grad_(True)
    return pos.detach()


def _col_of(order):
    return {1: 0, 2: 1, 3: 2, 4: 3}[int(order)]


def logit_descent(state, elements, steps, lr):
    """键级 logits 上的长度提案。不提供降成无键的类别。"""
    bond_ij = state.bond_ij
    orders = state.orders
    n_bond = int(orders.shape[0])
    logits = torch.full((n_bond, 4), -2.0)
    if n_bond == 0:
        return logits, logits.clone()
    for row, order in enumerate(orders.tolist()):
        logits[row, _col_of(order)] = 4.0
    old = logits.clone()
    if steps <= 0:
        return old, old.clone()
    ei = elements[bond_ij[:, 0]]
    ej = elements[bond_ij[:, 1]]
    ideals = torch.stack([ideal_bond_length(ei, ej, order) for order in _ORDERS], dim=-1)
    dist = _distances(state.pos.detach(), bond_ij).detach()
    logits = old.clone().requires_grad_(True)
    for _ in range(int(steps)):
        prob = torch.softmax(logits, dim=-1)
        ideal = (prob * ideals).sum(-1)
        loss = ((dist - ideal) ** 2).mean()
        grad = torch.autograd.grad(loss, logits)[0]
        grad = torch.nan_to_num(grad)
        norm = grad.norm()
        if float(norm) > 1e-8:
            grad = grad / norm
        logits = (logits.detach() - float(lr) * grad).requires_grad_(True)
    return old, logits.detach()


def mutation_benefit(logits_before, logits_after, orders):
    """``Δ(c→a) = (θ'a - θa) - (θ'c - θc)``。"""
    delta = logits_after - logits_before
    benefit = []
    for row, order in enumerate(orders.tolist()):
        current = _col_of(order)
        for col, new_order in enumerate(_ORDERS):
            if col == current:
                continue
            benefit.append((float(delta[row, col] - delta[row, current]), row, int(new_order)))
    benefit.sort(key=lambda item: item[0], reverse=True)
    return benefit


def _valence(orders, bond_ij, n_atom):
    val = torch.zeros(n_atom)
    for (i, j), order in zip(bond_ij.tolist(), orders.tolist()):
        contrib = _ORDER_VALENCE[int(order)]
        val[i] += contrib
        val[j] += contrib
    return val


def valence_allows(old_orders, new_orders, bond_ij, elements):
    """编辑不得把原子价推过表上限；已经超限的原子不允许再升高。"""
    n_atom = int(elements.shape[0])
    old_v = _valence(old_orders, bond_ij, n_atom)
    new_v = _valence(new_orders, bond_ij, n_atom)
    limit = _lookup(elements, _MAX_VALENCE, 4.0)
    increased = new_v > old_v + 1e-6
    over = new_v > limit + 1e-6
    return not bool((increased & over).any())


def _apply_orders(state, edits):
    orders = state.orders.clone()
    for row, order in edits:
        orders[row] = int(order)
    if not valence_allows(state.orders, orders, state.bond_ij, _apply_orders.elements):
        return None
    return MolState(state.pos.detach().clone(), state.bond_ij, orders)


def propose_candidates(state, elements, detail, config: PVConfig):
    """一次提案优化，产出坐标候选、argmax 键级候选和多位点候选。"""
    _apply_orders.elements = elements
    refined = coord_descent(
        state, elements, detail["mask"], config.coord_steps, config.coord_lr, config.step_clip,
    )
    moved = MolState(refined, state.bond_ij, state.orders.clone())
    before, after = logit_descent(moved, elements, config.logit_steps, config.logit_lr)
    benefits = mutation_benefit(before, after, moved.orders)
    candidates = [moved]
    argmax_edits = []
    chosen = after.argmax(dim=-1)
    for row, col in enumerate(chosen.tolist()):
        new_order = _ORDERS[int(col)]
        if new_order != int(moved.orders[row]):
            argmax_edits.append((row, new_order))
    argmax_state = _apply_orders(moved, argmax_edits) if argmax_edits else None
    if argmax_state is not None:
        candidates.append(argmax_state)

    positive = [item for item in benefits if item[0] > 0]
    n_risk = max(int(detail["n_len"] + detail["n_ang"]), 1)
    k_max = min(int(config.k_max), max(1, math.ceil(config.rho * n_risk)))
    used_atoms = set()
    multi = []
    for _benefit, row, new_order in positive:
        i, j = (int(x) for x in moved.bond_ij[row].tolist())
        if i in used_atoms or j in used_atoms:
            continue
        multi.append((row, new_order))
        used_atoms.add(i)
        used_atoms.add(j)
        if len(multi) >= k_max:
            break
    multi_state = _apply_orders(moved, multi) if multi else None
    if multi_state is not None and multi != argmax_edits:
        candidates.append(multi_state)
    return candidates, benefits


def _state_key(state: MolState):
    pos = tuple(round(float(x), 3) for x in state.pos.reshape(-1).tolist())
    orders = tuple(int(x) for x in state.orders.tolist())
    return pos, orders


def ucb_score(node: _Node, n_total: int, c: float) -> float:
    """Stage A：利用项是平均验证损失的相反数。"""
    if node.visit <= 0 or n_total <= 0:
        return float("inf")
    exploit = -node.w / node.visit
    explore = float(c) * math.sqrt(math.log(n_total) / node.visit)
    return exploit + explore


def puct_score(parent: _Node, prior: float, visit: int, c: float) -> float:
    """Stage B：未访问动作的 q 用父节点的 q。"""
    q_value = parent.q
    explore = float(c) * max(float(prior), 1e-12) * math.sqrt(max(parent.visit, 1)) / (1 + visit)
    return q_value + explore


class _StageA:
    def __init__(self, c):
        self.c = c
        self.nodes = []
        self.n_total = 0

    def add_root(self, state, loss, detail):
        node = _Node(0, state, loss, detail, w=loss, visit=1)
        self.nodes.append(node)
        self.n_total = 1
        return node

    def select(self):
        pool = [node for node in self.nodes if not node.expanded]
        if not pool:
            return None
        return max(pool, key=lambda node: (ucb_score(node, self.n_total, self.c), -node.node_id))

    def insert(self, parent, state, loss, detail):
        node = _Node(
            len(self.nodes), state, loss, detail, w=loss, visit=1, parent=parent,
        )
        self.nodes.append(node)
        parent.children.append(node)
        return node

    def backprop(self, parent, losses):
        if not losses:
            parent.expanded = True
            return
        total = float(sum(losses))
        node = parent
        while node is not None:
            node.w += total
            node.visit += len(losses)
            node = node.parent
        parent.expanded = True
        self.n_total += len(losses)


def _single_actions(state, elements, benefits, detail, config: PVConfig):
    """Stage B 动作：单原子坐标，或一条价态允许的键级替换。"""
    actions = []
    atom_score = torch.zeros(state.pos.shape[0])
    mask = detail["mask"]
    atom_score[mask] = 1.0
    ranked = torch.argsort(atom_score, descending=True).tolist()
    n_atom_actions = 0
    for atom in ranked:
        if not bool(mask[atom]):
            break
        actions.append(("atom", int(atom), 1.0))
        n_atom_actions += 1
        if n_atom_actions >= config.max_actions:
            break
    bond_actions = []
    for benefit, row, new_order in benefits:
        trial = _apply_orders(state, [(row, new_order)])
        if trial is None:
            continue
        bond_actions.append((benefit, row, new_order))
        if len(bond_actions) >= config.max_actions:
            break
    if bond_actions:
        weights = torch.tensor([max(item[0], 0.0) for item in bond_actions], dtype=torch.float32)
        if float(weights.sum()) <= 1e-8:
            prior = torch.full((len(bond_actions),), 1.0 / len(bond_actions))
        else:
            prior = torch.softmax(weights, dim=0)
        for (benefit, row, new_order), p in zip(bond_actions, prior.tolist()):
            actions.append(("bond", (row, new_order), float(p)))
    return actions


def _play(state, elements, action, config: PVConfig):
    kind, payload, _prior = action
    if kind == "atom":
        mask = torch.zeros(state.pos.shape[0], dtype=torch.bool)
        mask[int(payload)] = True
        pos = coord_descent(state, elements, mask, max(config.coord_steps // 2, 1), config.coord_lr, config.step_clip)
        return MolState(pos, state.bond_ij, state.orders.clone())
    row, new_order = payload
    edited = _apply_orders(state, [(row, new_order)])
    if edited is None:
        return None
    i, j = (int(x) for x in state.bond_ij[row].tolist())
    mask = torch.zeros(state.pos.shape[0], dtype=torch.bool)
    mask[i] = True
    mask[j] = True
    pos = coord_descent(edited, elements, mask, max(config.coord_steps // 2, 1), config.coord_lr, config.step_clip)
    return MolState(pos, edited.bond_ij, edited.orders)


def search_geometry(state: MolState, elements: torch.Tensor, config: PVConfig | None = None):
    """粗到细搜索。返回验证损失最低的状态。"""
    config = config or PVConfig()
    elements = elements.long().cpu()
    loss, detail = verify(state, elements)
    info = {
        "loss_before": loss,
        "detail_before": {k: detail[k] for k in _DETAIL_KEYS},
        "stage_a_nodes": 1,
        "stage_b_nodes": 0,
        "n_bond_edits": 0,
    }
    if loss <= 0:
        info.update(
            loss_after=0.0, detail_after=info["detail_before"], improved=False, n_bond_edits=0,
        )
        return state, info

    _apply_orders.elements = elements
    tree = _StageA(config.ucb_c)
    root = tree.add_root(state, loss, detail)
    best = root
    seen = {_state_key(state)}

    def consider(node):
        nonlocal best
        if node.loss < best.loss - 1e-8:
            best = node

    with torch.enable_grad():
        for _ in range(int(config.stage_a_rounds)):
            node = tree.select()
            if node is None or node.loss <= 0:
                break
            candidates, _benefits = propose_candidates(node.state, elements, node.detail, config)
            losses = []
            for cand in candidates:
                key = _state_key(cand)
                if key in seen:
                    continue
                cand_loss, cand_detail = verify(cand, elements)
                if not math.isfinite(cand_loss):
                    continue
                seen.add(key)
                child = tree.insert(node, cand, cand_loss, cand_detail)
                losses.append(cand_loss)
                consider(child)
            tree.backprop(node, losses)
            if best.loss <= 0:
                break

        info["stage_a_nodes"] = len(tree.nodes)
        b_root = _Node(
            0, best.state.clone(), best.loss, best.detail, w=best.loss, visit=1,
        )
        _benefits = mutation_benefit(*logit_descent(b_root.state, elements, config.logit_steps, config.logit_lr), b_root.state.orders)
        b_root.untried = _single_actions(b_root.state, elements, _benefits, b_root.detail, config)
        b_nodes = [b_root]
        def _node_puct(node):
            if node.parent is None:
                return node.q
            return puct_score(node.parent, node.prior, node.visit, config.puct_c)

        for _ in range(int(config.stage_b_rounds)):
            pool = [node for node in b_nodes if node.untried]
            if not pool:
                break
            parent = max(pool, key=_node_puct)
            action = max(
                parent.untried,
                key=lambda item: puct_score(parent, item[2], 0, config.puct_c),
            )
            parent.untried = [item for item in parent.untried if item is not action]
            child_state = _play(parent.state, elements, action, config)
            if child_state is None:
                continue
            key = _state_key(child_state)
            if key in seen:
                continue
            child_loss, child_detail = verify(child_state, elements)
            if not math.isfinite(child_loss):
                continue
            seen.add(key)
            child = _Node(
                len(b_nodes), child_state, child_loss, child_detail,
                prior=float(action[2]), w=child_loss, visit=1, parent=parent,
            )
            b_benefits = mutation_benefit(
                *logit_descent(child_state, elements, config.logit_steps, config.logit_lr),
                child_state.orders,
            )
            child.untried = _single_actions(child_state, elements, b_benefits, child_detail, config)
            parent.children.append(child)
            b_nodes.append(child)
            cursor = parent
            while cursor is not None:
                cursor.w += child_loss
                cursor.visit += 1
                cursor = cursor.parent
            consider(child)
            if child.loss <= 0:
                break
        info["stage_b_nodes"] = len(b_nodes)

    info["loss_after"] = best.loss
    info["detail_after"] = {k: best.detail[k] for k in _DETAIL_KEYS}
    info["n_bond_edits"] = int((best.state.orders != state.orders).sum()) if state.orders.numel() else 0
    info["improved"] = bool(best.loss < loss - 1e-8)
    return best.state, info


def _undirected_bonds(edge_index, edge_type):
    slots = {}
    src, dst = edge_index.long()
    for slot, (i, j) in enumerate(zip(src.tolist(), dst.tolist())):
        slots[(int(i), int(j))] = slot
    bond_ij = []
    orders = []
    for (i, j), slot in slots.items():
        if i >= j:
            continue
        forward = int(edge_type[slot])
        back = int(edge_type[slots[(j, i)]]) if (j, i) in slots else 0
        order = forward if forward > 0 else back
        if order <= 0:
            continue
        bond_ij.append((i, j))
        orders.append(order)
    if bond_ij:
        return torch.tensor(bond_ij, dtype=torch.long), torch.tensor(orders, dtype=torch.long), slots
    return torch.zeros(0, 2, dtype=torch.long), torch.zeros(0, dtype=torch.long), slots


def _write_edges(edge_type, slots, bond_ij, orders):
    out = edge_type.detach().clone().long()
    for (i, j), order in zip(bond_ij.tolist(), orders.tolist()):
        for pair in ((i, j), (j, i)):
            slot = slots.get(pair)
            if slot is not None:
                out[slot] = int(order)
    return out


def refine_output_mol(
    output_mol,
    ligand_atom_mode="add_aromatic",
    config: PVConfig | None = None,
    protein_pos=None,
    protein_z=None,
):
    """改写一个已采样分子的坐标和键级。失败或无需修改时原样返回。"""
    config = config or PVConfig()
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
    bond_ij, orders, slots = _undirected_bonds(edge_index, edge_type)
    empty = {
        "loss_before": None,
        "loss_after": None,
        "improved": False,
        "skipped": True,
    }
    if pos.shape[0] < 2 or orders.numel() == 0:
        return output_mol, empty
    state = MolState(pos, bond_ij, orders)
    new_state, info = search_geometry(state, elements, config)
    info["skipped"] = False
    if protein_pos is not None and protein_z is not None and protein_pos.numel():
        from utils.qrg_geom import capped_protein_push, protein_clash_count
        prot = protein_pos.detach().float().cpu()
        pz = protein_z.detach().long().cpu().view(-1)
        before_prot = protein_clash_count(new_state.pos, prot, elements, pz)
        pushed = capped_protein_push(
            new_state.pos, prot, elements, pz, step_clip=config.coord_lr,
        )
        trial = MolState(pushed, new_state.bond_ij, new_state.orders)
        trial_loss, trial_detail = verify(trial, elements)
        if trial_loss <= info["loss_after"] + 1e-8:
            new_state = trial
            info["loss_after"] = trial_loss
            info["detail_after"] = {k: trial_detail[k] for k in _DETAIL_KEYS}
            info["improved"] = bool(trial_loss < info["loss_before"] - 1e-8)
        info["detail_before"]["n_prot"] = before_prot
        info["detail_after"]["n_prot"] = protein_clash_count(new_state.pos, prot, elements, pz)
    pred[1] = new_state.pos.to(dtype=pred[1].dtype, device=pred[1].device)
    pred[2] = _write_edges(edge_type, slots, new_state.bond_ij, new_state.orders).to(
        dtype=pred[2].dtype, device=pred[2].device,
    )
    return output_mol, info


def _self_check():
    config = PVConfig(stage_a_rounds=2, stage_b_rounds=2, coord_steps=12, logit_steps=3)

    stretched = MolState(
        torch.tensor([[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]]),
        torch.tensor([[0, 1]]),
        torch.tensor([1]),
    )
    carbon = torch.tensor([6, 6])
    before, _ = verify(stretched, carbon)
    after_state, info = search_geometry(stretched, carbon, config)
    dist = float((after_state.pos[0] - after_state.pos[1]).norm())
    assert info["loss_after"] <= before, info
    assert dist < 2.4 - 0.2, dist

    folded = MolState(
        torch.tensor([[0.0, 0.0, 0.0], [1.50, 0.0, 0.0], [1.55, 0.15, 0.0]]),
        torch.tensor([[0, 1], [1, 2]]),
        torch.tensor([1, 1]),
    )
    carbons = torch.tensor([6, 6, 6])
    before_l, _ = verify(folded, carbons)
    opened, bent_info = search_geometry(folded, carbons, config)
    span = float((opened.pos[0] - opened.pos[2]).norm())
    assert before_l > 0, before_l
    assert bent_info["loss_after"] < before_l, (before_l, bent_info, span)
    assert span > 0.2, span

    parent = _Node(0, folded, loss=3, detail={}, w=3.0, visit=1)
    child = _Node(1, folded, loss=1, detail={}, w=1.0, visit=1)
    assert ucb_score(child, n_total=2, c=1.0) > ucb_score(parent, n_total=2, c=1.0)
    assert abs(
        puct_score(parent, prior=0.5, visit=0, c=1.5)
        - (parent.q + 1.5 * 0.5 * math.sqrt(1) / 1)
    ) < 1e-8
    print(
        f"pv_geom_search ok  stretch {before:.0f}->{info['loss_after']:.0f} d={dist:.3f}  "
        f"angle {before_l:.0f}->{bent_info['loss_after']:.0f} span={span:.3f}"
    )


if __name__ == "__main__":
    _self_check()
