#!/usr/bin/env python
"""用 guide_bond_pair ckpt 采样指定测试分子，可视化每步原子位置/类型与选取的 pair。

pair 选取与模型一致：cutoff 内 (配体, 口袋) 对，每个配体原子最多 pair_top_k 个最近口袋原子。
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Batch
from torch_geometric.transforms import Compose
from tqdm.auto import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.misc as misc
import utils.transforms as trans
from datasets import get_dataset
from datasets.pl_data import FOLLOW_BATCH
from models.common import add_batch_global_protein_residue_id, build_atom_pair_nodes
from models.pair_interaction_graph import PairInteractionLayer, _extract_pl
from sample_atom_num import predict_atom_num
from utils.sample_utils import unbatch_data

import importlib.util as _ilu
_lj_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sample_flow_VP_guide_bond_lj_safe.py')
_lj_spec = _ilu.spec_from_file_location('sample_flow_VP_guide_bond_lj_safe', _lj_path)
_lj = _ilu.module_from_spec(_lj_spec)
_lj_spec.loader.exec_module(_lj)
build_model_class = _lj.build_model_class
reconstruct_mol_with_edges = _lj.reconstruct_mol_with_edges
reconstruct_mol_with_openbabel = _lj.reconstruct_mol_with_openbabel


ELEMENT_COLORS = {
    1: '#aaaaaa', 6: '#222222', 7: '#3050f8', 8: '#ff0d0d',
    9: '#90e050', 15: '#ff8000', 16: '#ffff30', 17: '#1ff01f',
}
TYPE_NAME = {
    0: 'H', 1: 'C', 2: 'C(arom)', 3: 'N', 4: 'N(arom)',
    5: 'O', 6: 'O(arom)', 7: 'F', 8: 'P', 9: 'P(arom)',
    10: 'S', 11: 'S(arom)', 12: 'Cl',
}


def _elem_symbol(z):
    try:
        return Chem.GetPeriodicTable().GetElementSymbol(int(z))
    except Exception:
        return str(int(z))


def _as_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def decode_v(v, mode='add_aromatic'):
    v = np.asarray(v).reshape(-1).astype(int)
    z = trans.get_atomic_number_from_index(torch.as_tensor(v), mode=mode)
    arom = trans.is_aromatic_from_index(torch.as_tensor(v), mode=mode)
    names = [TYPE_NAME.get(int(i), f'cls{int(i)}') for i in v]
    return np.asarray(z, dtype=np.int64), np.asarray(arom, dtype=bool), names


def select_pairs(lig_pos, prot_pos, cutoff, top_k):
    device = lig_pos.device if torch.is_tensor(lig_pos) else torch.device('cpu')
    lig = torch.as_tensor(lig_pos, dtype=torch.float32, device=device)
    prot = torch.as_tensor(prot_pos, dtype=torch.float32, device=device)
    n_l, n_p = lig.size(0), prot.size(0)
    if n_l == 0 or n_p == 0:
        empty = torch.zeros(0, dtype=torch.long)
        return empty, empty, torch.zeros(0)
    atomi, atomj, _, _, dis, _ = build_atom_pair_nodes(
        protein_pos=prot,
        ligand_pos=lig,
        batch_protein=torch.zeros(n_p, dtype=torch.long, device=device),
        batch_ligand=torch.zeros(n_l, dtype=torch.long, device=device),
        cutoff=float(cutoff),
        top_k=top_k,
    )
    return atomi.cpu(), atomj.cpu(), dis.cpu()


class PairForwardRecorder:
    """记录每次 PairInteractionLayer 实际建出的 pair（含 w）。"""

    def __init__(self):
        self.step = -1
        self.calls = []
        self._hooks = []

    def set_step(self, step):
        self.step = int(step)

    def attach(self, model):
        for name, mod in model.named_modules():
            if isinstance(mod, PairInteractionLayer):
                orig = mod.forward

                def _make(layer, orig_fn, layer_name):
                    def wrapped(h, x, mask_ligand, batch):
                        lig_idx, prot_idx = _extract_pl(h, x, mask_ligand, batch)
                        rec = {
                            'step': self.step,
                            'layer': layer_name,
                            'n_pair': 0,
                            'atomi': np.zeros(0, dtype=np.int64),
                            'atomj': np.zeros(0, dtype=np.int64),
                            'dis': np.zeros(0, dtype=np.float32),
                            'w': np.zeros(0, dtype=np.float32),
                        }
                        if lig_idx.numel() and prot_idx.numel():
                            atomi, atomj, posi, posj, dis, _ = build_atom_pair_nodes(
                                protein_pos=x[prot_idx],
                                ligand_pos=x[lig_idx],
                                batch_protein=batch[prot_idx],
                                batch_ligand=batch[lig_idx],
                                cutoff=layer.cutoff,
                                top_k=layer.top_k,
                            )
                            rec['n_pair'] = int(atomi.numel())
                            rec['atomi'] = atomi.detach().cpu().numpy().astype(np.int64)
                            rec['atomj'] = atomj.detach().cpu().numpy().astype(np.int64)
                            rec['dis'] = dis.detach().cpu().numpy().astype(np.float32)
                        out = orig_fn(h, x, mask_ligand, batch)
                        self.calls.append(rec)
                        return out

                    return wrapped

                mod.forward = _make(mod, orig, name)
                self._hooks.append((mod, orig))


def load_pocket_info(data, device):
    dataset_path = './data/atom_num_dataset.pkl'
    with open(dataset_path, 'rb') as f:
        atom_num_dataset = pickle.load(f)
    key = data['ligand_filename'][0:-4]
    item = atom_num_dataset['test'][key]
    return torch.tensor([
        item['pocket_atom_num'], item['volume'], item['area'], item['pocket_size']
    ]).float().to(device).unsqueeze(0)


def run_one_sample(model, data, args, config, ckpt, recorder):
    device = args.device
    batch = Batch.from_data_list([data.clone()], follow_batch=FOLLOW_BATCH).to(device)
    add_batch_global_protein_residue_id(batch)
    pocket_info = None
    if config.sample.sample_num_atoms == 'predict':
        pocket_info = load_pocket_info(data, device)
        ligand_num_atoms = predict_atom_num(
            pocket_info, device, config.model.atom_predictor_ckpt, 1,
            config.sample.num_atoms_std,
        )
        batch_ligand = torch.repeat_interleave(
            torch.arange(1), torch.tensor(ligand_num_atoms)
        ).to(device)
    else:
        raise ValueError('this viz script expects sample_num_atoms=predict')

    n_calls_before = len(recorder.calls)
    recorder.set_step(0)
    orig_forward = model.forward

    step_box = {'i': 0}

    def stepping_forward(*f_args, **f_kwargs):
        recorder.set_step(step_box['i'])
        out = orig_forward(*f_args, **f_kwargs)
        step_box['i'] += 1
        return out

    model.forward = stepping_forward
    try:
        r = model.sample_guided_flow_VP(
            protein_pos=batch.protein_pos,
            protein_v=batch.protein_atom_feature.float(),
            batch_protein=batch.protein_element_batch,
            batch_ligand=batch_ligand,
            ligand_num_atoms=ligand_num_atoms,
            num_steps=config.sample.num_steps,
            pos_only=config.sample.pos_only,
            center_pos_mode=config.sample.center_pos_mode,
            noise=args.noise,
            pos_grad_w=args.pos_grad_w,
            v_grad_w=args.v_grad_w,
            clash_grad_w=args.clash_grad_w,
            burial_grad_w=args.burial_grad_w,
            clash_cutoff=args.clash_cutoff,
            burial_r_max=args.burial_r_max,
            clash_grad_clip=args.clash_grad_clip,
            protein_element=getattr(batch, 'protein_element', None),
            protein_residue_id_global=getattr(batch, 'protein_residue_id_global', None),
            protein_atom_name=getattr(batch, 'protein_atom_name', None),
            ligand_atom_mode=ckpt['config'].data.transform.ligand_atom_mode,
        )
    finally:
        model.forward = orig_forward

    pos_traj = [_as_numpy(p).astype(np.float32) for p in r['pos_traj']]
    v_traj = [_as_numpy(v).reshape(-1) for v in r['v_traj']]
    pred_pos = _as_numpy(r['pos'] if 'pos' in r else r['pred'][1]).astype(np.float32)
    pred_v = _as_numpy(r['v'] if 'v' in r else r['pred'][0]).reshape(-1)
    if pred_pos.ndim == 1:
        pred_pos = pred_pos.reshape(-1, 3)

    mol = None
    try:
        results = {}
        for key, value in r.items():
            if torch.is_tensor(value):
                results[key] = value.cpu()
            elif isinstance(value, (list, tuple)):
                results[key] = [v.cpu() if torch.is_tensor(v) else v for v in value]
            else:
                results[key] = value
        outputs_list = unbatch_data(results, 1, include_bond=True)
        if outputs_list:
            mol = reconstruct_mol_with_edges(outputs_list[0], verbose=True, require_connected=False)
            if mol is None:
                mol = reconstruct_mol_with_openbabel(outputs_list[0], verbose=True, require_connected=False)
    except Exception as exc:
        print(f'[recon] skipped: {exc}')

    return {
        'pos_traj': pos_traj,
        'v_traj': v_traj,
        'pred_pos': pred_pos,
        'pred_v': pred_v,
        'mol': mol,
        'n_atoms': int(ligand_num_atoms[0]),
        'forward_calls': recorder.calls[n_calls_before:],
        'n_model_steps': step_box['i'],
    }


def build_step_records(sample, prot_pos, prot_z, cutoff, top_k, atom_mode):
    steps = []
    for t, (pos, v) in enumerate(zip(sample['pos_traj'], sample['v_traj'])):
        z, arom, names = decode_v(v, mode=atom_mode)
        atomi, atomj, dis = select_pairs(pos, prot_pos, cutoff, top_k)
        atomi = _as_numpy(atomi).astype(int)
        atomj = _as_numpy(atomj).astype(int)
        dis = _as_numpy(dis).astype(float)
        pairs = []
        for li, pj, d in zip(atomi, atomj, dis):
            pairs.append({
                'li': int(li), 'pj': int(pj), 'd': float(d),
                'l_type': names[int(li)] if 0 <= li < len(names) else '?',
                'p_elem': _elem_symbol(prot_z[int(pj)]) if 0 <= pj < len(prot_z) else '?',
            })
        steps.append({
            't': t,
            'pos': pos.astype(float).tolist(),
            'v': [int(x) for x in np.asarray(v).reshape(-1)],
            'z': [int(x) for x in z],
            'aromatic': [bool(x) for x in arom],
            'names': names,
            'n_pair': len(pairs),
            'pairs': pairs,
        })
    return steps


def last_layer_forward_pairs(forward_calls, n_layers_hint=3):
    """每个采样步取最后一层 pair（该步 forward 里最后一次 PairInteractionLayer）。"""
    by_step = {}
    for rec in forward_calls:
        by_step.setdefault(rec['step'], []).append(rec)
    out = {}
    for step, recs in by_step.items():
        out[int(step)] = recs[-1]
    return out


def plot_frame_3d(step, prot_pos, prot_z, out_path, max_pairs=180):
    fig = plt.figure(figsize=(8.2, 7.2))
    ax = fig.add_subplot(111, projection='3d')
    pos = np.asarray(step['pos'], dtype=float)
    z = np.asarray(step['z'], dtype=int)
    pairs = step['pairs']

    used_p = sorted({p['pj'] for p in pairs})
    ax.scatter(prot_pos[:, 0], prot_pos[:, 1], prot_pos[:, 2],
               s=6, c='#cccccc', alpha=0.12, depthshade=False)
    if used_p:
        up = prot_pos[used_p]
        uz = prot_z[used_p]
        for e in np.unique(uz):
            m = uz == e
            ax.scatter(up[m, 0], up[m, 1], up[m, 2],
                       s=18, c=ELEMENT_COLORS.get(int(e), '#888'),
                       alpha=0.55, depthshade=False)

    ds = np.array([p['d'] for p in pairs], dtype=float) if pairs else np.zeros(0)
    order = np.argsort(-ds) if len(ds) else []
    shown = order[:max_pairs]
    if len(ds):
        dmin, dmax = float(ds.min()), float(ds.max())
    else:
        dmin, dmax = 0.0, 1.0
    cmap = plt.cm.plasma
    for k in shown:
        p = pairs[int(k)]
        a, b = pos[p['li']], prot_pos[p['pj']]
        tn = (p['d'] - dmin) / max(dmax - dmin, 1e-6)
        ax.plot([a[0], b[0]], [a[1], b[1]], [a[2], b[2]],
                color=cmap(1.0 - tn), lw=0.9, alpha=0.55)

    for e in np.unique(z):
        m = z == e
        ax.scatter(pos[m, 0], pos[m, 1], pos[m, 2],
                   s=70, c=ELEMENT_COLORS.get(int(e), '#888'),
                   edgecolors='k', linewidths=0.4, depthshade=False)
    for i, name in enumerate(step['names']):
        ax.text(pos[i, 0], pos[i, 1], pos[i, 2], f'{i}:{name}', fontsize=6)

    ax.set_title(f'step {step["t"]}  |  atoms={len(z)}  pairs={step["n_pair"]}')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_type_heatmap(steps, out_path):
    n_step = len(steps)
    n_atom = len(steps[0]['names'])
    mat = np.zeros((n_atom, n_step), dtype=int)
    for t, s in enumerate(steps):
        mat[:, t] = np.asarray(s['v'], dtype=int)
    fig, ax = plt.subplots(figsize=(max(8, n_step * 0.16), max(3.5, n_atom * 0.28)))
    im = ax.imshow(mat, aspect='auto', interpolation='nearest', cmap='tab20', vmin=0, vmax=12)
    ax.set_xlabel('sampling step')
    ax.set_ylabel('ligand atom')
    ax.set_title('atom type class over steps (add_aromatic index)')
    cbar = fig.colorbar(im, ax=ax, fraction=0.03)
    cbar.set_ticks(list(TYPE_NAME.keys()))
    cbar.set_ticklabels([TYPE_NAME[k] for k in TYPE_NAME])
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pair_count(steps, out_path):
    xs = [s['t'] for s in steps]
    ys = [s['n_pair'] for s in steps]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(xs, ys, color='#1f77b4', lw=1.6)
    ax.set_xlabel('step')
    ax.set_ylabel('# selected pairs')
    ax.set_title(f'pair count (cutoff / top-k)  min={min(ys)} max={max(ys)}')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_html(steps, prot_pos, prot_z, meta, out_path):
    prot_pos = np.asarray(prot_pos, dtype=float)
    keep_p = set()
    for s in steps:
        for p in s['pairs']:
            keep_p.add(p['pj'])
    keep_p = sorted(keep_p)
    payload = {
        'meta': meta,
        'protein': {
            'pos': prot_pos.tolist(),
            'z': [int(x) for x in prot_z],
            'keep': keep_p,
        },
        'steps': [],
    }
    for s in steps:
        payload['steps'].append({
            't': s['t'],
            'pos': s['pos'],
            'z': s['z'],
            'names': s['names'],
            'n_pair': s['n_pair'],
            'pairs': s['pairs'],
        })
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<title>guide_bond_pair traj — mol {meta.get('idx')}</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
body {{ font-family: system-ui, sans-serif; margin: 18px; background: #f7f7f7; color: #222; }}
h1 {{ font-size: 20px; margin: 0 0 8px; }}
.meta {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }}
.meta div {{ background: #fff; border: 1px solid #ddd; padding: 6px 10px; border-radius: 6px; font-size: 13px; }}
#ctrl {{ display: flex; align-items: center; gap: 12px; margin: 8px 0 12px; }}
input[type=range] {{ width: 420px; }}
#plot {{ width: 100%; height: 760px; background: #fff; border: 1px solid #ddd; border-radius: 8px; }}
#pairbox {{ max-height: 220px; overflow: auto; background: #fff; border: 1px solid #ddd;
            border-radius: 8px; padding: 8px 12px; font-family: ui-monospace, monospace; font-size: 12px; }}
</style></head><body>
<h1>guide_bond_pair 采样轨迹 · 测试分子 #{meta.get('idx')} · {meta.get('ligand_filename','')}</h1>
<div class="meta">
  <div>ckpt iter <b>{meta.get('ckpt_iter')}</b></div>
  <div>atoms <b>{meta.get('n_atoms')}</b></div>
  <div>steps <b>{meta.get('n_steps')}</b></div>
  <div>cutoff <b>{meta.get('pair_cutoff')} Å</b></div>
  <div>top_k <b>{meta.get('pair_top_k')}</b></div>
  <div>protein atoms <b>{meta.get('n_protein')}</b></div>
</div>
<div id="ctrl">
  <button id="prev">◀</button>
  <input id="slider" type="range" min="0" max="{len(steps)-1}" value="0"/>
  <button id="next">▶</button>
  <button id="play">Play</button>
  <span id="label"></span>
</div>
<div id="plot"></div>
<div id="pairbox"></div>
<script>
const DATA = {json.dumps(payload)};
const ECOLOR = {{1:'#aaaaaa',6:'#222222',7:'#3050f8',8:'#ff0d0d',9:'#90e050',15:'#ff8000',16:'#c9c900',17:'#1ff01f'}};
const prot = DATA.protein;
function tracesFor(step) {{
  const ligC = step.z.map(z => ECOLOR[z] || '#888');
  const text = step.names.map((n,i) => i + ':' + n);
  const pocketAll = {{
    x: prot.pos.map(p=>p[0]), y: prot.pos.map(p=>p[1]), z: prot.pos.map(p=>p[2]),
    mode:'markers', type:'scatter3d', name:'pocket',
    marker:{{size:2, color:'#bbb', opacity:0.15}}, hoverinfo:'skip'
  }};
  const keep = prot.keep;
  const pocketUsed = {{
    x: keep.map(i=>prot.pos[i][0]), y: keep.map(i=>prot.pos[i][1]), z: keep.map(i=>prot.pos[i][2]),
    mode:'markers', type:'scatter3d', name:'pocket in any pair',
    marker:{{size:3.5, color: keep.map(i=>ECOLOR[prot.z[i]]||'#888'), opacity:0.45}},
    text: keep.map(i=>'P'+i+':'+({{1:'H',6:'C',7:'N',8:'O',16:'S'}}[prot.z[i]]||prot.z[i])),
    hoverinfo:'text'
  }};
  const lig = {{
    x: step.pos.map(p=>p[0]), y: step.pos.map(p=>p[1]), z: step.pos.map(p=>p[2]),
    mode:'markers+text', type:'scatter3d', name:'ligand',
    marker:{{size:7, color:ligC, line:{{width:0.5, color:'#111'}}}},
    text: text, textposition:'top center',
    hovertext: text, hoverinfo:'text'
  }};
  const pairDraw = step.pairs.slice().sort((a,b)=>a.d-b.d).slice(0, 80);
  const pairTraces = pairDraw.map((p, i) => {{
    const a = step.pos[p.li], b = prot.pos[p.pj];
    const t = Math.max(0, Math.min(1, 1 - (p.d - 2.0) / 4.0));
    const col = 'rgba(' + Math.round(40+200*(1-t)) + ',' + Math.round(40+80*t) + ',' + Math.round(200*t) + ',0.7)';
    return {{
      x:[a[0],b[0]], y:[a[1],b[1]], z:[a[2],b[2]],
      mode:'lines', type:'scatter3d',
      line:{{color:col, width:3}},
      name: i===0 ? 'pairs' : undefined,
      showlegend: i===0,
      hovertext: 'L'+p.li+' '+p.l_type+' — P'+p.pj+' '+p.p_elem+'  '+p.d.toFixed(2)+'Å',
      hoverinfo:'text'
    }};
  }});
  return [pocketAll, pocketUsed, lig, ...pairTraces];
}}
function pairTable(step) {{
  const rows = step.pairs.slice().sort((a,b)=>a.d-b.d).slice(0, 150).map(p =>
    'L'+String(p.li).padStart(2)+' '+p.l_type.padEnd(8)+' ↔  P'+String(p.pj).padStart(3)+' '+p.p_elem.padEnd(2)+'  '+p.d.toFixed(2)+' Å'
  );
  return '<b>step '+step.t+' · '+step.n_pair+' pairs</b> (按距离升序)<br>' + rows.join('<br>');
}}
let cur = 0, timer = null, savedCam = null;
function currentCamera() {{
  const gd = document.getElementById('plot');
  const cam = gd && gd.layout && gd.layout.scene && gd.layout.scene.camera;
  return cam ? JSON.parse(JSON.stringify(cam)) : savedCam;
}}
function render(i) {{
  savedCam = currentCamera() || savedCam;
  cur = i;
  const step = DATA.steps[i];
  document.getElementById('slider').value = i;
  document.getElementById('label').textContent = 'step ' + step.t + ' / ' + (DATA.steps.length-1) + ' · pairs=' + step.n_pair;
  document.getElementById('pairbox').innerHTML = pairTable(step);
  const scene = {{
    aspectmode:'data',
    uirevision: 'keep-camera',
    xaxis:{{title:'x (Å)'}}, yaxis:{{title:'y (Å)'}}, zaxis:{{title:'z (Å)'}}
  }};
  if (savedCam) scene.camera = savedCam;
  Plotly.react('plot', tracesFor(step), {{
    title: 'atom positions / types + selected pairs',
    uirevision: 'keep-camera',
    scene: scene,
    margin: {{l:0,r:0,t:36,b:0}},
    showlegend: true
  }});
}}
document.getElementById('slider').oninput = e => render(+e.target.value);
document.getElementById('prev').onclick = () => render(Math.max(0, cur-1));
document.getElementById('next').onclick = () => render(Math.min(DATA.steps.length-1, cur+1));
document.getElementById('play').onclick = function() {{
  if (timer) {{ clearInterval(timer); timer=null; this.textContent='Play'; return; }}
  this.textContent='Pause';
  timer = setInterval(() => {{
    let n = cur+1; if (n>=DATA.steps.length) n=0; render(n);
  }}, 280);
}};
render(0);
const plotDiv = document.getElementById('plot');
plotDiv.on('plotly_relayout', function() {{
  const cam = currentCamera();
  if (cam) savedCam = cam;
}});
</script></body></html>
"""
    with open(out_path, 'w') as f:
        f.write(html)


def write_gif(frame_paths, out_path, duration=180):
    try:
        from PIL import Image
    except Exception:
        return False
    frames = [Image.open(p).convert('RGB') for p in frame_paths if os.path.isfile(p)]
    if len(frames) < 2:
        return False
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=duration, loop=0)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/sampling_guide.yml')
    ap.add_argument(
        '--ckpt',
        default='/home/gouyuxin/PAFlow_bond7/logs_paflow/training_guide_2026_09_04__14_58_58_guide_bond_pair/checkpoints/262100.pt',
    )
    ap.add_argument('--idx', type=int, default=7)
    ap.add_argument('--device', default='cuda:1')
    ap.add_argument('--model_variant', default='guide_bond_pair')
    ap.add_argument('--out_dir', default='results/viz_bond_pair_mol7')
    ap.add_argument('--pos_grad_w', type=float, default=350.0)
    ap.add_argument('--v_grad_w', type=float, default=0.0)
    ap.add_argument('--clash_grad_w', type=float, default=1.0)
    ap.add_argument('--burial_grad_w', type=float, default=0.1)
    ap.add_argument('--clash_cutoff', type=float, default=6.0)
    ap.add_argument('--burial_r_max', type=float, default=5.0)
    ap.add_argument('--clash_grad_clip', type=float, default=5.0)
    ap.add_argument('--noise', action='store_true')
    ap.add_argument('--frame_stride', type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    config = misc.load_config(args.config)
    config.model.checkpoint = args.ckpt
    misc.seed_all(config.sample.seed)

    ckpt = torch.load(args.ckpt, map_location=args.device)
    protein_featurizer = trans.FeaturizeProteinAtom()
    ligand_atom_mode = ckpt['config'].data.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform = Compose([protein_featurizer, ligand_featurizer, bond_featurizer])
    _, subsets = get_dataset(config=ckpt['config'].data, transform=transform)
    test_set = subsets['test']
    data = test_set[args.idx]
    print(f'test[{args.idx}] ligand={data.ligand_filename} protein={data.protein_filename}')

    ScorePosNet3D_guided_flow = build_model_class(args.model_variant)
    model = ScorePosNet3D_guided_flow(
        ckpt['config'].model,
        protein_atom_feature_dim=protein_featurizer.feature_dim,
        ligand_atom_feature_dim=ligand_featurizer.feature_dim,
        ligand_edge_feature_dim=bond_featurizer.feature_dim,
    ).to(args.device)
    state = {k.replace('module.', ''): v for k, v in ckpt['model'].items()}
    model.load_state_dict(state)
    model.eval()

    mcfg = ckpt['config'].model
    cutoff = float(getattr(mcfg, 'pair_cutoff', 6.0))
    top_k = getattr(mcfg, 'pair_top_k', 16)
    top_k = None if top_k is None or int(top_k) <= 0 else int(top_k)

    recorder = PairForwardRecorder()
    # 不挂 pair hook：省显存；pair 与模型同一套 cutoff/top_k 从轨迹重建
    print('sampling 1 molecule ...')
    try:
        sample = run_one_sample(model, data, args, config, ckpt, recorder)
    except RuntimeError as exc:
        if 'out of memory' not in str(exc).lower() or str(args.device) == 'cpu':
            raise
        print(f'[warn] {args.device} OOM, retry on cpu: {exc}')
        torch.cuda.empty_cache()
        args.device = 'cpu'
        model = model.to('cpu')
        data = data.cpu() if hasattr(data, 'cpu') else data
        recorder = PairForwardRecorder()
        sample = run_one_sample(model, data, args, config, ckpt, recorder)

    prot_pos = _as_numpy(data.protein_pos).astype(np.float32)
    prot_z = _as_numpy(data.protein_element).astype(np.int64)
    steps = build_step_records(sample, prot_pos, prot_z, cutoff, top_k, ligand_atom_mode)

    smiles = Chem.MolToSmiles(sample['mol']) if sample['mol'] is not None else None
    meta = {
        'idx': args.idx,
        'ligand_filename': str(data.ligand_filename),
        'protein_filename': str(data.protein_filename),
        'ckpt': args.ckpt,
        'ckpt_iter': 262100,
        'n_atoms': sample['n_atoms'],
        'n_steps': len(steps),
        'n_protein': int(prot_pos.shape[0]),
        'pair_cutoff': cutoff,
        'pair_top_k': top_k,
        'pos_grad_w': args.pos_grad_w,
        'smiles': smiles,
        'n_model_forwards': sample['n_model_steps'],
        'n_pair_layer_calls': len(sample['forward_calls']),
    }
    with open(os.path.join(args.out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    slim_steps = []
    for s in steps:
        slim_steps.append({
            't': s['t'], 'n_pair': s['n_pair'], 'names': s['names'],
            'z': s['z'], 'v': s['v'], 'pairs': s['pairs'],
        })
    with open(os.path.join(args.out_dir, 'steps.json'), 'w') as f:
        json.dump({'meta': meta, 'steps': slim_steps}, f)

    np.savez_compressed(
        os.path.join(args.out_dir, 'traj.npz'),
        protein_pos=prot_pos, protein_z=prot_z,
        **{f'pos_{t}': np.asarray(s['pos']) for t, s in enumerate(steps)},
        **{f'v_{t}': np.asarray(s['v']) for t, s in enumerate(steps)},
    )

    write_html(steps, prot_pos, prot_z, meta, os.path.join(args.out_dir, 'interactive_3d.html'))
    plot_type_heatmap(steps, os.path.join(args.out_dir, 'type_heatmap.png'))
    plot_pair_count(steps, os.path.join(args.out_dir, 'pair_count.png'))

    frame_dir = os.path.join(args.out_dir, 'frames')
    os.makedirs(frame_dir, exist_ok=True)
    frame_paths = []
    for s in tqdm(steps, desc='frames'):
        if s['t'] % max(args.frame_stride, 1) != 0 and s['t'] != steps[-1]['t']:
            continue
        fp = os.path.join(frame_dir, f'step_{s["t"]:03d}.png')
        plot_frame_3d(s, prot_pos, prot_z, fp)
        frame_paths.append(fp)

    gif_ok = write_gif(frame_paths, os.path.join(args.out_dir, 'traj.gif'))
    if sample['mol'] is not None:
        w = Chem.SDWriter(os.path.join(args.out_dir, 'final.sdf'))
        sample['mol'].SetProp('_Name', f'test{args.idx}')
        if smiles:
            sample['mol'].SetProp('SMILES', smiles)
        w.write(sample['mol'])
        w.close()

    print('Wrote', args.out_dir)
    print('atoms', sample['n_atoms'], 'steps', len(steps), 'smiles', smiles)
    print('pair counts', [s['n_pair'] for s in steps][:8], '...', [s['n_pair'] for s in steps][-3:])
    print('html', os.path.join(args.out_dir, 'interactive_3d.html'))
    print('gif', os.path.join(args.out_dir, 'traj.gif') if gif_ok else '(no gif)')


if __name__ == '__main__':
    main()
