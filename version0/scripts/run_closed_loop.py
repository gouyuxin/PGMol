#!/usr/bin/env python
"""初始候选 → PLIP → 结构化方案 → 轨迹重采样 → 测试报告 → 多轮历史 → 最优分子。

  python scripts/run_closed_loop.py --selftest
  python scripts/run_closed_loop.py \\
    --checkpoint <ckpt> --model_variant guide_bond4 \\
    --pocket_index 0 --rounds 3 --llm mock --device cuda:0 \\
    --out results/closed_loop
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from closed_loop.llm import build_design_prompt, mock_plan
from closed_loop.loop import run_loop
from closed_loop.plan import compile_plan, validate_plan
from closed_loop.resample import edit_kwargs
from closed_loop.report import analyze_generated


def _selftest():
    import pickle
    import tempfile

    from closed_loop.chem import apply_best_vina, better_affinity, load_saved_vina

    if better_affinity(-7, -10) != -10 or better_affinity(-10, -7) != -10:
        raise SystemExit('vina baseline is not the more negative score')
    measured_worse = {'vina_score': -6, 'vina_min': -8, 'vina_dock': -7}
    apply_best_vina(measured_worse, {'vina_score': -9, 'vina_min': -7, 'vina_dock': -10})
    if (measured_worse['vina_score'], measured_worse['vina_min'], measured_worse['vina_dock']) != (-9, -8, -10):
        raise SystemExit(f'best vina was not kept: {measured_worse}')
    measured_better = {'vina_score': -9, 'vina_min': -11, 'vina_dock': -10}
    apply_best_vina(measured_better, {'vina_score': -6, 'vina_min': -8, 'vina_dock': -7})
    if (measured_better['vina_score'], measured_better['vina_min'], measured_better['vina_dock']) != (-9, -11, -10):
        raise SystemExit(f'measured vina was replaced: {measured_better}')
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, 'vina0.pkl'), 'wb') as handle:
            pickle.dump([{
                'vina': {
                    'score_only': [{'affinity': -9.5}],
                    'minimize': [{'affinity': -8.5}],
                    'dock': [{'affinity': -7.125}],
                },
            }], handle)
        nested = os.path.join(tmp, 'eval_results', 'sdf_0')
        os.makedirs(nested)
        saved = load_saved_vina(os.path.join(nested, 'res_0.sdf'), 0, 0)
    if saved.get('vina_dock') != -7.125 or saved.get('vina_score') != -9.5:
        raise SystemExit(f'saved vina was not loaded: {saved}')
    pocket_pos = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
    pocket_atoms = {'A:ASP85': {'OD1': 0}, 'A:ALA12': {'CA': 1}}
    bad = {
        'keep_atom_ids': [0, 1],
        'edit_atom_ids': [0],
        'open_channels': ['pos'],
        'geometry': [],
        'branch_after': 20,
    }
    ok, _reason = validate_plan(bad, 3, pocket_atoms)
    if ok:
        raise SystemExit('overlapping atom ids were accepted')

    parent = {
        'pos': np.array([[0.0, 0.0, 5.0], [10.0, 0.0, 5.0], [0.0, 0.0, 8.0]], dtype=np.float64),
        'v': np.array([1, 1, 1], dtype=np.int64),
    }

    def analyze(state, _tag):
        atoms = []
        for i, xyz in enumerate(np.asarray(state['pos'])):
            dist = np.linalg.norm(pocket_pos - xyz.reshape(1, 3), axis=-1)
            j = int(np.argmin(dist))
            res, atom = ('A:ASP85', 'OD1') if j == 0 else ('A:ALA12', 'CA')
            symbol = 'N' if int(state['v'][i]) == 3 else 'C'
            atoms.append({
                'atom_id': i,
                'type': symbol,
                'nearest_res': res,
                'nearest_atom': atom,
                'nearest_dist': round(float(dist[j]), 2),
            })
        return {
            'ok': True,
            'error': '',
            'atoms': atoms,
            'interactions': [],
            'pocket_atoms': pocket_atoms,
            'pocket_pos': pocket_pos,
        }

    def resample(state, compiled):
        pos = np.array(state['pos'], dtype=np.float64, copy=True)
        v = np.array(state['v'], dtype=np.int64, copy=True)
        ai = int(compiled['plan_hbond_atom'])
        if ai >= 0:
            prot = pocket_pos[int(compiled['plan_hbond_prot_index'])]
            direction = pos[ai] - prot
            norm = np.linalg.norm(direction)
            if norm < 1e-6:
                direction = np.array([0.0, 0.0, 1.0])
                norm = 1.0
            pos[ai] = prot + direction / norm * float(compiled['plan_hbond_dist'])
        if int(compiled['plan_type_atom']) >= 0:
            v[int(compiled['plan_type_atom'])] = int(compiled['plan_type_class'])
        return {'pos': pos, 'v': v}

    opening = analyze(parent, 'round0')
    plan = mock_plan(opening, 3)
    compiled = compile_plan(plan, 3, pocket_pos, pocket_atoms)
    if plan.get('atom_type_bias') or plan.get('geometry') or plan.get('edit_atom_ids') != [0]:
        raise SystemExit(f'mock plan still prescribes a chemical edit: {plan}')
    if compiled['plan_hbond_atom'] != -1 or compiled['plan_type_atom'] != -1:
        raise SystemExit(f'mock plan was compiled as a typed hydrogen bond: {compiled}')
    best, trace = run_loop(parent, '', analyze, resample, rounds=2, llm='mock')
    if len(trace) != 3:
        raise SystemExit(f'expected initial plus 2 rounds, got {len(trace)}')
    if not trace[1]['metrics']['accept']:
        raise SystemExit(f'first edit was rejected: {trace[1]["metrics"]}')
    if int(best['v'][0]) != 1:
        raise SystemExit('mock plan changed an element the planner did not request')
    if best['score'] <= trace[0]['metrics']['score']:
        raise SystemExit('best score did not improve on the parent')
    seen = {'n': 0}

    def resample_many(state, compiled):
        seen['n'] += 1
        return resample(state, compiled)

    _best_many, trace_many = run_loop(
        parent, '', analyze, resample_many, rounds=1, llm='mock', n_samples=3,
    )
    if seen['n'] != 3 or len(trace_many[1].get('samples', [])) != 3:
        raise SystemExit(f'expected 3 samples in one round, got {seen["n"]} {trace_many[1].get("samples")}')
    if trace_many[1]['n_accept'] != 3:
        raise SystemExit(f'all identical samples should pass: {trace_many[1]["n_accept"]}')
    round_history = trace_many[1].get('history') or ''
    for label in ('Sample s0', 'Sample s1', 'Sample s2'):
        if label not in round_history:
            raise SystemExit('history missed a sample: ' + label)
    if '[Experience Summary]' not in build_design_prompt('ATOM TABLE', round_history):
        raise SystemExit('sample history was not placed in the experience section')
    if 'every sampled molecule' not in build_design_prompt('ATOM TABLE', round_history):
        raise SystemExit('experience section does not ask to read every sample')
    from closed_loop.reward import history_block
    rejected = history_block(1, {'edit_mode': 'local'}, samples=[
        {
            'sample': i,
            'metrics': {
                'accept': False,
                'goal_ok': False,
                'topology_ok': True,
                'score': 1,
                'consistency': 1,
                'clash_count': 0,
                'n_interactions': 0,
            },
            'kept': False,
        }
        for i in range(4)
    ])
    if 'No molecule was accepted' not in rejected or 'parent stayed unchanged' not in rejected or 'Sample s3' not in rejected:
        raise SystemExit('a fully rejected round is missing from history: ' + rejected)
    empty = history_block(1, {'edit_mode': 'local'}, samples=[], failures=['reconstruct failed'])
    if 'No molecule was accepted' not in empty or 'Reconstruction failed' not in empty:
        raise SystemExit('a round with no rebuilt molecule was not recorded: ' + empty)
    parent_pos = torch.tensor([[0.0, 0.0, 5.0], [1.5, 0.0, 5.0], [0.0, 0.0, 8.0]], dtype=torch.float32)
    kwargs = edit_kwargs(
        {
            'pos': parent_pos,
            'v': torch.tensor([1, 1, 1], dtype=torch.long),
        },
        compiled,
    )
    if kwargs['branch_after'] != 20 or kwargs['writeback_mode'] != 'clean':
        raise SystemExit(f'edit kwargs did not continue from the parent pose: {kwargs["branch_after"]}')
    if tuple(kwargs['history_pos'].shape) != (1, 3, 3):
        raise SystemExit('writeback is not the parent coordinates')
    if kwargs['atom_noise_mask'].tolist() != [True, False, False]:
        raise SystemExit(f'noise was not limited to the edit core: {kwargs["atom_noise_mask"].tolist()}')
    if torch.allclose(kwargs['branch_pos'], parent_pos) is False:
        raise SystemExit('restart pose is not the parent coordinates')
    if int(kwargs['plan_hbond_atom']) != -1:
        raise SystemExit('mock plan injected a hydrogen bond')
    if kwargs['pos_freeze_mask'].tolist() != [False, True, True]:
        raise SystemExit('atoms outside the edit core were not held')
    wide_plan = dict(plan)
    wide_plan['edit_mode'] = 'wide'
    wide_compiled = compile_plan(wide_plan, 3, pocket_pos, pocket_atoms)
    wide_kwargs = edit_kwargs(
        {'pos': parent_pos, 'v': torch.tensor([1, 1, 1], dtype=torch.long)},
        wide_compiled,
    )
    if wide_kwargs['branch_after'] != 1 or wide_compiled.get('scope_enforced') is not False:
        raise SystemExit(f'wide edit did not start at the first denoising step: {wide_kwargs["branch_after"]}')
    if wide_kwargs['atom_noise_mask'].tolist() != [True, True, True]:
        raise SystemExit(f'wide noise was not applied to every atom: {wide_kwargs["atom_noise_mask"].tolist()}')
    if wide_kwargs['pos_freeze_mask'].tolist() != [False, False, False]:
        raise SystemExit('wide edit still pinned coordinates')
    prompt = build_design_prompt('ATOM TABLE', '', initial_metrics='[Initial Molecule Metrics]\nQED: 0.5')
    from closed_loop.llm import build_executor_prompt
    spec = build_executor_prompt('DESIGN TEXT', 'ATOM TABLE')
    for section in ('[Instruction]', '[Design Objectives]', '[Design Requirements]'):
        if section not in prompt:
            raise SystemExit('design prompt missing ' + section)
    if 'scaffold hopping' not in prompt or '## Modification Steps' not in prompt or '## Final Design Requirements' not in prompt or 'Write in English' not in prompt:
        raise SystemExit('design prompt is not the CIDD modification discussion')
    if 'Only give modification steps' not in prompt or 'Do not generate SMILES' not in prompt or 'indented sub-points' not in prompt:
        raise SystemExit('design prompt does not ask for CIDD-style steps')
    if 'edit_atom_ids' in prompt or '[Additional JSON]' in prompt:
        raise SystemExit('design prompt still contains the executor JSON')
    from closed_loop.llm import _marked_smiles
    if _marked_smiles('The smiles string of the molecule is: $$$CCO$$$') != 'CCO':
        raise SystemExit('molgen smiles markers failed')
    if 'keep_atom_ids' not in spec or 'edit_atom_ids' not in spec:
        raise SystemExit('executor prompt lost the JSON contract')
    from closed_loop.llm import require_design_smiles
    missing_ok, missing_reason = require_design_smiles({})
    if missing_ok or 'smiles' not in missing_reason:
        raise SystemExit('missing smiles was accepted')
    ethanol = {'smiles': 'CCO'}
    smiles_ok, smiles_reason = require_design_smiles(ethanol)
    if not smiles_ok or ethanol['smiles'] != 'CCO':
        raise SystemExit('target smiles was not kept: ' + smiles_reason)
    if require_design_smiles({'smiles': 'C.C'})[0]:
        raise SystemExit('disconnected smiles was accepted')
    if '[Initial Molecule Metrics]' not in prompt or 'QED: 0.5' not in prompt:
        raise SystemExit('initial metrics were not placed in the prompt')
    if 'hard-protected' not in spec:
        raise SystemExit('executor prompt lost the protected-atom contract')
    if '0.5' not in spec or 'relax_atom_ids' not in spec:
        raise SystemExit('scope contract is missing from the executor prompt')
    if 'first denoising step' not in spec or '0.5 A scope limit is not applied' not in spec:
        raise SystemExit('executor prompt does not describe the wide coordinate release')
    if 'functional group' not in spec or 'directly bonded' not in spec:
        raise SystemExit('executor prompt lost the edit-mode contract')
    if 'Change one atom' in prompt or 'specify one hydrogen bond' in prompt:
        raise SystemExit('prompt still caps the plan at one edit')
    scoped = dict(plan)
    scoped['relax_atom_ids'] = [1]
    scoped_compiled = compile_plan(scoped, 3, pocket_pos, pocket_atoms)
    if scoped_compiled['pos_freeze_mask_list'] != [False, False, True]:
        raise SystemExit('relax shell was frozen with the protected scaffold')
    near = dict(scoped)
    near['relax_atom_ids'] = [1, 2]
    near_pos = np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [8.0, 0.0, 0.0]], dtype=np.float64)
    near_compiled = compile_plan(near, 3, pocket_pos, pocket_atoms, ligand_pos=near_pos)
    if near_compiled['relax_atom_ids'] != [1]:
        raise SystemExit(f'relax shell was not cut to the bonded neighbor: {near_compiled["relax_atom_ids"]}')
    empty_shell = dict(near)
    empty_shell['relax_atom_ids'] = []
    empty_compiled = compile_plan(empty_shell, 3, pocket_pos, pocket_atoms, ligand_pos=near_pos)
    if empty_compiled['relax_atom_ids'] != [1]:
        raise SystemExit(f'empty relax list was not filled: {empty_compiled["relax_atom_ids"]}')
    if 'up to 4' not in spec or 'up to 2 hydrogen bonds' not in spec:
        raise SystemExit('executor prompt still caps the plan at one edit')
    if 'QED and SA stay at least as high' not in spec or 'one heavy-atom neighbor' not in spec:
        raise SystemExit('docking success criterion or halogen rule is missing')
    if 'empty list is invalid' not in spec or '-Vina dock + QED + SA' not in spec:
        raise SystemExit('relax shell or ranking score is missing')
    if 'accepted no molecule' not in spec:
        raise SystemExit('executor prompt ignores a round that accepts nothing')
    if 'MMFF94' not in spec:
        raise SystemExit('executor prompt does not report MMFF')
    if 'PoseBusters' in prompt or 'pb_valid' in prompt or 'PoseBusters' in spec:
        raise SystemExit('prompt still reports PoseBusters')
    from rdkit import Chem
    from rdkit.Chem import AllChem
    ethanol = Chem.AddHs(Chem.MolFromSmiles('CCO'))
    AllChem.EmbedMolecule(ethanol, randomSeed=1)
    from closed_loop.chem import measure_mmff
    mmff = measure_mmff(ethanol)
    if mmff['mmff_pose'] is None or mmff['mmff_min'] is None or mmff['mmff_strain'] is None:
        raise SystemExit(f'mmff measurement failed: {mmff}')
    from closed_loop.report import render_report
    rendered = render_report({
        'ok': True,
        'interactions': [],
        'atoms': [],
        'qed': 0.5,
        'sa': 0.5,
        'vina_score': -1,
        'vina_min': -1,
        'vina_dock': -1,
        'mol_pass': False,
        'pb_valid': False,
        'pb_failed': 'bond_lengths',
        'mmff_pose': 10.0,
        'mmff_min': 2.0,
        'mmff_strain': 8.0,
    })
    if 'MMFF94' not in rendered:
        raise SystemExit('report does not show MMFF')
    if 'PoseBusters' in rendered or 'bond_lengths' in rendered:
        raise SystemExit('report still shows PoseBusters')
    if 'substituent or a functional group' not in spec:
        raise SystemExit('local mode is not a substituent or functional-group edit')
    if 'Bonds that touch the edit core or the relax shell may change' not in spec:
        raise SystemExit('executor prompt still freezes every parent bond')
    if 'Bonds that were not added or deleted must stay' in spec:
        raise SystemExit('executor prompt still requires every parent bond to stay')
    if 'drug-likeness (QED)' not in spec or 'synthesizability (SA)' not in spec:
        raise SystemExit('executor prompt does not ask to improve drug-likeness and synthesizability')
    for banned in ('Do not rebuild the scaffold', 'already match a residue', 'whole molecular structure'):
        if banned in prompt or banned in spec:
            raise SystemExit('prompt still contains ' + banned)
    branched = {
        'keep_atom_ids': [1, 2],
        'edit_atom_ids': [0],
        'open_channels': ['type'],
        'atom_type_bias': [{'atom_id': 0, 'type': 'Cl'}],
        'geometry': [],
    }
    if validate_plan(branched, 3, pocket_atoms, bonds=[(0, 1), (0, 2)])[0]:
        raise SystemExit('Cl on a branched atom was accepted')
    terminal = dict(branched)
    terminal['atom_type_bias'] = [{'atom_id': 0, 'type': 'F'}]
    terminal_ok, terminal_reason = validate_plan(terminal, 3, pocket_atoms, bonds=[(0, 1)])
    if not terminal_ok:
        raise SystemExit('F on a terminal atom was rejected: ' + terminal_reason)
    if 'add up to 3 atoms' not in spec or 'delete up to 2 atoms' not in spec:
        raise SystemExit('executor prompt does not allow add and delete')
    if 'Do not add or delete atoms' in prompt or 'Do not add or delete atoms' in spec:
        raise SystemExit('prompt still forbids add and delete')
    from closed_loop.plan import prepare_graph, topology_matches, type_name_to_class
    edit_pos = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
    edit_v = np.array([1, 1, 1], dtype=np.int64)
    edit_bonds = [(0, 1), (1, 2)]
    grow_pocket = np.array([[0.0, -4.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
    grow = {
        'keep_atom_ids': [0, 1],
        'edit_atom_ids': [2],
        'relax_atom_ids': [],
        'open_channels': ['type', 'bond'],
        'atom_type_bias': [],
        'delete_atom_ids': [2],
        'add_atoms': [{'parent_atom': 0, 'type': 'O', 'res': 'A:ASP85', 'atom': 'OD1'}],
        'geometry': [{'kind': 'hbond', 'add_index': 0, 'res': 'A:ASP85', 'atom': 'OD1', 'dist': 2.8}],
    }
    prepared = prepare_graph(edit_pos, edit_v, edit_bonds, grow, grow_pocket, pocket_atoms)
    if prepared['n'] != 3 or prepared['kept_bonds'] != [(0, 1)] or prepared['allowed_bonds'] != [(0, 2)]:
        raise SystemExit(f'graph edit bonds changed: {prepared["kept_bonds"]} {prepared["allowed_bonds"]}')
    placed = prepared['state']['pos'][2].tolist()
    if abs(placed[1] + 1.43) > 0.05 or abs(placed[0]) > 0.05:
        raise SystemExit(f'new atom was not placed toward the residue: {placed}')
    if int(prepared['state']['v'][2]) != type_name_to_class('O'):
        raise SystemExit('new atom type was not oxygen')
    if prepared['plan']['edit_atom_ids'] != [1, 2]:
        raise SystemExit(f'noise core missed the new atom or the deletion neighbor: {prepared["plan"]["edit_atom_ids"]}')
    grown = compile_plan(
        prepared['plan'], prepared['n'], grow_pocket, pocket_atoms,
        ligand_pos=prepared['state']['pos'], bonds=prepared['state']['bond_index'],
    )
    if grown['plan_hbond_atom'] != 2 or grown['freeze_atom_mask_list'] != [True, False, False]:
        raise SystemExit('compiled graph edit did not noise the new atom')
    if not topology_matches([(0, 1), (0, 2)], [(0, 1)], [(0, 2)]):
        raise SystemExit('matching topology was rejected')
    if topology_matches([(0, 1), (1, 2), (0, 2)], [(0, 1)], [(0, 2)]):
        raise SystemExit('rewired bond was accepted')
    if not topology_matches([(0, 1), (1, 2), (0, 2)], [(0, 1)], [(0, 2)], flexible=[1, 2]):
        raise SystemExit('bond change inside the edit region was rejected')
    if topology_matches([(1, 2), (0, 2)], [(0, 1), (2, 3)], [(0, 2)], flexible=[0, 1]):
        raise SystemExit('bond between protected atoms was allowed to disappear')
    too_add = dict(grow)
    too_add['add_atoms'] = list(grow['add_atoms']) * 4
    if validate_plan(too_add, 3, pocket_atoms, bonds=edit_bonds)[0]:
        raise SystemExit('four added atoms were accepted')
    too_del = dict(grow)
    too_del['keep_atom_ids'] = []
    too_del['edit_atom_ids'] = [0, 1, 2]
    too_del['delete_atom_ids'] = [0, 1, 2]
    too_del['add_atoms'] = []
    too_del['geometry'] = []
    if validate_plan(too_del, 3, pocket_atoms, bonds=edit_bonds)[0]:
        raise SystemExit('three deleted atoms were accepted')
    chain = dict(grow)
    chain['edit_mode'] = 'wide'
    chain['geometry'] = []
    chain['add_atoms'] = [
        {'parent_atom': 0, 'type': 'C', 'res': 'A:ASP85', 'atom': 'OD1'},
        {'parent_add_index': 0, 'type': 'O', 'res': 'A:ASP85', 'atom': 'OD1'},
    ]
    chain_ok, chain_reason = validate_plan(chain, 3, pocket_atoms, bonds=edit_bonds)
    if not chain_ok:
        raise SystemExit('wide branch was rejected: ' + chain_reason)
    local_chain = dict(chain)
    local_chain['edit_mode'] = 'local'
    if validate_plan(local_chain, 3, pocket_atoms, bonds=edit_bonds)[0]:
        raise SystemExit('local plan accepted a chained new atom')
    chained = prepare_graph(edit_pos, edit_v, edit_bonds, chain, grow_pocket, pocket_atoms)
    if chained['n'] != 4 or chained['allowed_bonds'] != [(0, 2), (2, 3)]:
        raise SystemExit(f'wide branch bonds changed: {chained["allowed_bonds"]}')
    if 'edit_mode local' not in spec or 'edit_mode wide' not in spec:
        raise SystemExit('executor prompt does not offer both edit modes')
    if '{"res":"B:TYR126","atom":"OH"}' not in spec or '{"res":"A","atom":"ASP85 OD1"}' not in spec:
        raise SystemExit('executor prompt does not show how to split residue and atom')
    glued = {
        'keep_atom_ids': [1, 2],
        'edit_atom_ids': [0],
        'open_channels': ['type'],
        'geometry': [{'kind': 'hbond', 'atom_id': 0, 'res': 'A', 'atom': 'ASP85 OD1', 'dist': 3.0}],
    }
    glued_ok, glued_reason = validate_plan(glued, 3, pocket_atoms)
    if not glued_ok or glued['geometry'][0]['res'] != 'A:ASP85' or glued['geometry'][0]['atom'] != 'OD1':
        raise SystemExit('glued residue fields were not repaired: ' + glued_reason)
    from closed_loop.report import render_report
    rendered = render_report({
        'ok': True,
        'interactions': [{'type': 'hbond', 'lig_atom': 0, 'res': 'A:ASP85', 'atom': 'OD1'}],
        'atoms': [{
            'atom_id': 0, 'type': 'O', 'nearest_res': 'A:ASP85',
            'nearest_atom': 'OD1', 'nearest_dist': 2.8,
        }],
    })
    if 'residue A:ASP85 atom OD1' not in rendered:
        raise SystemExit('atom table still glues the residue and the atom name')
    multi = {
        'keep_atom_ids': [2],
        'edit_atom_ids': [0, 1],
        'open_channels': ['type'],
        'atom_type_bias': [
            {'atom_id': 0, 'type': 'N'},
            {'atom_id': 1, 'type': 'O'},
        ],
        'geometry': [
            {'kind': 'hbond', 'atom_id': 0, 'res': 'A:ASP85', 'atom': 'OD1', 'dist': 3.0},
            {'kind': 'hbond', 'atom_id': 1, 'res': 'A:ALA12', 'atom': 'CA', 'dist': 3.2},
        ],
        'branch_after': 20,
    }
    multi_ok, multi_reason = validate_plan(multi, 3, pocket_atoms)
    if not multi_ok:
        raise SystemExit('two type changes and two hbonds were rejected: ' + multi_reason)
    multi_compiled = compile_plan(multi, 3, pocket_pos, pocket_atoms)
    if multi_compiled['plan_type_atoms'] != [0, 1] or len(multi_compiled['expect_hbonds']) != 2:
        raise SystemExit('multi plan was not compiled')
    too_many = dict(multi)
    too_many['atom_type_bias'] = [{'atom_id': 0, 'type': 'N'}] * 5
    if validate_plan(too_many, 3, pocket_atoms)[0]:
        raise SystemExit('five type changes were accepted')
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from closed_loop.stages import fragment_match_prompt, fragment_text, interaction_analysis_prompt
    mol = Chem.AddHs(Chem.MolFromSmiles('Oc1ccccc1'))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    text = fragment_text(mol)
    if 'c1ccccc1O' not in text and 'Oc1ccccc1' not in text and 'phenol' not in text.lower():
        if not text.strip():
            raise SystemExit('fragment text is empty')
    sample = {
        'text': 'hbond atom 0 — A:SER1 OG',
        'fragment_text': text,
        'smiles': 'Oc1ccccc1',
        'interactions': [],
        'qed': 0.5,
        'sa': 0.5,
        'vina_score': -1,
        'vina_min': -1,
        'vina_dock': -1,
    }
    match = fragment_match_prompt(sample)
    analysis = interaction_analysis_prompt(sample, 'The fragment phenol interacts with SER1.', '', '')
    for heading in ('## Overall Assessment', '## Favorable Features', '## Limitations and Risks', '## Key Interaction Fragments', '## Design Implications'):
        if heading not in analysis:
            raise SystemExit('interaction analysis prompt missing ' + heading)
    if 'fragment level' not in match or 'atom level' not in match or 'only one fragment' not in match:
        raise SystemExit('fragment match prompt lost the fragment and atom instructions')
    if 'functional group' not in analysis or 'replaces the scaffold' not in analysis:
        raise SystemExit('analysis prompt lost the local and wide definitions')
    if '[Experience Summary]' in prompt:
        raise SystemExit('empty history should not add an experience section')
    experienced = build_design_prompt('ATOM TABLE', 'previous reflection')
    if '[Experience Summary]' not in experienced or 'previous reflection' not in experienced:
        raise SystemExit('history was not placed in the experience section')
    from closed_loop.init_mol import load_init_sdf, resolve_init_sdf
    init_path = resolve_init_sdf(
        '/home/gouyuxin/PAFlow_bond9/results/bond4_t0t3', pocket_index=0, sample_index=0,
    )
    init_pos, init_v = load_init_sdf(init_path)
    if int(init_pos.size(0)) != 24 or int(init_v.size(0)) != 24:
        raise SystemExit(f'init sdf atom count changed: {int(init_pos.size(0))}')
    from closed_loop.phase import load_result_traj, lock_rows, result_traj_path
    traj_pos, traj_v = load_result_traj(result_traj_path(
        '/home/gouyuxin/PAFlow_bond9/results/bond4_t0t3', 0,
    ), 0)
    type_rows, _coord_rows = lock_rows(traj_pos, traj_v)
    if int(np.median(type_rows)) != 26:
        raise SystemExit(f'type-lock median changed: {int(np.median(type_rows))}')
    delta = traj_pos - traj_pos[-1]
    rmsd = torch.sqrt((delta * delta).sum(dim=-1).mean(dim=-1))
    stay = next(k for k in range(50) if bool(torch.all(rmsd[k:] <= 0.5)))
    if stay != 35:
        raise SystemExit(f'coordinate-lock row changed: {stay}')
    print('closed-loop selftest ok')


def _load_test_set(checkpoint):
    """只读数据集，不加载生成模型。"""
    from torch_geometric.transforms import Compose

    from datasets import get_dataset
    from utils.esm_pocket import AttachESMPocket, peek_esm_dim
    import utils.transforms as trans

    ckpt = torch.load(checkpoint, map_location='cpu')
    data_cfg = ckpt['config'].data
    esm_cache = getattr(data_cfg, 'esm_cache', None) or ''
    esm_dim = peek_esm_dim(esm_cache)
    protein_featurizer = trans.FeaturizeProteinAtom(esm_dim=esm_dim)
    ligand_atom_mode = data_cfg.transform.ligand_atom_mode
    ligand_featurizer = trans.FeaturizeLigandAtom(ligand_atom_mode)
    bond_featurizer = trans.FeaturizeLigandBond()
    transform_list = [protein_featurizer, ligand_featurizer, bond_featurizer]
    if esm_dim:
        transform_list.append(AttachESMPocket(esm_cache, pocket_root=data_cfg.path))
    _, subsets = get_dataset(config=data_cfg, transform=Compose(transform_list))
    return subsets['test'], ligand_atom_mode, data_cfg.path


def _plan_only(args):
    """第 0 轮评估后只向规划器要一个方案，不重采样。"""
    from closed_loop.init_mol import load_init_bonds, load_init_sdf, resolve_init_sdf
    from closed_loop.llm import initial_metrics_text, propose
    from closed_loop.phase import load_result_traj, result_traj_path
    from closed_loop.report import analyze_generated, render_report
    from closed_loop.reward import baseline_score, clash_count

    if not args.init_sdf:
        raise SystemExit('--plan_only 需要 --init_sdf，避免为了父代去采样')
    test_set, ligand_atom_mode, data_root = _load_test_set(args.checkpoint)
    data = test_set[args.pocket_index]
    os.makedirs(args.out, exist_ok=True)
    init_sdf = resolve_init_sdf(args.init_sdf, args.pocket_index, args.sample_index)
    parent_pos, parent_v = load_init_sdf(init_sdf, ligand_atom_mode)
    parent_bonds = load_init_bonds(init_sdf)
    phase_pos, phase_v = load_result_traj(
        result_traj_path(args.init_sdf, args.pocket_index), args.sample_index,
    )
    if int(phase_pos.shape[1]) != int(parent_pos.size(0)):
        raise RuntimeError(
            f'trajectory atoms {int(phase_pos.shape[1])} != sdf atoms {int(parent_pos.size(0))}'
        )
    if torch.linalg.norm(parent_pos - phase_pos[-1], dim=-1).max() < 0.05:
        parent_v = phase_v[-1].to(dtype=parent_v.dtype)
    filename = data.protein_filename
    pocket_pdb = filename if os.path.isabs(filename) else os.path.join(data_root, filename)
    ligand_fn = data.ligand_filename
    receptor_rel = os.path.join(
        os.path.dirname(ligand_fn), os.path.basename(ligand_fn)[:10] + '.pdb',
    )
    receptor_pdb = os.path.join(args.protein_root, receptor_rel)
    print(f'init sdf {init_sdf} atoms {int(parent_pos.size(0))}', flush=True)
    print('round 0: PLIP and Vina, no sampling', flush=True)
    report = analyze_generated(
        parent_pos, parent_v, pocket_pdb, os.path.join(args.out, 'round0'),
        ligand_atom_mode, 'round0', receptor_pdb=receptor_pdb,
    )
    from closed_loop.chem import apply_best_vina, load_saved_vina
    saved_vina = load_saved_vina(args.init_sdf, args.pocket_index, args.sample_index)
    apply_best_vina(report, saved_vina)
    if report.get('vina_dock_saved') is not None or report.get('vina_dock_measured') is not None:
        print(
            "vina baseline "
            f"score {report.get('vina_score')} min {report.get('vina_min')} dock {report.get('vina_dock')} "
            f"(saved {report.get('vina_score_saved')}, {report.get('vina_min_saved')}, {report.get('vina_dock_saved')}; "
            f"measured {report.get('vina_score_measured')}, {report.get('vina_min_measured')}, {report.get('vina_dock_measured')})",
            flush=True,
        )
    report['text'] = render_report(report, round_id=0)
    clashes = clash_count(parent_pos.detach().cpu().numpy(), report['pocket_pos'])
    score = baseline_score(
        vina_dock=report.get('vina_dock'), qed=report.get('qed'), sa=report.get('sa'),
    )
    print(
        f"round 0 score {score} QED {report.get('qed')} SA {report.get('sa')} "
        f"Vina dock {report.get('vina_dock')}",
        flush=True,
    )
    api = {
        'base_url': args.api_base,
        'api_key': args.api_key,
        'model': args.api_model,
        'log_path': os.path.join(args.out, 'llm_messages.jsonl'),
        'planner': args.planner,
    }
    plan = propose(
        report, '', args.llm, int(parent_pos.size(0)), api=api,
        initial_metrics=initial_metrics_text(report, clashes, score),
        ligand_pos=parent_pos, bonds=parent_bonds,
    )
    payload = {
        'pocket_index': args.pocket_index,
        'sample_index': args.sample_index,
        'init_sdf': init_sdf,
        'score': score,
        'qed': report.get('qed'),
        'sa': report.get('sa'),
        'vina_dock': report.get('vina_dock'),
        'smiles': report.get('smiles'),
        'plan': plan,
        'report': report['text'],
    }
    out_path = os.path.join(args.out, 'plan.json')
    with open(out_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    print(f'wrote {out_path}', flush=True)


def _real(args):
    from scripts.run_stage0 import _load, _sample_once

    model, test_set, ligand_atom_mode = _load(args.checkpoint, args.model_variant, args.device)
    data = test_set[args.pocket_index]
    os.makedirs(args.out, exist_ok=True)
    init_sdf = ''
    if args.init_sdf:
        from closed_loop.init_mol import load_init_bonds, load_init_sdf, resolve_init_sdf
        init_sdf = resolve_init_sdf(args.init_sdf, args.pocket_index, args.sample_index)
        parent_pos, parent_v = load_init_sdf(init_sdf, ligand_atom_mode)
        parent_bonds = load_init_bonds(init_sdf)
        parent_pack = None
        parent_out = None
        from closed_loop.phase import load_result_traj, result_traj_path
        phase_pos, phase_v = load_result_traj(
            result_traj_path(args.init_sdf, args.pocket_index), args.sample_index,
        )
        if int(phase_pos.shape[1]) != int(parent_pos.size(0)):
            raise RuntimeError(
                f'trajectory atoms {int(phase_pos.shape[1])} != sdf atoms {int(parent_pos.size(0))}'
            )
        if torch.linalg.norm(parent_pos - phase_pos[-1], dim=-1).max() < 0.05:
            parent_v = phase_v[-1].to(dtype=parent_v.dtype)
        print(f'init sdf {init_sdf} atoms {int(parent_pos.size(0))}')
        from closed_loop.chem import load_saved_vina
        saved_vina = load_saved_vina(args.init_sdf, args.pocket_index, args.sample_index)
    else:
        saved_vina = {}
        parent_out, parent_pack, _batch = _sample_once(
            model, data, args.device, None, {'pos_grad_w': args.pos_grad_w},
        )
        parent_pos = parent_pack['pos'][-1]
        parent_v = parent_pack['v'][-1]
    n_atoms = int(parent_pos.size(0))
    filename = data.protein_filename
    pocket_pdb = filename if os.path.isabs(filename) else os.path.join(model.data_root, filename)
    ligand_fn = data.ligand_filename
    receptor_rel = os.path.join(
        os.path.dirname(ligand_fn), os.path.basename(ligand_fn)[:10] + '.pdb',
    )
    receptor_pdb = os.path.join(args.protein_root, receptor_rel)

    def analyze(state, tag):
        pos = state['pos'][-1] if getattr(state['pos'], 'ndim', 2) == 3 else state['pos']
        v = state['v'][-1] if getattr(state['v'], 'ndim', 1) == 2 else state['v']
        if torch.is_tensor(pos):
            pos = pos.detach().cpu()
            v = v.detach().cpu()
        return analyze_generated(
            pos, v, pocket_pdb, os.path.join(args.out, tag), ligand_atom_mode, tag,
            receptor_pdb=receptor_pdb,
        )

    def resample(state, compiled):
        pos = state['pos']
        v = state['v']
        if torch.is_tensor(pos) and pos.ndim == 3:
            pos = pos[-1]
            v = v[-1]
        hist = state.get('history_pos')
        full_hist = hist is not None and torch.is_tensor(hist) and int(hist.size(0)) == 50
        base = {
            'pos': pos,
            'v': v,
            'edge': state.get('edge'),
            'phase_pos': state.get('phase_pos'),
            'phase_v': state.get('phase_v'),
        }
        if base['phase_pos'] is None and full_hist:
            base['phase_pos'] = hist
            base['phase_v'] = state.get('history_v')
        kwargs = edit_kwargs(base, compiled)
        sample_atoms = len(compiled.get('freeze_atom_mask_list') or []) or n_atoms
        _out, pack, _b = _sample_once(
            model, data, args.device, sample_atoms,
            {'pos_grad_w': args.pos_grad_w, **kwargs},
        )
        new_hist = pack['pos']
        keep_hist = torch.is_tensor(new_hist) and int(new_hist.size(0)) == 50
        return {
            'pos': pack['pos'][-1],
            'v': pack['v'][-1],
            'history_pos': new_hist if keep_hist else None,
            'history_v': pack['v'] if keep_hist else None,
            'history_edge': pack['edge'] if keep_hist else None,
            'v_prior': pack['v_prior'],
            'phase_pos': state.get('phase_pos'),
            'phase_v': state.get('phase_v'),
            'edge': state.get('edge'),
        }

    if parent_pack is None:
        parent = {
            'pos': parent_pos,
            'v': parent_v,
            'history_pos': None,
            'history_v': None,
            'history_edge': None,
            'v_prior': None,
            'phase_pos': phase_pos,
            'phase_v': phase_v,
            'bond_index': parent_bonds,
            'saved_vina': saved_vina,
        }
    else:
        parent = {
            'pos': parent_pos,
            'v': parent_v,
            'history_pos': parent_pack['pos'],
            'history_v': parent_pack['v'],
            'history_edge': parent_pack['edge'],
            'v_prior': parent_pack['v_prior'],
            'phase_pos': parent_pack['pos'],
            'phase_v': parent_pack['v'],
        }
    api = {
        'base_url': args.api_base,
        'api_key': args.api_key,
        'model': args.api_model,
        'log_path': os.path.join(args.out, 'llm_messages.jsonl'),
        'planner': args.planner,
    }
    best, trace = run_loop(
        parent, pocket_pdb, analyze, resample,
        rounds=args.rounds, llm=args.llm, api=api, mode=ligand_atom_mode,
        n_samples=args.n_samples,
    )
    payload = {
        'pocket_index': args.pocket_index,
        'init_sdf': init_sdf,
        'rounds': [
            {k: v for k, v in item.items() if k != 'report'} | {'report': item.get('report', '')}
            for item in trace
        ],
        'best_round': int(best.get('round', 0)),
        'best_score': best.get('score'),
        'best_metrics': best.get('metrics'),
    }
    out_path = os.path.join(args.out, 'trace.json')
    with open(out_path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
    print(f'best round {payload["best_round"]} score {payload["best_score"]}')
    print(f'wrote {out_path}')
    del parent_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--model_variant', type=str, default='guide_bond4')
    parser.add_argument('--pocket_index', type=int, default=0)
    parser.add_argument('--init_sdf', type=str, default='', help='起始 SDF 或 bond4_t0t3 结果目录，给出后不再采样父代')
    parser.add_argument('--sample_index', type=int, default=0, help='init_sdf 为目录时使用 res_{sample_index}.sdf')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--n_samples', type=int, default=4, help='每一轮用同一方案采样的分子数，取得分最高且过门的一个')
    parser.add_argument('--llm', choices=['mock', 'api'], default='mock')
    parser.add_argument('--planner', choices=['staged', 'single'], default='staged')
    parser.add_argument('--api_base', type=str, default=os.environ.get('LLM_API_BASE', ''))
    parser.add_argument('--api_key', type=str, default=os.environ.get('LLM_API_KEY', ''))
    parser.add_argument('--api_model', type=str, default=os.environ.get('LLM_MODEL', 'gpt-4o-mini'))
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--pos_grad_w', type=float, default=1.0)
    parser.add_argument('--protein_root', type=str, default='/home/gouyuxin/DMDiff/data/test_set')
    parser.add_argument('--plan_only', action='store_true', help='只做第 0 轮评估和规划，不调用生成模型')
    parser.add_argument('--out', type=str, default='results/closed_loop')
    args = parser.parse_args()
    if args.selftest:
        _selftest()
        return
    if not args.checkpoint:
        raise SystemExit('checkpoint is required unless --selftest')
    if args.plan_only:
        _plan_only(args)
        return
    _real(args)


if __name__ == '__main__':
    main()
