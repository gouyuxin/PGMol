#!/usr/bin/env python3
"""Offline ESM-2 on the full chain. Compact cache, two later readouts:

  seq_repr[seq_key]           (L, D)     unique full chains
  pockets[fn].atom_idx        (N_atoms,) → atom-level broadcast
  pockets[fn].res_idx         (R,)       → residue-level alignment

  cache.atom_emb(fn) → (N_atoms, D)
  cache.res_emb(fn)  → (R, D)

Demo (mapping only):

  conda activate paflow
  python scripts/data_preparation/precompute_esm_pocket.py --demo --map_only

Encode + save:

  pip install fair-esm
  python scripts/data_preparation/precompute_esm_pocket.py \\
    --data_dir /home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0_pocket10_bond \\
    --rec_dir  /home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0 \\
    --save_path /home/gouyuxin/DMDiff/data/crossdocked/esm2_t12_35M_pocket10.pt \\
    --model esm2_t12_35M_UR50D --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import torch
from tqdm.auto import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from utils.esm_pocket import (  # noqa: E402
    DEFAULT_REC_DIR,
    ESMEncoder,
    ESMPocketCache,
    ESM_DIM,
    atom_seq_indices,
    parse_pdb_atoms,
    pocket_residue_tables,
    resolve_full_sequences,
    seq_key_of,
)


DEMO_POCKET = (
    "ZAP70_HUMAN_327_607_0/"
    "2ozo_A_rec_2ozo_anp_lig_tt_min_0_pocket10.pdb"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--data_dir",
        default="/home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0_pocket10_bond",
    )
    p.add_argument("--rec_dir", default=DEFAULT_REC_DIR)
    p.add_argument("--index_path", default="")
    p.add_argument(
        "--save_path",
        default="/home/gouyuxin/DMDiff/data/crossdocked/esm2_t12_35M_pocket10.pt",
    )
    p.add_argument("--model", default="esm2_t12_35M_UR50D", choices=list(ESM_DIM))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max_items", type=int, default=-1)
    p.add_argument("--fill_gap_max", type=int, default=10)
    p.add_argument("--map_only", action="store_true", help="skip ESM forward; report mapping stats")
    p.add_argument("--demo", action="store_true", help="run the ZAP70 pocket example")
    p.add_argument("--uniprot_cache", default="/home/gouyuxin/DMDiff/data/crossdocked/uniprot_fasta")
    return p.parse_args()


def load_index(data_dir, index_path):
    path = index_path or os.path.join(data_dir, "index.pkl")
    with open(path, "rb") as f:
        index = pickle.load(f)
    out = []
    for i, rec in enumerate(index):
        pocket_fn = rec[0] if isinstance(rec, (list, tuple)) else rec
        if not pocket_fn:
            continue
        out.append(pocket_fn)
    return out


def process_pocket(pocket_rel, data_dir, rec_dir, fill_gap_max, uniprot_cache):
    pocket_path = os.path.join(data_dir, pocket_rel)
    atoms = parse_pdb_atoms(pocket_path)
    seqs, idx_map, meta = resolve_full_sequences(
        pocket_rel, atoms, rec_dir=rec_dir, fill_gap_max=fill_gap_max,
        uniprot_cache=uniprot_cache,
    )
    atom_idx, n_match = atom_seq_indices(atoms, idx_map, seqs)
    chains = []
    chain_to_i = {}
    atom_chain = []
    for a in atoms:
        c = a["chain"]
        if c not in chain_to_i:
            chain_to_i[c] = len(chains)
            chains.append(c)
        atom_chain.append(chain_to_i[c])
    res_idx, res_chain, atom_to_res, res_pdb_id = pocket_residue_tables(
        atoms, atom_idx, atom_chain,
    )
    chain_seq_keys = [
        seq_key_of(meta["seq_source"], c, seqs.get(c, "")) for c in chains
    ]
    rec = {
        "atom_idx": torch.from_numpy(atom_idx),
        "atom_chain": torch.tensor(atom_chain, dtype=torch.long),
        "atom_to_res": atom_to_res,
        "res_idx": res_idx,
        "res_chain": res_chain,
        "res_pdb_id": res_pdb_id,
        "chains": chains,
        "chain_seq_keys": chain_seq_keys,
        "n_atoms": len(atoms),
        "n_pocket_res": int(res_idx.numel()),
        "n_aa_match": n_match,
        "match_frac": n_match / max(len(atoms), 1),
        **{k: v for k, v in meta.items() if k not in ("n_aa_match", "match_frac", "n_pocket_res")},
    }
    return atoms, seqs, rec


def print_demo(pocket_rel, seqs, rec, atoms):
    print("pocket ", pocket_rel)
    print("source ", rec.get("seq_source"), rec.get("rec_rel") or rec.get("uniprot_id"))
    for c, s in seqs.items():
        print(f"  chain {c!r} len={len(s)}  {s[:80]}{'...' if len(s) > 80 else ''}")
    print(
        f"atoms={rec['n_atoms']}  pocket_res={rec['n_pocket_res']}  "
        f"mapped={rec['n_mapped']}  aa_match_atoms={rec['n_aa_match']}  "
        f"match_frac={rec['match_frac']:.3f}"
    )
    shown = 0
    last_key = None
    idx = rec["atom_idx"].tolist()
    for a, j in zip(atoms, idx):
        key = (a["chain"], a["res_id"], a["insert"])
        if key == last_key:
            continue
        last_key = key
        seq = seqs.get(a["chain"], "")
        hit = seq[j] if 0 <= j < len(seq) else "-"
        print(f"  {a['aa']} {a['chain']}{a['res_id']}{a['insert']} -> idx {j:4d} seq={hit}")
        shown += 1
        if shown >= 12:
            print("  ...")
            break


def main():
    args = parse_args()
    if args.demo:
        pockets = [DEMO_POCKET]
    else:
        pockets = load_index(args.data_dir, args.index_path)
        if args.max_items > 0:
            pockets = pockets[: args.max_items]

    encoder = None
    seq_repr = {}
    if not args.map_only:
        print("loading", args.model, "on", args.device)
        encoder = ESMEncoder(args.model, device=args.device)

    pocket_table = {}
    n_rec = n_uni = n_xpad = 0
    match_sum = 0.0

    for pocket_rel in tqdm(pockets, desc="pockets"):
        atoms, seqs, rec = process_pocket(
            pocket_rel, args.data_dir, args.rec_dir, args.fill_gap_max, args.uniprot_cache,
        )
        src = rec.get("seq_source")
        n_rec += src == "rec"
        n_uni += src == "uniprot"
        n_xpad += src == "pocket_xpad"
        match_sum += rec["match_frac"]

        if encoder is not None:
            for c, skey in zip(rec["chains"], rec["chain_seq_keys"]):
                if skey in seq_repr:
                    continue
                seq = seqs.get(c, "")
                seq_repr[skey] = encoder.encode(seq).half() if seq else torch.zeros(0, encoder.dim)

        pocket_table[pocket_rel] = rec
        if args.demo:
            print_demo(pocket_rel, seqs, rec, atoms)
            if encoder is not None:
                tmp = ESMPocketCache({
                    "dim": encoder.dim,
                    "seq_repr": seq_repr,
                    "pockets": {pocket_rel: rec},
                })
                a_emb = tmp.atom_emb(pocket_rel)
                r_emb = tmp.res_emb(pocket_rel)
                print(
                    f"ESM {args.model}  seq_keys={len(seq_repr)}  "
                    f"atom_emb={tuple(a_emb.shape)}  res_emb={tuple(r_emb.shape)}"
                )

    print(
        f"done n={len(pocket_table)}  rec={n_rec} uniprot={n_uni} xpad={n_xpad}  "
        f"mean_atom_match={match_sum / max(len(pocket_table), 1):.3f}  "
        f"unique_seq={len(seq_repr)}"
    )
    if args.map_only:
        return

    payload = {
        "model_name": args.model,
        "dim": ESM_DIM[args.model],
        "repr_layer": encoder.repr_layer,
        "rec_dir": args.rec_dir,
        "data_dir": args.data_dir,
        "seq_repr": seq_repr,
        "pockets": pocket_table,
    }
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    torch.save(payload, args.save_path)
    n_seq_rows = sum(int(v.size(0)) for v in seq_repr.values())
    print(
        f"wrote {args.save_path}  unique_seq={len(seq_repr)}  "
        f"seq_rows={n_seq_rows}  dim={ESM_DIM[args.model]}  pockets={len(pocket_table)}"
    )


if __name__ == "__main__":
    main()
