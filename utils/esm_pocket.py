"""ESM-2 on the full chain, then index-select pocket residues.

Correct usage (do NOT concatenate pocket residues into a fake sequence):

  rec PDB / UniProt domain  →  ESM-2(full sequence)  →  (L, D)
        pocket PDB (chain, res_id)  →  index-select  →  (n_pocket_res, D)
        broadcast to atoms of that residue           →  (N_atoms, D)

CrossDocked rec files live in the non-pocket10 tree, e.g.
  /home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0/{family}/{pdb}_{chain}_rec.pdb
"""

from __future__ import annotations

import hashlib
import os
import re
import urllib.request
from collections import OrderedDict

import numpy as np
import torch

from datasets.pl_data import ProteinLigandData
from utils.data import PDBProtein

AA_3TO1 = dict(PDBProtein.AA_NAME_SYM)
ESM_DIM = {
    "esm2_t6_8M_UR50D": 320,
    "esm2_t12_35M_UR50D": 480,
    "esm2_t30_150M_UR50D": 640,
    "esm2_t33_650M_UR50D": 1280,
}
FAMILY_RE = re.compile(r"^(.+)_(\d+)_(\d+)_(\d+)$")
POCKET_REC_RE = re.compile(r"^(.+_rec)_.+$")
DEFAULT_REC_DIR = "/home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0"
DEFAULT_UNIPROT_CACHE = "/home/gouyuxin/DMDiff/data/crossdocked/uniprot_fasta"


def parse_family_dir(family: str):
    m = FAMILY_RE.match(family or "")
    if not m:
        return None, None, None
    return m.group(1), int(m.group(2)), int(m.group(3))


def pocket_to_rec_rel(pocket_rel: str):
    pocket_rel = pocket_rel.replace("\\", "/")
    if "/" not in pocket_rel:
        return None
    family, fn = pocket_rel.split("/", 1)
    m = POCKET_REC_RE.match(fn)
    if not m:
        return None
    return f"{family}/{m.group(1)}.pdb"


def parse_pdb_atoms(path: str):
    atoms = []
    with open(path, "r") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            res_name = line[17:20].strip()
            if res_name not in AA_3TO1:
                continue
            try:
                res_id = int(line[22:26])
            except ValueError:
                continue
            atoms.append(
                {
                    "chain": line[21:22],
                    "res_id": res_id,
                    "insert": line[26:27].strip(),
                    "aa": AA_3TO1[res_name],
                    "atom_name": line[12:16].strip(),
                }
            )
    return atoms


def unique_residues(atoms):
    order = []
    aa_of = OrderedDict()
    for a in atoms:
        key = (a["chain"], a["res_id"], a["insert"])
        if key not in aa_of:
            aa_of[key] = a["aa"]
            order.append(key)
    return order, aa_of


def chain_sequence_from_residues(keys, aa_of, chain: str, fill_gap_max: int = 10):
    """Build a contiguous AA string for one chain; map residue key → seq index."""
    items = [(r, ins, aa_of[(chain, r, ins)]) for (c, r, ins) in keys if c == chain]
    if not items:
        return "", {}
    items.sort(key=lambda x: (x[0], x[1]))
    seq = []
    idx_map = {}
    prev_r, prev_ins = None, None
    for r, ins, aa in items:
        if (
            fill_gap_max > 0
            and prev_r is not None
            and ins == ""
            and prev_ins == ""
            and r - prev_r > 1
            and (r - prev_r - 1) <= fill_gap_max
        ):
            seq.extend(["X"] * (r - prev_r - 1))
        idx_map[(chain, r, ins)] = len(seq)
        seq.append(aa)
        prev_r, prev_ins = r, ins
    return "".join(seq), idx_map


def sequences_from_atoms(atoms, fill_gap_max: int = 10):
    keys, aa_of = unique_residues(atoms)
    chains = []
    for c, _, _ in keys:
        if c not in chains:
            chains.append(c)
    seqs = {}
    idx_map = {}
    for c in chains:
        s, m = chain_sequence_from_residues(keys, aa_of, c, fill_gap_max=fill_gap_max)
        if s:
            seqs[c] = s
            idx_map.update(m)
    return seqs, idx_map


def fetch_uniprot_seq(uniprot_id: str, cache_dir: str = DEFAULT_UNIPROT_CACHE):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{uniprot_id}.fasta")
    if not os.path.isfile(path):
        url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                text = resp.read().decode("utf-8")
        except Exception as exc:
            raise RuntimeError(f"UniProt fetch failed for {uniprot_id}: {exc}") from exc
        with open(path, "w") as f:
            f.write(text)
    seq = []
    with open(path, "r") as f:
        for line in f:
            if line.startswith(">"):
                continue
            seq.append(line.strip())
    return "".join(seq)


def map_pocket_to_uniprot(pocket_aa_of, full_seq: str, start: int, end: int):
    """Map pocket (chain, res_id, insert) → index in domain sequence.

    First try PDB res_id as UniProt numbering (idx = res_id - start).
    If AA match is poor, search a small offset.
    """
    domain = full_seq[start - 1 : end] if start and end else full_seq
    if not domain:
        return {}, domain, 0.0

    def score(offset):
        ok = tot = 0
        mapping = {}
        for key, aa in pocket_aa_of.items():
            _, res_id, _ = key
            i = res_id - start + offset
            tot += 1
            if 0 <= i < len(domain) and domain[i] == aa:
                ok += 1
                mapping[key] = i
            elif 0 <= i < len(domain):
                mapping[key] = i
        return ok / max(tot, 1), mapping

    best_frac, best_map, best_off = -1.0, {}, 0
    for off in range(-40, 41):
        frac, mapping = score(off)
        if frac > best_frac:
            best_frac, best_map, best_off = frac, mapping, off
            if frac >= 0.999:
                break
    return best_map, domain, float(best_frac)


def resolve_full_sequences(
    pocket_rel: str,
    pocket_atoms,
    rec_dir: str = DEFAULT_REC_DIR,
    fill_gap_max: int = 10,
    uniprot_cache: str = DEFAULT_UNIPROT_CACHE,
):
    """Return seqs[chain], residue_to_idx, meta."""
    rec_rel = pocket_to_rec_rel(pocket_rel)
    rec_path = os.path.join(rec_dir, rec_rel) if rec_rel else ""
    pocket_keys, pocket_aa = unique_residues(pocket_atoms)

    if rec_path and os.path.isfile(rec_path):
        rec_atoms = parse_pdb_atoms(rec_path)
        seqs, idx_map = sequences_from_atoms(rec_atoms, fill_gap_max=fill_gap_max)
        n_mapped = n_ok = 0
        for k, aa in pocket_aa.items():
            if k not in idx_map:
                continue
            n_mapped += 1
            j = idx_map[k]
            seq = seqs.get(k[0], "")
            if 0 <= j < len(seq) and seq[j] == aa:
                n_ok += 1
        return seqs, idx_map, {
            "seq_source": "rec",
            "rec_rel": rec_rel,
            "n_pocket_res": len(pocket_aa),
            "n_mapped": n_mapped,
            "n_aa_match": n_ok,
            "match_frac": n_ok / max(len(pocket_aa), 1),
        }

    family = pocket_rel.split("/", 1)[0] if "/" in pocket_rel else ""
    uid, start, end = parse_family_dir(family)
    if uid and start and end:
        full = fetch_uniprot_seq(uid, cache_dir=uniprot_cache)
        idx_map, domain, frac = map_pocket_to_uniprot(pocket_aa, full, start, end)
        chains = []
        for c, _, _ in pocket_keys:
            if c not in chains:
                chains.append(c)
        seqs = {c: domain for c in chains} if chains else {"A": domain}
        return seqs, idx_map, {
            "seq_source": "uniprot",
            "uniprot_id": uid,
            "start": start,
            "end": end,
            "n_pocket_res": len(pocket_aa),
            "n_mapped": len(idx_map),
            "match_frac": frac,
        }

    seqs, idx_map = sequences_from_atoms(pocket_atoms, fill_gap_max=fill_gap_max)
    return seqs, idx_map, {
        "seq_source": "pocket_xpad",
        "n_pocket_res": len(pocket_aa),
        "n_mapped": len(idx_map),
        "match_frac": 1.0,
    }


def atom_seq_indices(pocket_atoms, idx_map, seqs):
    """Per-atom index into that atom's chain sequence; -1 if unmapped / AA mismatch."""
    idx = np.full(len(pocket_atoms), -1, dtype=np.int64)
    n_match = 0
    for i, a in enumerate(pocket_atoms):
        key = (a["chain"], a["res_id"], a["insert"])
        j = idx_map.get(key, -1)
        if j < 0:
            continue
        seq = seqs.get(a["chain"], "")
        if 0 <= j < len(seq) and seq[j] == a["aa"]:
            idx[i] = j
            n_match += 1
    return idx, n_match


def pocket_residue_tables(pocket_atoms, atom_idx, atom_chain):
    """Unique pocket residues in first-atom order.

    Returns
        res_idx: (R,) seq index of each pocket residue
        res_chain: (R,) chain id into chain_seq_keys
        atom_to_res: (N,) atom → local residue 0..R-1
        res_pdb_id: (R,) PDB residue number
    """
    key_to_r = {}
    res_idx = []
    res_chain = []
    res_pdb_id = []
    atom_to_res = []
    for i, a in enumerate(pocket_atoms):
        key = (a["chain"], a["res_id"], a["insert"])
        if key not in key_to_r:
            key_to_r[key] = len(res_idx)
            res_idx.append(int(atom_idx[i]))
            res_chain.append(int(atom_chain[i]))
            res_pdb_id.append(int(a["res_id"]))
        atom_to_res.append(key_to_r[key])
    return (
        torch.tensor(res_idx, dtype=torch.long),
        torch.tensor(res_chain, dtype=torch.long),
        torch.tensor(atom_to_res, dtype=torch.long),
        torch.tensor(res_pdb_id, dtype=torch.long),
    )


def seq_key_of(source: str, chain: str, sequence: str):
    h = hashlib.md5(sequence.encode("ascii")).hexdigest()[:16]
    return f"{source}|{chain}|{len(sequence)}|{h}"


class ESMEncoder:
    def __init__(self, model_name="esm2_t12_35M_UR50D", device="cuda:0"):
        if model_name not in ESM_DIM:
            raise ValueError(f"unknown ESM model {model_name}, choose from {list(ESM_DIM)}")
        self.model_name = model_name
        self.device = device
        self.dim = ESM_DIM[model_name]
        import esm

        fn = getattr(esm.pretrained, model_name)
        self.model, self.alphabet = fn()
        self.model = self.model.eval().to(device)
        self.batch_converter = self.alphabet.get_batch_converter()
        self.repr_layer = self.model.num_layers

    @torch.no_grad()
    def encode(self, sequence: str) -> torch.Tensor:
        if not sequence:
            return torch.zeros(0, self.dim)
        _, _, tokens = self.batch_converter([("x", sequence)])
        tokens = tokens.to(self.device)
        out = self.model(tokens, repr_layers=[self.repr_layer], return_contacts=False)
        # tokens: BOS + residues + EOS
        repr_ = out["representations"][self.repr_layer][0, 1 : 1 + len(sequence)]
        return repr_.detach().cpu().float()


def gather_atom_esm(seq_repr, seqs, atom_idx, pocket_atoms, dim: int):
    """seq_repr: {chain: (L, D)}; atom_idx: (N,) into that chain. Returns (N, D)."""
    n = len(pocket_atoms)
    emb = torch.zeros(n, dim, dtype=torch.float32)
    for i, (a, j) in enumerate(zip(pocket_atoms, atom_idx.tolist())):
        if j < 0:
            continue
        mat = seq_repr.get(a["chain"])
        if mat is None or j >= mat.size(0):
            continue
        emb[i] = mat[j]
    return emb


def index_select_esm(chain_mats, seq_idx, chain_id, dim: int):
    """Index-select residue ESM rows. Works for atoms or pocket residues.

    seq_idx / chain_id: (N,)  →  (N, D)
    """
    if torch.is_tensor(seq_idx):
        seq_idx = seq_idx.long()
    else:
        seq_idx = torch.as_tensor(seq_idx, dtype=torch.long)
    if torch.is_tensor(chain_id):
        chain_id = chain_id.long()
    else:
        chain_id = torch.as_tensor(chain_id, dtype=torch.long)
    n = int(seq_idx.numel())
    emb = torch.zeros(n, dim, dtype=torch.float32)
    for ci, mat in enumerate(chain_mats):
        if mat is None or mat.numel() == 0:
            continue
        if mat.dtype != torch.float32:
            mat = mat.float()
        sel = chain_id == ci
        if not bool(sel.any()):
            continue
        j = seq_idx[sel]
        ok = (j >= 0) & (j < mat.size(0))
        if not bool(ok.any()):
            continue
        rows = torch.nonzero(sel, as_tuple=False).view(-1)[ok]
        emb[rows] = mat[j[ok]]
    return emb


def broadcast_seq_to_atoms(chain_mats, atom_idx, atom_chain, dim: int):
    """Broadcast per-residue ESM rows onto pocket atoms. Returns (N_atoms, D)."""
    return index_select_esm(chain_mats, atom_idx, atom_chain, dim)


def peek_esm_dim(cache_path: str) -> int:
    if not cache_path or not os.path.isfile(cache_path):
        return 0
    obj = torch.load(cache_path, map_location="cpu")
    return int(obj.get("dim", 0))


class ESMPocketCache:
    """Compact cache: unique full-chain ESM + pocket index tables.

    seq_repr[seq_key] : (L, D)   full chain
    pockets[fn]:
        atom_idx, atom_chain     → atom-level (N_atoms, D)
        res_idx, res_chain       → residue-level (n_pocket_res, D)
        atom_to_res              → atom → local pocket residue
    """

    def __init__(self, path_or_obj):
        if isinstance(path_or_obj, str):
            obj = torch.load(path_or_obj, map_location="cpu")
        else:
            obj = path_or_obj
        self.obj = obj
        self.dim = int(obj["dim"])
        self.seq_repr = obj.get("seq_repr", {})
        self.pockets = obj.get("pockets", {})
        self.atom_emb_table = obj.get("atom_emb", {})

    def _chain_mats(self, rec):
        return [self.seq_repr.get(k) for k in rec.get("chain_seq_keys", [])]

    def atom_emb(self, fn):
        """(N_atoms, D): residue ESM broadcast to every pocket atom."""
        if fn in self.atom_emb_table:
            emb = self.atom_emb_table[fn]
            return emb.float() if torch.is_tensor(emb) else emb
        rec = self.pockets.get(fn)
        if rec is None:
            return None
        return index_select_esm(self._chain_mats(rec), rec["atom_idx"], rec["atom_chain"], self.dim)

    def res_emb(self, fn):
        """(n_pocket_res, D): one ESM row per unique pocket residue."""
        rec = self.pockets.get(fn)
        if rec is None or "res_idx" not in rec:
            return None
        return index_select_esm(self._chain_mats(rec), rec["res_idx"], rec["res_chain"], self.dim)


class AttachESMPocket:
    """Atom-level path: broadcast residue ESM onto protein atoms.

    Also attaches residue-level rows for later residue alignment:
      protein_esm            (N_atoms, D)
      protein_esm_res        (R, D)
      protein_atom_to_pocket_res  (N_atoms,) local residue id 0..R-1
    """

    def __init__(self, cache_path: str, pocket_root: str = ""):
        self.cache_path = cache_path
        self.pocket_root = pocket_root
        self.cache = ESMPocketCache(cache_path)
        self.dim = self.cache.dim

    def __call__(self, data: ProteinLigandData):
        n = int(data.protein_element.size(0))
        feat = data.protein_atom_feature
        if feat.size(-1) < self.dim:
            feat = torch.cat([feat, feat.new_zeros(n, self.dim)], dim=-1)
        fn = getattr(data, "protein_filename", None)
        rec = self.cache.pockets.get(fn) if fn is not None else None
        emb = self.cache.atom_emb(fn)
        if emb is None or int(emb.size(0)) != n:
            emb = feat.new_zeros(n, self.dim)
        else:
            emb = emb.to(device=feat.device, dtype=feat.dtype)
        feat = feat.clone()
        feat[:, -self.dim :] = emb
        data.protein_atom_feature = feat
        data.protein_esm = emb
        res_emb = self.cache.res_emb(fn) if rec is not None else None
        if res_emb is None:
            data.protein_esm_res = feat.new_zeros(0, self.dim)
            data.protein_atom_to_pocket_res = feat.new_zeros(n, dtype=torch.long)
        else:
            data.protein_esm_res = res_emb.to(device=feat.device, dtype=feat.dtype)
            atom_to_res = rec.get("atom_to_res")
            if atom_to_res is None or int(atom_to_res.numel()) != n:
                data.protein_atom_to_pocket_res = feat.new_zeros(n, dtype=torch.long)
            else:
                data.protein_atom_to_pocket_res = atom_to_res.long().to(feat.device)
        return data
