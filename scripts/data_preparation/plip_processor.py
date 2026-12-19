"""
用 PLIP 从 pocket PDB + ligand SDF 抽取蛋白–配体原子对。

对齐 PAFlow 训练数据的下标：
  ligand  : utils.data.parse_sdf_file（RemoveHs 后的 SDF 原子序）
  protein : utils.data.PDBProtein（ATOM 记录顺序）

DeepICL 只把相互作用标到口袋原子上；这里额外抽出 (ligand_idx, protein_idx)，
供 contact 头做二分类：候选 pair 落在该集合中则为 1，否则为 0。

依赖：plip（pip install plip）。默认用 RDKit 拼复合物，不强制 obabel。
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import traceback

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

from utils.data import PDBProtein, parse_sdf_file

INTERACTION_TYPES = (
    "hbond",
    "hydrophobic",
    "saltbridge",
    "pistack",
    "pication",
    "halogen",
    "waterbridge",
    "metal",
)
TYPE_TO_ID = {name: i for i, name in enumerate(INTERACTION_TYPES)}

_STD_AA = set(PDBProtein.AA_NAME_SYM.keys()) | {"HOH", "WAT", "DOD"}


def _as_idx_list(value):
    if value is None:
        return []
    if np.isscalar(value):
        return [int(value)]
    return [int(v) for v in list(value)]


def _rewrite_pdb_atom_line(line, serial, resname="LIG", chain="A", resseq=1):
    """把 ATOM/HETATM 改成指定残基名，并重编号。"""
    if len(line) < 54:
        line = line.ljust(54)
    record = "ATOM  "
    name = line[12:16]
    x, y, z = line[30:38], line[38:46], line[46:54]
    occ = line[54:60] if len(line) >= 60 else "  1.00"
    temp = line[60:66] if len(line) >= 66 else "  0.00"
    elem = line[76:78] if len(line) >= 78 else name.strip()[:1].rjust(2)
    return (
        f"{record}{serial:5d} {name} {resname:>3s} {chain}{resseq:4d}    "
        f"{x}{y}{z}{occ}{temp}          {elem:>2s}"
    )


def _is_hydrogen_pdb_line(line):
    elem = line[76:78].strip().upper() if len(line) >= 78 else ""
    name = line[12:16].strip().upper()
    if elem == "H":
        return True
    return name.startswith("H") and elem in ("", "H")


def nearest_index(xyz, ref_xyz, thr):
    if ref_xyz.shape[0] == 0:
        return None, np.inf
    d2 = ((ref_xyz - xyz.reshape(1, 3)) ** 2).sum(axis=-1)
    j = int(np.argmin(d2))
    dist = float(np.sqrt(d2[j]))
    if dist > thr:
        return None, dist
    return j, dist


class PlipPairProcessor:
    """对单个 (pocket PDB, ligand SDF) 跑 PLIP，返回数据集原子下标上的正样本对。"""

    def __init__(
        self,
        tmp_dir="./tmp_plip",
        match_thr=0.5,
        join_backend="rdkit",
        ring_pair_mode="cartesian",
        skip_hydrogens=True,
        all_types=False,
    ):
        self.tmp_dir = tmp_dir
        os.makedirs(self.tmp_dir, exist_ok=True)
        self.match_thr = float(match_thr)
        if join_backend not in ("rdkit", "obabel"):
            raise ValueError("join_backend must be 'rdkit' or 'obabel'")
        self.join_backend = join_backend
        if ring_pair_mode not in ("cartesian", "closest"):
            raise ValueError("ring_pair_mode must be 'cartesian' or 'closest'")
        self.ring_pair_mode = ring_pair_mode
        self.skip_hydrogens = bool(skip_hydrogens)
        # 训练抽正样本时同一原子对只留先出现的类型。闭环要把每种类型都标出来。
        self.all_types = bool(all_types)

    def process(self, ligand_fn, pocket_fn):
        """
        Returns
        -------
        dict or None
            plip_ligand_index, plip_protein_index : int64 [N]
            plip_type : int64 [N]  （INTERACTION_TYPES 的编号；二分类时全部当作 1）
        """
        try:
            from plip.structure.preparation import PDBComplex
        except ImportError as exc:
            raise ImportError(
                "未安装 plip。请先: pip install plip"
            ) from exc

        ligand_dict = parse_sdf_file(ligand_fn)
        pocket_dict = PDBProtein(pocket_fn).to_dict_atom()
        ligand_pos = np.asarray(ligand_dict["pos"], dtype=np.float64)
        protein_pos = np.asarray(pocket_dict["pos"], dtype=np.float64)
        if ligand_pos.shape[0] == 0 or protein_pos.shape[0] == 0:
            return None

        fd, complex_fn = tempfile.mkstemp(
            suffix=".pdb", prefix="plip_com_", dir=self.tmp_dir
        )
        os.close(fd)
        try:
            self._join_complex(ligand_fn, pocket_fn, complex_fn)
            serial_xyz, serial_meta = self._pdb_tables(complex_fn)
            orig_pairs = self._plip_orig_pairs(complex_fn, PDBComplex, serial_xyz)
            mapped = self._map_orig_pairs(
                orig_pairs, serial_xyz, ligand_pos, protein_pos, serial_meta
            )
            return mapped
        finally:
            if os.path.exists(complex_fn):
                os.unlink(complex_fn)

    def _join_complex(self, ligand_fn, pocket_fn, complex_fn):
        if self.join_backend == "obabel":
            self._join_complex_obabel(ligand_fn, pocket_fn, complex_fn)
        else:
            self._join_complex_rdkit(ligand_fn, pocket_fn, complex_fn)

    def _join_complex_obabel(self, ligand_fn, pocket_fn, complex_fn):
        """与 DeepICL 相同：obabel -j -d，再把配体残基改成 LIG。"""
        cmd = f"obabel {ligand_fn} {pocket_fn} -O {complex_fn} -j -d 2>/dev/null"
        ret = subprocess.call(cmd, shell=True)
        if ret != 0 or not os.path.exists(complex_fn):
            raise RuntimeError(f"obabel join failed: {ligand_fn}")
        mol = Chem.MolFromMolFile(ligand_fn, sanitize=False, removeHs=False)
        if mol is None:
            raise RuntimeError(f"cannot read ligand: {ligand_fn}")
        mol = Chem.RemoveHs(mol)
        n_lig = mol.GetNumAtoms()
        with open(complex_fn, "r") as f:
            lines = f.readlines()
        new_lines = []
        atom_i = 0
        for line in lines:
            if line.startswith(("ATOM", "HETATM")):
                if atom_i < n_lig:
                    line = line[:17] + "LIG" + line[20:25] + "1 " + line[27:]
                atom_i += 1
            new_lines.append(line)
        with open(complex_fn, "w") as f:
            f.writelines(new_lines)

    def _join_complex_rdkit(self, ligand_fn, pocket_fn, complex_fn):
        mol = Chem.MolFromMolFile(ligand_fn, sanitize=False, removeHs=False)
        if mol is None:
            raise RuntimeError(f"cannot read ligand: {ligand_fn}")
        Chem.SanitizeMol(mol)
        mol = Chem.RemoveHs(mol)
        lig_pdb = Chem.MolToPDBBlock(mol)

        serial = 1
        out = ["HEADER    PLCOMPLEX"]
        for line in lig_pdb.splitlines():
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if self.skip_hydrogens and _is_hydrogen_pdb_line(line):
                continue
            out.append(_rewrite_pdb_atom_line(line, serial, resname="LIG", chain="A", resseq=1))
            serial += 1

        with open(pocket_fn, "r") as f:
            for line in f:
                if line.startswith("ATOM"):
                    keep_line = True
                elif self.all_types and line.startswith("HETATM"):
                    # 水桥和金属配位的水、金属离子写在 HETATM 里。
                    keep_line = True
                else:
                    keep_line = False
                if not keep_line:
                    continue
                if self.skip_hydrogens and _is_hydrogen_pdb_line(line):
                    continue
                rec = line.rstrip("\n")
                if len(rec) < 54:
                    rec = rec.ljust(54)
                rec = rec[:6] + f"{serial:5d}" + rec[11:]
                out.append(rec)
                serial += 1
        out.append("END")
        with open(complex_fn, "w") as f:
            f.write("\n".join(out) + "\n")

    @staticmethod
    def _pdb_tables(pdb_fn):
        xyz = {}
        meta = {}
        with open(pdb_fn, "r") as f:
            for line in f:
                if not line.startswith(("ATOM", "HETATM")):
                    continue
                serial = int(line[6:11])
                xyz[serial] = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=np.float64,
                )
                chain = line[21:22].strip() or "_"
                resname = line[17:20].strip()
                resseq = line[22:26].strip()
                meta[serial] = {
                    "res": f"{chain}:{resname}{resseq}",
                    "atom": line[12:16].strip(),
                }
        return xyz, meta

    @staticmethod
    def _pdb_serial_to_xyz(pdb_fn):
        xyz, _meta = PlipPairProcessor._pdb_tables(pdb_fn)
        return xyz

    def _plip_orig_pairs(self, complex_fn, PDBComplex, serial_xyz):
        my_mol = PDBComplex()
        my_mol.load_pdb(complex_fn)
        bsid = self._select_ligand_bsid(my_mol)
        if bsid is None:
            raise RuntimeError("PLIP found no ligand (expected residue LIG)")
        my_mol.analyze()
        inter = my_mol.interaction_sets[bsid]
        return self._collect_orig_pairs(inter, serial_xyz)

    @staticmethod
    def _select_ligand_bsid(my_mol):
        def key(lig):
            return ":".join([lig.hetid, lig.chain, str(lig.position)])

        ligs = [x for x in my_mol.ligands if x.hetid == "LIG"]
        if ligs:
            return key(ligs[0])
        ligs = [x for x in my_mol.ligands if x.hetid not in _STD_AA]
        if ligs:
            return key(ligs[0])
        return None

    def _collect_orig_pairs(self, inter, serial_xyz):
        pairs = []

        for hbond in list(getattr(inter, "hbonds_pdon", [])) + list(
            getattr(inter, "hbonds_ldon", [])
        ):
            pairs.append((int(hbond.d_orig_idx), int(hbond.a_orig_idx), "hbond"))

        for hyd in getattr(inter, "hydrophobic_contacts", []):
            pairs.append((int(hyd.ligatom_orig_idx), int(hyd.bsatom_orig_idx), "hydrophobic"))

        for sb in list(getattr(inter, "saltbridge_pneg", [])) + list(
            getattr(inter, "saltbridge_lneg", [])
        ):
            pos_ids = _as_idx_list(getattr(sb.positive, "atoms_orig_idx", []))
            neg_ids = _as_idx_list(getattr(sb.negative, "atoms_orig_idx", []))
            pairs.extend(self._group_pairs(pos_ids, neg_ids, "saltbridge", serial_xyz))

        for pi in getattr(inter, "pistacking", []):
            lig_ids = _as_idx_list(getattr(pi.ligandring, "atoms_orig_idx", []))
            prot_ids = _as_idx_list(getattr(pi.proteinring, "atoms_orig_idx", []))
            pairs.extend(self._group_pairs(lig_ids, prot_ids, "pistack", serial_xyz))

        for pc in list(getattr(inter, "pication_paro", [])) + list(
            getattr(inter, "pication_laro", [])
        ):
            ring_ids = _as_idx_list(getattr(pc.ring, "atoms_orig_idx", []))
            charge_ids = _as_idx_list(getattr(pc.charge, "atoms_orig_idx", []))
            pairs.extend(self._group_pairs(ring_ids, charge_ids, "pication", serial_xyz))

        for hal in getattr(inter, "halogen_bonds", []):
            pairs.append((int(hal.don_orig_idx), int(hal.acc_orig_idx), "halogen"))

        if self.all_types:
            for bridge in getattr(inter, "water_bridges", []):
                pairs.append((int(bridge.d_orig_idx), int(bridge.a_orig_idx), "waterbridge"))
            for metal in getattr(inter, "metal_complexes", []):
                if str(getattr(metal, "location", "")) not in ("ligand", "protein"):
                    continue
                pairs.append((int(metal.metal_orig_idx), int(metal.target_orig_idx), "metal"))

        return pairs

    def _group_pairs(self, ids_a, ids_b, itype, serial_xyz):
        if not ids_a or not ids_b:
            return []
        if self.ring_pair_mode == "closest" and serial_xyz is not None:
            best, best_d = None, np.inf
            for a in ids_a:
                if a not in serial_xyz:
                    continue
                for b in ids_b:
                    if b not in serial_xyz:
                        continue
                    d = float(np.linalg.norm(serial_xyz[a] - serial_xyz[b]))
                    if d < best_d:
                        best, best_d = (a, b, itype), d
            return [best] if best is not None else []
        out = []
        for a in ids_a:
            for b in ids_b:
                if a == b:
                    continue
                out.append((a, b, itype))
        return out

    def _map_orig_pairs(self, orig_pairs, serial_xyz, ligand_pos, protein_pos, serial_meta=None):
        lig_idx, prot_idx, types = [], [], []
        res_names, atom_names = [], []
        n_unmapped = 0
        seen = set()
        thr = self.match_thr
        serial_meta = serial_meta or {}

        for a, b, itype in orig_pairs:
            if a not in serial_xyz or b not in serial_xyz:
                n_unmapped += 1
                continue
            side_a = self._assign_side(serial_xyz[a], ligand_pos, protein_pos, thr)
            side_b = self._assign_side(serial_xyz[b], ligand_pos, protein_pos, thr)
            placed = self._place_pair(a, b, side_a, side_b, serial_meta)
            if placed is None:
                n_unmapped += 1
                continue
            i, j, res_name, atom_name = placed
            # 默认同一原子对只留先收集到的类型。all_types 时氢键和疏水可以同时留下。
            key = (i, j, itype, res_name, atom_name) if self.all_types else (i, j)
            if key in seen:
                continue
            seen.add(key)
            lig_idx.append(i)
            prot_idx.append(j)
            types.append(TYPE_TO_ID[itype])
            res_names.append(res_name)
            atom_names.append(atom_name)

        return {
            "plip_ligand_index": np.asarray(lig_idx, dtype=np.int64),
            "plip_protein_index": np.asarray(prot_idx, dtype=np.int64),
            "plip_type": np.asarray(types, dtype=np.int64),
            "plip_res": res_names,
            "plip_atom": atom_names,
            "n_ligand": int(ligand_pos.shape[0]),
            "n_protein": int(protein_pos.shape[0]),
            "n_unmapped": int(n_unmapped),
            "n_raw_plip": int(len(orig_pairs)),
        }

    def _place_pair(self, serial_a, serial_b, side_a, side_b, serial_meta):
        """返回 (配体下标, 蛋白下标, 残基名, 原子名)。蛋白下标为 -1 时用残基名。"""
        if side_a is not None and side_b is not None and side_a[0] != side_b[0]:
            if side_a[0] == "ligand":
                return side_a[1], side_b[1], "", ""
            return side_b[1], side_a[1], "", ""
        if not self.all_types:
            return None
        # 金属离子不在口袋 ATOM 表里，配体原子对上了、金属对不上。
        if side_a is not None and side_a[0] == "ligand" and side_b is None:
            meta = serial_meta.get(serial_b) or {}
            if not meta:
                return None
            return side_a[1], -1, meta.get("res", ""), meta.get("atom", "")
        if side_b is not None and side_b[0] == "ligand" and side_a is None:
            meta = serial_meta.get(serial_a) or {}
            if not meta:
                return None
            return side_b[1], -1, meta.get("res", ""), meta.get("atom", "")
        return None

    @staticmethod
    def _assign_side(xyz, ligand_pos, protein_pos, thr):
        jl, dl = nearest_index(xyz, ligand_pos, thr)
        jp, dp = nearest_index(xyz, protein_pos, thr)
        if jl is None and jp is None:
            return None
        if jl is not None and (jp is None or dl <= dp):
            return ("ligand", jl)
        if jp is not None:
            return ("protein", jp)
        return None


def process_pair(ligand_path, pocket_path, **kwargs):
    """给多进程用的薄封装。失败返回带 error 的 dict。"""
    processor = PlipPairProcessor(**kwargs)
    try:
        out = processor.process(ligand_path, pocket_path)
        if out is None:
            return {"ok": False, "error": "empty molecule"}
        out["ok"] = True
        out["error"] = ""
        return out
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{exc}\n{traceback.format_exc()}",
            "plip_ligand_index": np.zeros((0,), dtype=np.int64),
            "plip_protein_index": np.zeros((0,), dtype=np.int64),
            "plip_type": np.zeros((0,), dtype=np.int64),
        }
