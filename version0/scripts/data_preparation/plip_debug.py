"""打印 extract_plip_pairs.py 写出的 pkl 摘要。

用法：
  python scripts/data_preparation/plip_debug.py /path/to/plip_pairs.pkl
"""

from __future__ import annotations

import pickle
import sys
from collections import Counter


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/plip_debug.pkl"
    with open(path, "rb") as f:
        data = pickle.load(f)

    print("file:", path)
    print("n_ok:", data.get("n_ok"), "n_fail:", data.get("n_fail"))
    print("ring_pair_mode:", data.get("ring_pair_mode"))
    names = data.get("interaction_types", ())
    pairs = data.get("pairs", data)
    n_show = 0
    for lig_fn, rec in pairs.items():
        if n_show >= 8:
            break
        lig = rec.get("plip_ligand_index", [])
        print(lig_fn, rec.get("ok"), "n_pairs=", len(lig))
        types = rec.get("plip_type", [])
        if names and len(types):
            print("  types:", Counter(names[int(t)] for t in types))
        for i, j, t in zip(
            rec.get("plip_ligand_index", [])[:5],
            rec.get("plip_protein_index", [])[:5],
            rec.get("plip_type", [])[:5],
        ):
            tname = names[int(t)] if names else str(t)
            print(f"  lig {int(i)}  prot {int(j)}  {tname}")
        n_show += 1


if __name__ == "__main__":
    main()
