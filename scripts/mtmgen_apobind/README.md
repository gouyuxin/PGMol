# MTMGen 风格 APObind 过滤

MTMGen 论文对 APObind 只描述了过滤步骤，**没有公开具体阈值**。这里给一套可复现、可改阈值的脚本，默认值来自：

| 项目 | 默认 | 依据 |
|------|------|------|
| sequence identity | ≥ 0.80 | APObind 原文 |
| sequence coverage | ≥ 0.80 | APObind 原文 |
| backbone CA RMSD | ≤ 15 Å | APObind 原文 |
| TM-score | ≥ 0.50 | 常见 apo–holo 实践 |
| apo resolution | ≤ 3.0 Å | 常见晶体结构过滤 |
| ligand MW | ≤ 1000 | APObind 原文 |
| vs CrossDocked PDB 重叠 | 剔除 | MTMGen |
| vs CrossDocked ligand Tanimoto | ≥ 0.50 剔除 | MTMGen（阈值自设） |

> 这些不是官方复现保证，只是尽量贴近论文文字描述。若要更严，可把 `--min-tm-score 0.9`、`--max-apo-resolution 2.5`、`--max-ligand-tanimoto 0.4` 等调严。

## 1. 从 MTMGen.zip 抽出 CrossDocked PDB 列表

```bash
conda activate paflow
cd /home/gouyuxin/PAFlow_bond10_12

python scripts/mtmgen_apobind/extract_crossdocked_refs.py \
  --mtmgen-zip ./MTMGen.zip \
  --inner-csv MTMGen/PART/data.filtered.csv \
  --out-dir ./scripts/mtmgen_apobind/refs_part
```

`ALL` 版把 `--inner-csv` 改成 `MTMGen/ALL/data.filtered.csv`。

## 2. 准备 APObind 配对表

最少需要 apo/holo PDB id；建议再给结构路径和配体路径。可参考：

`scripts/mtmgen_apobind/example_apobind_pairs.csv`

列名别名见 `filter_apobind_mtmgen.py` 顶部注释。

## 3. 跑过滤

若 CSV 里已有 identity / coverage / TM / resolution / RMSD：

```bash
python scripts/mtmgen_apobind/filter_apobind_mtmgen.py \
  --apobind-csv /path/to/apobind_pairs.csv \
  --mtmgen-zip ./MTMGen.zip \
  --mtmgen-zip-csv MTMGen/PART/data.filtered.csv \
  --crossdocked-smiles-list /path/to/crossdocked_train_ligands.smi \
  --out-dir ./scripts/mtmgen_apobind/out_apobind_filter
```

若需要脚本现场算结构指标（需要 `apo_pdb_path` / `holo_pdb_path`）：

```bash
python scripts/mtmgen_apobind/filter_apobind_mtmgen.py \
  --apobind-csv /path/to/apobind_pairs.csv \
  --mtmgen-zip ./MTMGen.zip \
  --compute-missing-metrics \
  --tmalign-bin TMalign \
  --require-metrics \
  --out-dir ./scripts/mtmgen_apobind/out_apobind_filter
```

输出：

- `apobind_kept.csv`
- `apobind_rejected.csv`
- `filter_summary.csv`
- `crossdocked_pdb_ids.csv`

## 4. 对保留样本抽 10Å pocket

```bash
python scripts/mtmgen_apobind/extract_pocket10_apobind.py \
  --kept-csv ./scripts/mtmgen_apobind/out_apobind_filter/apobind_kept.csv \
  --out-dir ./scripts/mtmgen_apobind/out_apobind_pockets \
  --radius 10.0
```

每个 `pair_id/` 下会写 `apo_pocket10.pdb`、`holo_pocket10.pdb`（有路径时）和 `meta.csv`。

## 配体泄漏检查说明

MTMGen.zip 里只有 ligand **相对路径**，没有实际 sdf 文件。要做 Morgan Tanimoto 泄漏过滤，需要你自己提供：

- `--crossdocked-smiles-list`：CrossDocked 训练配体 SMILES，或
- `--crossdocked-ligand-list`：本地 ligand 文件路径列表

如果两者都不给，脚本仍会做 PDB id 重叠剔除，但跳过配体相似度过滤。
