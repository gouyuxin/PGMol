# MolGenBench 口袋 LMDB

把 MolGenBench 的 de novo 口袋写成 guide_bond4 能读的 LMDB。字段对齐 CrossDocked 的 `crossdocked_v1.1_rmsd1.0_pocket10_bond_processed_final.lmdb`，包含 `protein_atom_to_residue`。

环境：`conda activate paflow`，在 `/home/gouyuxin/PAFlow_bond9` 下执行。

## 1. 下载

Zenodo Version 4：<https://zenodo.org/records/20233505>  
压缩包 `MolGenBench_Version4.zip`，5381684964 字节（约 5.01 GiB）。

```bash
python scripts/data_preparation/download_molgenbench.py
```

落到 `data/MolGenBench_Version4.zip`。中断后同一条命令会从断点续传。大小对不上会直接退出，再跑一次即可。

## 2. 解压

```bash
python scripts/data_preparation/download_molgenbench.py --unzip
```

解到 `data/MolGenBench_Version4`。压缩包已经下完时，这条命令会跳过下载，只解压。

## 3. 建 LMDB

脚本扫描 `<UniProt>/<UniProt>_pocket10.pdb` 和同目录的 `<UniProt>_lig.sdf`。

```bash
python scripts/data_preparation/build_molgenbench_lmdb.py \
  --src /home/gouyuxin/PAFlow_bond9/data/MolGenBench_Version4
```

产出：

| 文件 | 内容 |
|------|------|
| `data/molgenbench/` | 每个靶点一份口袋 PDB 和参考配体 SDF，以及 `index.pkl` |
| `data/molgenbench_processed_final.lmdb` | 口袋图。下标 `0, 1, ...` 与 `index.pkl` 顺序一致 |
| `data/molgenbench_split.pt` | `test` 为成功写入的下标，`train` / `val` 为空 |

`index.pkl` 按 UniProt ID 排序。解析失败的靶点会跳过，不会占下标。

`--raw_dir` 默认是 `data/molgenbench`。重建前会清空这个目录，里面不要放别的文件。

## 本地样例

完整压缩包还没下时，仓库里的 TestSamples 只有两个靶点：`O14757`（下标 0）、`Q92769`（下标 1）。已用它们建过一版 LMDB。要重做：

```bash
python scripts/data_preparation/build_molgenbench_lmdb.py \
  --src /home/gouyuxin/MolGenBench/TestSamples
```

## 采样时怎么指到这份数据

`sample_flow_VP_guide_bond_lj_safe.py` 读的是 checkpoint 里的 `data.path` 和 `data.split`，不会自动用上面的 LMDB。采样前把 checkpoint 配置里的这两项改成：

```yaml
data:
  name: pl
  path: /home/gouyuxin/PAFlow_bond9/data/molgenbench
  split: /home/gouyuxin/PAFlow_bond9/data/molgenbench_split.pt
```

`path` 是含 `index.pkl` 的目录。LMDB 必须在它的上一级，文件名是 `molgenbench_processed_final.lmdb`。原子数用 `sample_num_atoms: prior`。`predict` 会去查 CrossDocked 的 `atom_num_dataset.pkl`，MolGenBench 的配体不在里面。
