# PAFlow × Apo2Mol（bond10_12）

训练只做一次（**holo**），设置 1 / 2 共用同一主模型 ckpt，采样时再切口袋：

| 设置 | 训练 | 采样口袋 | 对接蛋白 |
|------|------|----------|----------|
| **1 apo** | holo | `receptor_apo_pocket10.pdb` | 同上 |
| **2 holo** | holo | `receptor_holo_pocket10.pdb` | 同上 |

官方 test：**478** 口袋，索引 `0–477`。  
PAFlow 仍是「固定口袋 → 生成配体」，不会联合生成精修口袋。

环境：

```bash
conda activate paflow
cd /home/gouyuxin/PAFlow_bond10_12
```

指定 GPU：命令前加 `CUDA_VISIBLE_DEVICES=0`。

当前用过的 ckpt（可换成 `best.pt` / 其它 iter）：

```text
主模型:
/home/gouyuxin/PAFlow_bond10_12/logs_paflow/training_holo_guide_bond_2026_11_25__20_58_09_apo2mol_holo_guide_bond/checkpoints/183400.pt

VoteNet:
/home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_11_22__17_50_34_apo2mol_site_votenet/checkpoints/best.pt
```

ESP 必须用 Apo2Mol 网格，**不要**用 CrossDocked 那份：

```text
/home/gouyuxin/Apo2Mol/esp_grids_apo2mol
```

---

## 0. 数据

LMDB / split 已就绪（软链到 `PAFlow_bond4`，训练 yaml 里 ProLIF / Vina sidecar 指向 `PAFlow_bond10_10`）：

| 集合 | 条数 | 用途 |
|------|------|------|
| train | 22922（过滤单原子后） | 训练（holo）；`use_valid_as_test: true` |
| valid | 1070 | 训练时验证 |
| test | 478 | 采样 / 评测（必须 `use_valid_as_test: false`） |

- 口袋 pdb 根目录：`/home/gouyuxin/Apo2Mol/apo2mol_dataset/data_folder`
- LMDB：`/home/gouyuxin/PAFlow_bond10_10/apo2mol_settings/data/apo2mol_paflow_v1.lmdb`（本目录 `data/` 也有同内容软链）
- split：`apo2mol_settings/data/split_druglike_paflow.pt`

若要从官方 index 重建 LMDB：

```bash
conda activate paflow
cd /home/gouyuxin/PAFlow_bond10_10
python ./apo2mol_settings/prepare_data.py --force
```

---

## 1. ESP 预处理（VoteNet / 采样定心）

口袋列表在 `apo2mol_settings/data/`。train+valid holo 约 2.4 万个 npz，test apo/holo 各 478。

```bash
conda activate paflow
cd /home/gouyuxin/PAFlow_bond10_12

# 训练用：train+valid holo
python scripts/preprocess_pocket_esp.py \
  --pocket_list ./apo2mol_settings/data/apo2mol_trainval_holo_pockets.txt \
  --data_root /home/gouyuxin/Apo2Mol/apo2mol_dataset/data_folder \
  --out_dir /home/gouyuxin/Apo2Mol/esp_grids_apo2mol \
  --num_workers 4

# 评测 / 采样用：test holo（缺的再补）
python scripts/preprocess_pocket_esp.py \
  --pocket_list ./apo2mol_settings/data/apo2mol_test_holo_pockets.txt \
  --data_root /home/gouyuxin/Apo2Mol/apo2mol_dataset/data_folder \
  --out_dir /home/gouyuxin/Apo2Mol/esp_grids_apo2mol \
  --num_workers 4
```

等 holo trainval 完成后再开 VoteNet，也可以一条龙：

```bash
bash ./apo2mol_settings/scripts/run_esp_trainval_then_site_train.sh
```

test 里 `8t8q`（索引 **351**）缺网格时，该口袋会降级（不定侧 / 无 ESP tie-break）。

---

## 2. 训练 VoteNet（Apo2Mol holo）

需要 ESP 目录里 holo npz 足够多（脚本默认 ≥ 23000）。

```bash
conda activate paflow
cd /home/gouyuxin/PAFlow_bond10_12

CUDA_VISIBLE_DEVICES=0 bash ./apo2mol_settings/scripts/train_site_votenet_holo.sh
```

等价：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_site_votenet_ddp.py \
  --config ./apo2mol_settings/configs/training_site_votenet_holo.yml \
  --tag apo2mol_site_votenet
```

产出：`logs_paflow/training_site_votenet_*_apo2mol_site_votenet/checkpoints/best.pt`。

---

## 3. 训练主模型（holo，设置 1/2 共用）

config：`apo2mol_settings/configs/training_holo_guide_bond.yml`  
`pocket_mode: holo`，`use_valid_as_test: true`（验证走 Apo2Mol valid）。`--model_variant` 必须是 `guide_bond`。

```bash
conda activate paflow
cd /home/gouyuxin/PAFlow_bond10_12

CUDA_VISIBLE_DEVICES=0 bash ./apo2mol_settings/scripts/train_holo.sh
```

等价：

```bash
CUDA_VISIBLE_DEVICES=0 python ./scripts/train_vpflow_guide_ba_ddp.py \
  --config ./apo2mol_settings/configs/training_holo_guide_bond.yml \
  --model_variant guide_bond \
  --tag apo2mol_holo_guide_bond
```

续训：

```bash
CUDA_VISIBLE_DEVICES=0 python ./scripts/train_vpflow_guide_ba_ddp.py \
  --config ./apo2mol_settings/configs/training_holo_guide_bond.yml \
  --model_variant guide_bond \
  --tag apo2mol_holo_guide_bond \
  --resume ./logs_paflow/<这次 run>/checkpoints/latest.pt
```

产出：`logs_paflow/training_holo_guide_bond_*_apo2mol_holo_guide_bond/checkpoints/`。

---

## 4. 采样（ModePAFlow，官方 test）

入口：`apo2mol_settings/scripts/sample_mode_paflow.py`  
底层：`scripts/run_sample_guide_bond_site_prox_mode.py`。  
yaml：`configs/sampling_guide_bond_site_prox_risk_n20.yml`（每口袋 **20** 分子，`sample_num_atoms: ref`）。  
脚本会强制 `use_valid_as_test=False`，否则会采到 valid 而不是官方 test。

T0：`guide_budget=0.35`，`bond_budget=0.15`，`hotspot_k=3`，QRG 最后 4 步，PV 4/4。T2/T3 后优化关。

先跑通一个口袋：

```bash
conda activate paflow
cd /home/gouyuxin/PAFlow_bond10_12

CUDA_VISIBLE_DEVICES=0 python ./apo2mol_settings/scripts/sample_mode_paflow.py \
  --pocket_mode holo \
  --start 0 --end 0 \
  --result_path ./results/mode_paflow_apo2mol_holo_183400_n20
```

### 设置 2（holo，全量 0–477）

```bash
CUDA_VISIBLE_DEVICES=0 python ./apo2mol_settings/scripts/sample_mode_paflow.py \
  --pocket_mode holo \
  --start 0 --end 477 \
  --main_ckpt /home/gouyuxin/PAFlow_bond10_12/logs_paflow/training_holo_guide_bond_2026_11_25__20_58_09_apo2mol_holo_guide_bond/checkpoints/183400.pt \
  --site_ckpt /home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_11_22__17_50_34_apo2mol_site_votenet/checkpoints/best.pt \
  --esp_dir /home/gouyuxin/Apo2Mol/esp_grids_apo2mol \
  --result_path ./results/mode_paflow_apo2mol_holo_183400_n20
```

### 设置 1（apo，全量 0–477）

```bash
CUDA_VISIBLE_DEVICES=0 python ./apo2mol_settings/scripts/sample_mode_paflow.py \
  --pocket_mode apo \
  --start 0 --end 477 \
  --main_ckpt /home/gouyuxin/PAFlow_bond10_12/logs_paflow/training_holo_guide_bond_2026_11_25__20_58_09_apo2mol_holo_guide_bond/checkpoints/183400.pt \
  --site_ckpt /home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_11_22__17_50_34_apo2mol_site_votenet/checkpoints/best.pt \
  --esp_dir /home/gouyuxin/Apo2Mol/esp_grids_apo2mol \
  --result_path ./results/mode_paflow_apo2mol_apo_183400_n20
```

日志：`$result_path/stdout.log`（若自行重定向）。结果：`result_*.pt`、`sdf_*/`。

---

## 5. 评测

`--protein_root` 必须是 Apo2Mol 数据根目录。对接蛋白按设置选 `receptor_{apo,holo}_pocket10.pdb`。  
Apo2Mol **没有** CrossDocked 那种现成可用的 `.pdbqt`；数据目录里偶发的 `.pqr` 不能直接喂 AutoDockTools。评测在 tmp 里用 pdb2pqr 现算。

环境里的 `python3` 必须是 paflow（`prepare_receptor4.py` 需要 MolKit）：

```bash
export PATH="/home/gouyuxin/anaconda3/envs/paflow/bin:$PATH"
```

### 5.1 Vina / QED / SA（推荐：bond1 已测通的串行脚本）

在 `DMDiff_PhoreGen` 跑。会按 `protein_filename` / `pocket_type` 选 apo 或 holo pocket pdb。日志里应出现 `protein=.../receptor_holo_pocket10.pdb`（或 apo）。

```bash
conda activate paflow
cd /home/gouyuxin/DMDiff_PhoreGen
export PATH="/home/gouyuxin/anaconda3/envs/paflow/bin:$PATH"

# holo
python ./scripts/evaluate_diffusion_plus_progress.py \
  --sample_path /home/gouyuxin/PAFlow_bond10_12/results/mode_paflow_apo2mol_holo_183400_n20 \
  --protein_root /home/gouyuxin/Apo2Mol/apo2mol_dataset/data_folder \
  --start 0 --end 477 \
  --skip_existing

# apo：只改 sample_path
python ./scripts/evaluate_diffusion_plus_progress.py \
  --sample_path /home/gouyuxin/PAFlow_bond10_12/results/mode_paflow_apo2mol_apo_183400_n20 \
  --protein_root /home/gouyuxin/Apo2Mol/apo2mol_dataset/data_folder \
  --start 0 --end 477 \
  --skip_existing
```

先试 1 个口袋：`--end 0`。  
`--skip_existing` 会跳过已有 `vina{idx}.pkl`（含失败写出的空文件）；重跑先删对应 pkl。

产出：`$sample_path/vina{idx}.pkl`、`$sample_path/eval_results/`。

### 5.2 Vina 并行（bond10，12 worker）

`PAFLOW_PROTEIN_BASENAME` 选口袋 pdb；`PAFLOW_SKIP_RECEPTOR_PREP=1` 避免误用数据目录里坏的 pqr，改在 tmp 现算。

```bash
conda activate paflow
cd /home/gouyuxin/PAFlow_bond10
export PATH="/home/gouyuxin/anaconda3/envs/paflow/bin:$PATH"
export PYTHONPATH="/home/gouyuxin/PAFlow_bond10:$PYTHONPATH"

SAMPLE=/home/gouyuxin/PAFlow_bond10_12/results/mode_paflow_apo2mol_holo_183400_n20
PROTEIN_ROOT=/home/gouyuxin/Apo2Mol/apo2mol_dataset/data_folder
export PAFLOW_PROTEIN_BASENAME=receptor_holo_pocket10.pdb   # apo 改成 receptor_apo_pocket10.pdb
export PAFLOW_SKIP_RECEPTOR_PREP=1
W
for i in $(seq 461 477); do
  [ -f "$SAMPLE/result_${i}.pt" ] || continue
  [ -s "$SAMPLE/vina${i}.pkl" ] && continue
  python scripts/evaluate_pocket_parallel.py \
    --sample_path "$SAMPLE" \
    --protein_root "$PROTEIN_ROOT" \
    --pdb_idx "$i" \
    --n_workers 12 \
    --tmp_dir /tmp/apo2mol_vina_p${i}
  rm -rf /tmp/apo2mol_vina_p${i}
done
```

### 5.3 PoseBusters

SDF 放到 `eval_results/sdf_{idx}/res_*.sdf`：

```bash
SAMPLE=/home/gouyuxin/PAFlow_bond10_12/results/mode_paflow_apo2mol_holo_183400_n20
for d in "$SAMPLE"/sdf_*; do
  idx=${d##*_}
  mkdir -p "$SAMPLE/eval_results/sdf_${idx}"
  for f in "$d"/*.sdf; do
    b=$(basename "$f" .sdf)
    cp -n "$f" "$SAMPLE/eval_results/sdf_${idx}/res_${b}.sdf"
  done
done
```

`eval_posebusters.py` 默认按配体文件名前 10 位拼蛋白，Apo2Mol 对不上。用下面这段（holo；apo 把文件名改成 `receptor_apo_pocket10.pdb`）：

```bash
conda activate paflow
cd /home/gouyuxin/PAFlow_bond10_2
export PYTHONPATH="/home/gouyuxin/PAFlow_bond10_2:$PYTHONPATH"

python - <<'PY'
import os, sys
from glob import glob
import importlib.util
SAMPLE = "/home/gouyuxin/PAFlow_bond10_12/results/mode_paflow_apo2mol_holo_183400_n20"
PROTEIN_ROOT = "/home/gouyuxin/Apo2Mol/apo2mol_dataset/data_folder"
BASENAME = "receptor_holo_pocket10.pdb"
spec = importlib.util.spec_from_file_location(
    "eval_pb", "/home/gouyuxin/PAFlow_bond10_2/scripts/eval_posebusters.py")
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)

def collect_pairs(sample_path, protein_root):
    import pandas as pd, torch
    rows, missing = [], []
    for pt in sorted(glob(os.path.join(sample_path, "result_*.pt")),
                     key=lambda p: pb._numeric_idx(p, "result_", ".pt")):
        idx = pb._numeric_idx(pt, "result_", ".pt")
        data = torch.load(pt, map_location="cpu")["data"]
        protein = os.path.join(protein_root, os.path.dirname(data.ligand_filename), BASENAME)
        if not os.path.isfile(protein):
            missing.append((idx, protein))
        sdf_dir = os.path.join(sample_path, "eval_results", f"sdf_{idx}")
        for sdf in sorted(glob(os.path.join(sdf_dir, "res_*.sdf")),
                          key=lambda p: pb._numeric_idx(p, "res_", ".sdf")):
            rows.append({
                "mol_pred": os.path.abspath(sdf),
                "mol_cond": os.path.abspath(protein),
                "pocket_idx": idx,
                "sample_idx": pb._numeric_idx(sdf, "res_", ".sdf"),
            })
    return pd.DataFrame(rows), missing

pb.collect_pairs = collect_pairs
sys.argv = [
    "eval_posebusters.py",
    "--sample_path", SAMPLE,
    "--protein_root", PROTEIN_ROOT,
    "--out", os.path.join(SAMPLE, "eval_results", "posebusters_dock.csv"),
    "--workers", "12",
]
pb.main()
PY
```

### 5.4 Diversity / Vina 汇总

```bash
conda activate paflow
cd /home/gouyuxin/DMDiff_PhoreGen

python ./scripts/evaluate_diffusion_post.py \
  --sample_path /home/gouyuxin/PAFlow_bond10_12/results/mode_paflow_apo2mol_holo_183400_n20
```

默认 `--reference_path` 是 CrossDocked 参考 Vina，**High Affinity 对 Apo2Mol 无意义**；diversity 和 Vina 均值仍可用。指纹是 RDKFingerprint（与 `evaluate_diffusion_post.py` 一致）。

---

## 实现要点

- `data.name: apo2mol_pl`，每个样本同时存 apo/holo 坐标；`pocket_mode` 决定 `protein_pos` 和 `protein_filename`
- 训练：`use_valid_as_test: true`；采样：必须 `false`
- `--model_variant` 不在 yaml 里，命令行传，且与 ckpt 架构一致
- 对接：`receptor_*_pocket10.pdb` + tmp 里 pdb2pqr / prepare_receptor（`sys.executable` 必须是 paflow）
