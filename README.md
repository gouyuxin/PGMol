# PGMol

Code: [https://github.com/gouyuxin/PGMol](https://github.com/gouyuxin/PGMol)

Pocket-conditioned generation with **ModePAFlow** sampling.

| Path | Model |
|------|--------|
| `.` (root) | simplified `guide_bond` |
| [`version0/`](version0/) | full `guide_bond4` |

Data: [CrossDocked2020](http://bits.csb.pitt.edu/files/crossdock2020/) → filter RMSD≤1.0 Å, 10 Å pockets. Default split: train 99990 / test 100 (`crossdocked_pocket10_pose_split_bond.pt`). Preprocess: `scripts/data_preparation/`. Edit absolute paths in `configs/*.yml` before running.

```bash
git clone https://github.com/gouyuxin/PGMol.git
cd PGMol
conda env create -f environment.yml && conda activate pgmol
# or: conda activate paflow
```

---

## Train (root)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_vpflow_guide_ba_ddp.py \
  --config configs/training_guide_bond.yml \
  --model_variant guide_bond
```

Resume: add `--resume ./logs_paflow/<run>/checkpoints/latest.pt`.

VoteNet:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_site_votenet_ddp.py \
  --config configs/training_site_votenet.yml
```

## Sample (ModePAFlow)

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_sample_guide_bond_site_prox_mode.py \
  --config configs/sampling_guide_bond_site_prox_risk.yml \
  --model_variant guide_bond \
  --main_ckpt /path/to/main.pt \
  --site_ckpt /path/to/site_votenet.pt \
  --esp_dir /path/to/esp_grids_pocket10 \
  --pos_grad_w 350 \
  --center_grad_schedule tier3 \
  --center_grad_w_high 350 --center_grad_w_mid 150 --center_grad_w_min 0 \
  --guide_budget_frac 0.35 --bond_budget_frac 0.15 --hotspot_k 3 \
  --start 0 --end 99 \
  --result_path ./results/mode_paflow_cd_n100
```

Smoke one pocket: `--start 0 --end 0`.  
Atom count = reference ligand: use `configs/sampling_guide_bond_site_prox_risk_ref.yml`.

**Outputs:** `sdf_<idx>/`, `result_<idx>.pt` under `--result_path`.

## Evaluate

Protein root = full CrossDocked PDBs (e.g. `crossdocked_v1.1_rmsd1.0`). Metrics: Vina Score/Min/Dock, QED, SA, Diversity, PB-Valid, CFR.

```bash
SAMPLE=./results/mode_paflow_cd_n100
PROTEIN_ROOT=/path/to/crossdocked_v1.1_rmsd1.0

PYTHONPATH=version0:$PYTHONPATH python version0/scripts/evaluate_pocket_parallel.py \
  --sample_path "$SAMPLE" --protein_root "$PROTEIN_ROOT" --pdb_idx 0 --n_workers 8

PYTHONPATH=version0:$PYTHONPATH python version0/scripts/eval_posebusters.py \
  --sample_path "$SAMPLE" --protein_root "$PROTEIN_ROOT" \
  --out "$SAMPLE/eval_results/posebusters.csv" --workers 8

PYTHONPATH=version0:$PYTHONPATH python version0/scripts/evaluate_diffusion_post.py \
  --sample_path "$SAMPLE"
```

## version0 (`guide_bond4`)

```bash
cd version0
CUDA_VISIBLE_DEVICES=0 python scripts/train_vpflow_guide_ba_ddp.py \
  --config configs/training_guide_bond4.yml \
  --model_variant guide_bond4

CUDA_VISIBLE_DEVICES=0 python scripts/run_sample_guide_bond_site_prox_mode.py \
  --config configs/sampling_guide_bond_site_prox_risk.yml \
  --model_variant guide_bond4 \
  --main_ckpt /path/to/guide_bond4.pt \
  --site_ckpt /path/to/site_votenet.pt \
  --esp_dir /path/to/esp_grids_pocket10 \
  --pos_grad_w 350 \
  --center_grad_schedule tier3 \
  --center_grad_w_high 350 --center_grad_w_mid 150 --center_grad_w_min 0 \
  --guide_budget_frac 0.35 --bond_budget_frac 0.15 --hotspot_k 3 \
  --start 0 --end 99 \
  --result_path ./results/mode_paflow_v0
```

Apo2Mol: see [`apo2mol_settings/README.md`](apo2mol_settings/README.md).
