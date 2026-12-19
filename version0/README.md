# PGMol `version0` — `guide_bond4`

Full bond4 interaction architecture (PCIM + pair probe, optional atom-feature writeback, ProLIF interaction loss) with ModePAFlow sampling.

For installation, CrossDocked2020 download, preprocessing, metrics, and the software/data checklist, see the **[root README](../README.md)**.

## Train

```bash
conda activate pgmol   # or paflow
cd version0

CUDA_VISIBLE_DEVICES=0 python scripts/train_vpflow_guide_ba_ddp.py \
  --config configs/training_guide_bond4.yml \
  --model_variant guide_bond4
```

## Sample (ModePAFlow)

```bash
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
  --start 0 --end 0 \
  --result_path ./results/smoke_pocket0
```

Hyperparameter sweep helper: `scripts/run_hparam_guide_bond4.sh`.

Update absolute paths in configs before running.
