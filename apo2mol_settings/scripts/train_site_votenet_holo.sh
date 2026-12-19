#!/bin/bash
# Apo2Mol 第一阶段 SiteVoteNet（holo）
set -euo pipefail
cd /home/gouyuxin/PAFlow_bond10_12

CONFIG="${CONFIG:-./apo2mol_settings/configs/training_site_votenet_holo.yml}"
TAG="${TAG:-apo2mol_site_votenet}"
ESP_DIR="${ESP_DIR:-/home/gouyuxin/Apo2Mol/esp_grids_apo2mol}"
MIN_HOLO_NPZ="${MIN_HOLO_NPZ:-23000}"   # train+valid holo≈24022；略低以容忍少数 APBS 失败

if [[ ! -d "$ESP_DIR" ]]; then
  echo "[train] ESP dir missing: $ESP_DIR"
  exit 1
fi

n_holo=$(ls "$ESP_DIR"/*receptor_holo_pocket10.pdb.npz 2>/dev/null | wc -l)
echo "[train] holo ESP npz count=$n_holo (need >= $MIN_HOLO_NPZ)"
if [[ "$n_holo" -lt "$MIN_HOLO_NPZ" ]]; then
  echo "[train] holo ESP 尚未就绪，请先等 preprocess_trainval_holo 完成"
  exit 1
fi

echo "[train] config=$CONFIG tag=$TAG"
python scripts/train_site_votenet_ddp.py \
  --config "$CONFIG" \
  --tag "$TAG" \
  "$@"
