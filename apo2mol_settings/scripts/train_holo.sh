#!/bin/bash
# Apo2Mol holo 训练（设置 1 / 2 共用）
set -euo pipefail
cd /home/gouyuxin/PAFlow_bond10_12

CONFIG="${CONFIG:-./apo2mol_settings/configs/training_holo_guide_bond.yml}"
VARIANT="${VARIANT:-guide_bond}"
TAG="${TAG:-apo2mol_holo_guide_bond}"

echo "[train] config=$CONFIG variant=$VARIANT tag=$TAG"
python ./scripts/train_vpflow_guide_ba_ddp.py \
  --config "$CONFIG" \
  --model_variant "$VARIANT" \
  --tag "$TAG" \
  "$@"
