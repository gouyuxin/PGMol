#!/bin/bash
# 最少 ESP 集合（两种 Apo2Mol 设置）：
#   - train+valid holo  （第一阶段训练）—— 由外部已启动的 preprocess 跑
#   - test apo / test holo（设置1/2 评估）—— 此前已完成
# 本脚本：等 holo trainval 结束 →（可选）补齐 test 缺口 → GPU 空闲后开 site 训练
# 不再跑 train/valid apo。
set -euo pipefail
export PATH="/home/gouyuxin/anaconda3/bin:/home/gouyuxin/anaconda3/envs/paflow/bin:$PATH"

ROOT=/home/gouyuxin/PAFlow_bond10_12
DATA_ROOT=/home/gouyuxin/Apo2Mol/apo2mol_dataset/data_folder
OUT_DIR=/home/gouyuxin/Apo2Mol/esp_grids_apo2mol
LIST_DIR="$ROOT/apo2mol_settings/data"
PY=/home/gouyuxin/anaconda3/envs/paflow/bin/python
LOG="$OUT_DIR/pipeline_trainval_site.log"

mkdir -p "$OUT_DIR"
exec > >(tee -a "$LOG") 2>&1

echo "[$(date)] wait for trainval holo ESP..."
while pgrep -f 'preprocess_pocket_esp.py .*apo2mol_trainval_holo_pockets' >/dev/null; do
  n=$(ls "$OUT_DIR"/*receptor_holo_pocket10.pdb.npz 2>/dev/null | wc -l)
  echo "[$(date)] holo_npz=$n ; sleeping 60s"
  sleep 60
done
echo "[$(date)] holo ESP finished. count=$(ls "$OUT_DIR"/*receptor_holo_pocket10.pdb.npz 2>/dev/null | wc -l)"

echo "[$(date)] top-up test holo ESP if any missing (skip_existing)..."
$PY "$ROOT/scripts/preprocess_pocket_esp.py" \
  --pocket_list "$LIST_DIR/apo2mol_test_holo_pockets.txt" \
  --data_root "$DATA_ROOT" \
  --out_dir "$OUT_DIR" \
  --num_workers 4 \
  > "$OUT_DIR/preprocess_test_topup.log" 2>&1 || true

echo "[$(date)] wait for a free GPU (mem used < 4GiB)..."
while true; do
  free_ids=$($PY - <<'PY'
import subprocess
out=subprocess.check_output([
  'nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'
], text=True)
free=[]
for line in out.strip().splitlines():
    idx, used = [x.strip() for x in line.split(',')]
    if float(used) < 4000:
        free.append(idx)
print(','.join(free))
PY
)
  if [[ -n "$free_ids" ]]; then
    echo "[$(date)] free GPUs: $free_ids"
    break
  fi
  sleep 120
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-${free_ids%%,*}}"
echo "[$(date)] start site train on CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
cd "$ROOT"
bash ./apo2mol_settings/scripts/train_site_votenet_holo.sh
echo "[$(date)] pipeline done"
