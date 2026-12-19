#!/usr/bin/env bash
# guide_bond4 采样超参数，按组顺序跑。
# 每个口袋 10 个分子，只做 edge 重建，失败上限 20，不开 OpenBabel。
# 已有 result_<i>.pt 的口袋会跳过，中断后重跑本脚本即可续上。
#
# 1. 亲和力：不加位点引导，也不加 QRG/PV。否则亲和力强度和后处理混在一起。
# 5. 三个目录只能覆盖 1+写回、1+不写回、10+不写回。
#    10+写回没有训练权重，本组不跑。1+不写回只训到 900，不是 68900。
# 6. QRG 步数和 PV 轮数分开扫，其余固定在 68900 的参考值。
#    跳过 32、46、61：这三个是 T2/T2/T3，QRG/PV 会被关掉。
#
# 只跑一组：CUDA_VISIBLE_DEVICES=0 bash scripts/run_hparam_guide_bond4.sh 1
# 两张卡各领一组：bash scripts/run_hparam_guide_bond4_two_gpu.sh
set -euo pipefail

GROUP="${1:-all}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source /home/gouyuxin/anaconda3/etc/profile.d/conda.sh
conda activate paflow
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PAFLOW_SKIP_EXISTING=1
unset PAFLOW_SKIP_INDICES || true

GPU="${CUDA_VISIBLE_DEVICES:-0}"
BASE_CFG="$ROOT/configs/sampling_guide_bond_site_prox_risk.yml"
OUT="$ROOT/results/hparam_guide_bond4"
CFG_DIR="$OUT/configs"
mkdir -p "$CFG_DIR"

CKPT_REF="/home/gouyuxin/PAFlow_bond10/logs_paflow/training_guide_2026_10_29__11_49_00_guide_bond4/checkpoints/68900.pt"
CKPT_W1_YES="/home/gouyuxin/PAFlow_bond10/logs_paflow/training_guide_2026_10_28__11_39_10_guide_bond4/checkpoints/68900.pt"
CKPT_W1_NO="/home/gouyuxin/PAFlow_bond10/logs_paflow/training_guide_2026_10_29__11_43_13_guide_bond4/checkpoints/900.pt"
CKPT_W10_NO="/home/gouyuxin/PAFlow_bond10/logs_paflow/training_guide_2026_10_29__11_49_00_guide_bond4/checkpoints/68900.pt"
SITE="/home/gouyuxin/PAFlow_bond4/logs_paflow/training_site_votenet_2026_09_01__12_04_08_site_votenet/checkpoints/20000.pt"
ESP="/home/gouyuxin/DMDiff/data/crossdocked/esp_grids_pocket10"

if [[ "$GROUP" == "all" ]]; then
  LOG="$OUT/driver.log"
else
  LOG="$OUT/group${GROUP}.gpu${GPU}.log"
fi
exec > >(tee -a "$LOG") 2>&1
echo "[$(date '+%F %T')] driver start GPU=$GPU group=$GROUP"

make_cfg() {
  local steps="$1"
  local dest="$CFG_DIR/n10_steps${steps}.yml"
  python3 - "$BASE_CFG" "$dest" "$steps" << 'PY'
import sys
src, dest, steps = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(src, encoding="utf-8").read()
text = text.replace("num_samples: 100", "num_samples: 10", 1)
text = text.replace("num_steps: 50", "num_steps: %s" % steps, 1)
open(dest, "w", encoding="utf-8").write(text)
PY
  echo "$dest"
}

# 参考采样：亲和力 350，位点 逐原子 700 + T3/T2/T0 = 350/150/0，日程 25/15/10，QRG 4，PV 4/4
ref_mode=(
  --pos_grad_w 350
  --center_grad_schedule tier3
  --center_grad_w_high 350 --center_grad_w_mid 150 --center_grad_w_min 0
  --center_guide_atom_w 700
  --center_guide_atom_steps 25 --center_guide_com_steps 15 --center_guide_none_steps 10
  --guide_budget_frac 0.35 --bond_budget_frac 0.15 --hotspot_k 3
  --qrg_budget_frac 0.15 --qrg_last_steps 4
  --pv_stage_a 4 --pv_stage_b 4
)

run_range() {
  local name="$1" cfg="$2" ckpt="$3" start="$4" end="$5"
  shift 5
  local dest="$OUT/$name"
  mkdir -p "$dest"
  echo "[$(date '+%F %T')] RUN $name pockets ${start}-${end} -> $dest"
  CUDA_VISIBLE_DEVICES="$GPU" python -u scripts/run_sample_guide_bond_site_prox_mode.py \
    --config "$cfg" \
    --model_variant guide_bond4 \
    --main_ckpt "$ckpt" \
    --site_ckpt "$SITE" \
    --esp_dir "$ESP" \
    --batch_size 5 \
    --max_fail_multiplier 2 \
    --no_fallback \
    --start "$start" --end "$end" \
    --result_path "$dest" \
    "$@"
}

run_pockets() {
  local name="$1" cfg="$2" ckpt="$3"
  shift 3
  local pocket
  for pocket in "$@"; do
    # 剩余参数在 pocket 列表之后，用全局 MODE_ARGS
    run_range "$name" "$cfg" "$ckpt" "$pocket" "$pocket" "${MODE_ARGS[@]}"
  done
}

CFG50="$(make_cfg 50)"
CFG10="$(make_cfg 10)"
CFG20="$(make_cfg 20)"
CFG100="$(make_cfg 100)"

group_1() {
echo "======== 1 affinity, no site, no QRG/PV, pockets 0-99 ========"
for w in 0 150 350 500; do
  MODE_ARGS=(
    --pos_grad_w "$w"
    --center_grad_w 0
    --center_grad_w_high 0 --center_grad_w_mid 0 --center_grad_w_min 0
    --center_guide_atom_w 0
    --clash_hard_mode off
    --guide_budget_frac 0 --bond_budget_frac 0 --hotspot_k 0
    --qrg_budget_frac 0 --qrg_last_steps 0
    --no_pv_search
  )
  run_range "e1_aff${w}" "$CFG50" "$CKPT_REF" 0 99 "${MODE_ARGS[@]}"
done
}

group_2() {
echo "======== 2 affinity 350 + site strength, pockets 32 46 61 ========"
# 逐原子强度 + T3/T2/T0。QRG/PV 在这三个口袋上本来就是关的。
site_jobs=(
  "e2_atom700_350_150_0|700|350|150|0"
  "e2_atom350_350_150_0|350|350|150|0"
  "e2_atom700_350_350_0|700|350|350|0"
  "e2_atom350_350_350_0|350|350|350|0"
)
for job in "${site_jobs[@]}"; do
  IFS='|' read -r name atom high mid low <<< "$job"
  MODE_ARGS=(
    --pos_grad_w 350
    --center_grad_schedule tier3
    --center_guide_atom_w "$atom"
    --center_grad_w_high "$high" --center_grad_w_mid "$mid" --center_grad_w_min "$low"
    --center_guide_atom_steps 25 --center_guide_com_steps 15 --center_guide_none_steps 10
    --guide_budget_frac 0 --bond_budget_frac 0 --hotspot_k 0
    --qrg_budget_frac 0 --qrg_last_steps 0
    --no_pv_search
  )
  for pocket in 32 46 61; do
    run_range "$name" "$CFG50" "$CKPT_REF" "$pocket" "$pocket" "${MODE_ARGS[@]}"
  done
done
}

group_3() {
echo "======== 3 affinity 350 + atom700 + 350/150/0 + schedule, pockets 32 46 61 ========"
sched_jobs=(
  "e3_s25_15_10|25|15|10"
  "e3_s15_15_20|15|15|20"
  "e3_s30_10_10|30|10|10"
  "e3_s20_15_15|20|15|15"
)
for job in "${sched_jobs[@]}"; do
  IFS='|' read -r name a c n <<< "$job"
  MODE_ARGS=(
    --pos_grad_w 350
    --center_grad_schedule tier3
    --center_guide_atom_w 700
    --center_grad_w_high 350 --center_grad_w_mid 150 --center_grad_w_min 0
    --center_guide_atom_steps "$a" --center_guide_com_steps "$c" --center_guide_none_steps "$n"
    --guide_budget_frac 0 --bond_budget_frac 0 --hotspot_k 0
    --qrg_budget_frac 0 --qrg_last_steps 0
    --no_pv_search
  )
  for pocket in 32 46 61; do
    run_range "$name" "$CFG50" "$CKPT_REF" "$pocket" "$pocket" "${MODE_ARGS[@]}"
  done
done
}

group_4() {
echo "======== 4 sampling steps + matching site schedule, pockets 0-99 ========"
step_jobs=(
  "e4_steps10|$CFG10|5|3|2"
  "e4_steps20|$CFG20|10|6|4"
  "e4_steps50|$CFG50|25|15|10"
  "e4_steps100|$CFG100|50|30|20"
)
for job in "${step_jobs[@]}"; do
  IFS='|' read -r name cfg a c n <<< "$job"
  MODE_ARGS=(
    --pos_grad_w 350
    --center_grad_schedule tier3
    --center_grad_w_high 350 --center_grad_w_mid 150 --center_grad_w_min 0
    --center_guide_atom_w 700
    --center_guide_atom_steps "$a" --center_guide_com_steps "$c" --center_guide_none_steps "$n"
    --guide_budget_frac 0.35 --bond_budget_frac 0.15 --hotspot_k 3
    --qrg_budget_frac 0.15 --qrg_last_steps 4
    --pv_stage_a 4 --pv_stage_b 4
  )
  run_range "$name" "$cfg" "$CKPT_REF" 0 99 "${MODE_ARGS[@]}"
done
}

group_5() {
echo "======== 5 interaction loss x writeback ========"
echo "skip 10+yes: 三个目录里没有 loss=10 且写回原子特征的权重"
# 采样日程与 68900 参考相同，只换训练权重
ix_jobs=(
  "e5_w1_write_68900|$CKPT_W1_YES"
  "e5_w1_nowrite_it900|$CKPT_W1_NO"
  "e5_w10_nowrite_68900|$CKPT_W10_NO"
)
for job in "${ix_jobs[@]}"; do
  IFS='|' read -r name ckpt <<< "$job"
  if [[ ! -f "$ckpt" ]]; then
    echo "[$(date '+%F %T')] MISSING $ckpt, skip $name"
    continue
  fi
  run_range "$name" "$CFG50" "$ckpt" 0 99 "${ref_mode[@]}"
done
}

group_6() {
echo "======== 6 QRG steps and PV rounds, pockets 0-99 except 32 46 61 ========"
export PAFLOW_SKIP_INDICES=32,46,61
for q in 2 4 6 8; do
  MODE_ARGS=(
    --pos_grad_w 350
    --center_grad_schedule tier3
    --center_grad_w_high 350 --center_grad_w_mid 150 --center_grad_w_min 0
    --center_guide_atom_w 700
    --center_guide_atom_steps 25 --center_guide_com_steps 15 --center_guide_none_steps 10
    --guide_budget_frac 0.35 --bond_budget_frac 0.15 --hotspot_k 3
    --qrg_budget_frac 0.15 --qrg_last_steps "$q"
    --pv_stage_a 4 --pv_stage_b 4
  )
  run_range "e6_qrg${q}_pv4_4" "$CFG50" "$CKPT_REF" 0 99 "${MODE_ARGS[@]}"
done
for pair in "4|4" "4|8" "8|4" "8|8"; do
  IFS='|' read -r a b <<< "$pair"
  MODE_ARGS=(
    --pos_grad_w 350
    --center_grad_schedule tier3
    --center_grad_w_high 350 --center_grad_w_mid 150 --center_grad_w_min 0
    --center_guide_atom_w 700
    --center_guide_atom_steps 25 --center_guide_com_steps 15 --center_guide_none_steps 10
    --guide_budget_frac 0.35 --bond_budget_frac 0.15 --hotspot_k 3
    --qrg_budget_frac 0.15 --qrg_last_steps 4
    --pv_stage_a "$a" --pv_stage_b "$b"
  )
  run_range "e6_qrg4_pv${a}_${b}" "$CFG50" "$CKPT_REF" 0 99 "${MODE_ARGS[@]}"
done
unset PAFLOW_SKIP_INDICES
}

case "$GROUP" in
  all) group_1; group_4; group_2; group_3; group_6; group_5 ;;
  1|2|3|4|5|6) "group_${GROUP}" ;;
  *) echo "unknown group: $GROUP" >&2; exit 2 ;;
esac

echo "[$(date '+%F %T')] driver done group=$GROUP"
