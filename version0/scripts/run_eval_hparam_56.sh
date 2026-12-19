#!/usr/bin/env bash
# Groups 5-6: same metrics as 1-4.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HPARAM="$ROOT/results/hparam_guide_bond4"
BOND10="/home/gouyuxin/PAFlow_bond10"
PY="/home/gouyuxin/anaconda3/envs/paflow/bin/python"
PROT="/home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0"
GB3D="/home/gouyuxin/genbench3d"
LOGDIR="$HPARAM/eval_logs_56"
mkdir -p "$LOGDIR"

EXPS=(
  e5_w1_write_68900 e5_w1_nowrite_it900 e5_w10_nowrite_68900
  e6_qrg2_pv4_4 e6_qrg4_pv4_4 e6_qrg6_pv4_4 e6_qrg8_pv4_4
  e6_qrg4_pv4_8 e6_qrg4_pv8_4 e6_qrg4_pv8_8
)

vina_then_post() {
  local dest name
  for name in "${EXPS[@]}"; do
    dest="$HPARAM/$name"
    echo "[$(date '+%F %T')] VINA $name" | tee -a "$LOGDIR/vina.log"
    "$PY" -u "$ROOT/scripts/eval_hparam_vina.py" \
      --sample_path "$dest" \
      --protein_root "$PROT" \
      --n_workers 32 \
      --exhaustiveness 16 \
      >> "$LOGDIR/vina_${name}.log" 2>&1
    echo "[$(date '+%F %T')] POST $name" | tee -a "$LOGDIR/vina.log"
    PYTHONPATH="$BOND10${PYTHONPATH:+:$PYTHONPATH}" \
      "$PY" -u "$BOND10/scripts/evaluate_diffusion_post.py" \
      --sample_path "$dest" \
      >> "$LOGDIR/post_${name}.log" 2>&1 || true
    echo "[$(date '+%F %T')] SCRMSD $name" | tee -a "$LOGDIR/vina.log"
    "$PY" -u "$ROOT/scripts/eval_hparam_scrmsd.py" \
      --sample_path "$dest" \
      >> "$LOGDIR/scrmsd_${name}.log" 2>&1 || true
  done
  echo "[$(date '+%F %T')] vina/post/scrmsd done" | tee -a "$LOGDIR/vina.log"
}

pb_loop() {
  local dest name
  for name in "${EXPS[@]}"; do
    dest="$HPARAM/$name"
    mkdir -p "$dest/eval_results"
    echo "[$(date '+%F %T')] PB $name" | tee -a "$LOGDIR/pb.log"
    "$PY" -u "$ROOT/scripts/eval_posebusters.py" \
      --sample_path "$dest" \
      --protein_root "$PROT" \
      --workers 16 \
      --timeout 10 \
      --out "$dest/eval_results/posebusters_dock.csv" \
      >> "$LOGDIR/pb_${name}.log" 2>&1 || true
  done
  echo "[$(date '+%F %T')] pb done" | tee -a "$LOGDIR/pb.log"
}

cfr_loop() {
  local dest name
  cd "$GB3D"
  for name in "${EXPS[@]}"; do
    dest="$HPARAM/$name"
    mkdir -p "$dest/eval_results/gb3d"
    echo "[$(date '+%F %T')] CFR $name" | tee -a "$LOGDIR/cfr.log"
    "$PY" -u "$GB3D/eval_clash_strain_centroid.py" \
      --result_root "$dest" \
      --output_dir "$dest/eval_results/gb3d" \
      -c "$GB3D/config/paflow_local.yaml" \
      >> "$LOGDIR/cfr_${name}.log" 2>&1 || true
  done
  echo "[$(date '+%F %T')] cfr done" | tee -a "$LOGDIR/cfr.log"
}

vina_then_post > "$LOGDIR/vina_driver.log" 2>&1 &
echo $! > "$LOGDIR/vina.pid"
pb_loop > "$LOGDIR/pb_driver.log" 2>&1 &
echo $! > "$LOGDIR/pb.pid"
cfr_loop > "$LOGDIR/cfr_driver.log" 2>&1 &
echo $! > "$LOGDIR/cfr.pid"
echo "started vina=$(cat "$LOGDIR/vina.pid") pb=$(cat "$LOGDIR/pb.pid") cfr=$(cat "$LOGDIR/cfr.pid")"
wait || true
echo "[$(date '+%F %T')] all eval drivers finished"
