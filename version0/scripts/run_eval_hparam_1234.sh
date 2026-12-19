#!/usr/bin/env bash
# Groups 1-4: Vina Score/Min/Dock, QED, SA, Diversity, PB-Valid, scRMSD, CFR.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HPARAM="$ROOT/results/hparam_guide_bond4"
BOND10="/home/gouyuxin/PAFlow_bond10"
PY="/home/gouyuxin/anaconda3/envs/paflow/bin/python"
PROT="/home/gouyuxin/DMDiff/data/crossdocked/crossdocked_v1.1_rmsd1.0"
GB3D="/home/gouyuxin/genbench3d"
LOGDIR="$HPARAM/eval_logs"
mkdir -p "$LOGDIR"

EXPS=(
  e1_aff0 e1_aff150 e1_aff350 e1_aff500
  e2_atom700_350_150_0 e2_atom350_350_150_0 e2_atom700_350_350_0 e2_atom350_350_350_0
  e3_s25_15_10 e3_s15_15_20 e3_s30_10_10 e3_s20_15_15
  e4_steps10 e4_steps20 e4_steps50 e4_steps100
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
