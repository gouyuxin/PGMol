#!/usr/bin/env bash
# 两张卡各领一组。一组跑完再从队列领下一组。
# 优先级：1、4、2、3、6、5。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/results/hparam_guide_bond4"
mkdir -p "$OUT"
QUEUE="$OUT/queue.txt"
LOCK="$OUT/queue.lock"
printf '%s\n' 1 4 2 3 6 5 > "$QUEUE"

next_group() {
  flock "$LOCK" python3 - "$QUEUE" << 'PY'
import sys
path = sys.argv[1]
lines = open(path, encoding="utf-8").read().splitlines()
if not lines:
    sys.exit(0)
print(lines[0])
rest = lines[1:]
open(path, "w", encoding="utf-8").write(("\n".join(rest) + "\n") if rest else "")
PY
}

worker() {
  local gpu="$1"
  local g
  while true; do
    g="$(next_group)"
    if [[ -z "$g" ]]; then
      echo "[$(date '+%F %T')] GPU $gpu queue empty"
      break
    fi
    echo "[$(date '+%F %T')] GPU $gpu start group $g"
    if CUDA_VISIBLE_DEVICES="$gpu" bash "$ROOT/scripts/run_hparam_guide_bond4.sh" "$g"; then
      echo "[$(date '+%F %T')] GPU $gpu finished group $g"
    else
      echo "[$(date '+%F %T')] GPU $gpu FAILED group $g"
    fi
  done
}

worker 0 > >(tee -a "$OUT/worker0.log") 2>&1 &
worker 1 > >(tee -a "$OUT/worker1.log") 2>&1 &
wait
echo "[$(date '+%F %T')] both GPUs idle"
