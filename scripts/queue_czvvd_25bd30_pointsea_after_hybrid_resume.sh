#!/bin/bash
set -euo pipefail
ROOT=/home/ordhktvu3862/SVDFormer_PointSea
cd "$ROOT"
LOG=logs/czvvd_25bd30_pointsea_queue_after_hybrid_resume.log
{
  echo "QUEUE_START $(date) waiting for full64m_hybrid_resume to finish"
  for i in $(seq 1 17280); do
    if ! tmux has-session -t full64m_hybrid_resume 2>/dev/null && ! pgrep -f '[t]rain_shapenet55.py' >/dev/null; then
      break
    fi
    sleep 60
  done
  if tmux has-session -t full64m_hybrid_resume 2>/dev/null || pgrep -f '[t]rain_shapenet55.py' >/dev/null; then
    echo "QUEUE_TIMEOUT max 12 days; not starting official PointSea baseline"
    exit 1
  fi
  echo "QUEUE_START_OFFICIAL_25BD30C $(date)"
  bash scripts/run_czvvd_25bd30_pointsea_originaltrainer.sh
  echo "QUEUE_DONE $(date)"
} > "$LOG" 2>&1
