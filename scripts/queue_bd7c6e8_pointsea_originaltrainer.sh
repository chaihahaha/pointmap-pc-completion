#!/bin/bash
set -euo pipefail
ROOT=/home/ordhktvu3862/SVDFormer_PointSea
cd "$ROOT"
LOG=logs/bd7c6e8_pointsea_queue.log
{
  echo "QUEUE_START $(date) waiting for full64m_pair to finish"
  # bounded wait (max 12 days) for current pair; it includes full dense control + hybrid
  for i in $(seq 1 17280); do
    if ! tmux has-session -t full64m_pair 2>/dev/null && ! pgrep -f '[t]rain_shapenet55.py' >/dev/null; then
      break
    fi
    sleep 60
  done
  if tmux has-session -t full64m_pair 2>/dev/null || pgrep -f '[t]rain_shapenet55.py' >/dev/null; then
    echo "QUEUE_TIMEOUT max 12 days; not starting old-code baseline"
    exit 1
  fi
  echo "QUEUE_START_OLD_CODE $(date)"
  bash scripts/run_bd7c6e8_pointsea_originaltrainer.sh
  echo "QUEUE_DONE $(date)"
} > "$LOG" 2>&1
