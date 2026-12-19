#!/bin/bash
set -euo pipefail
cd /home/ordhktvu3862/SVDFormer_PointSea
LOG=logs/full64m_original_queue.log
{
  echo "QUEUE START $(date); waiting for full64m_pair to finish"
  # Bounded wait (max 8 days) for the currently running pair to finish.
  for i in $(seq 1 11520); do
    if ! tmux has-session -t full64m_pair 2>/dev/null && \
       ! pgrep -f '[t]rain_shapenet55.py' >/dev/null; then
      break
    fi
    sleep 60
  done
  if tmux has-session -t full64m_pair 2>/dev/null || pgrep -f '[t]rain_shapenet55.py' >/dev/null; then
    echo "QUEUE TIMEOUT after 8 days; not starting original baseline"
    exit 1
  fi
  echo "QUEUE RUNNING $(date)"
  bash scripts/run_full64m_original_pointsea.sh
  echo "QUEUE DONE $(date)"
} > "$LOG" 2>&1
