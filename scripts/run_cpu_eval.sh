#!/bin/bash
set -euo pipefail
cd /home/ordhktvu3862/SVDFormer_PointSea
source /home/ordhktvu3862/miniconda3/etc/profile.d/conda.sh
conda activate pointattn
mkdir -p logs results
{
  echo "START $(date)"
  python scripts/eval_cpu_checkpoints.py \
    --method pointsea \
    --weights pointsea_small_pointsea/checkpoints/2026-08-31T00-19-08.622665/ckpt-best.pth \
    --seed 0
  for s in 0 1 2; do
    python scripts/eval_cpu_checkpoints.py \
      --method dense_pointmap \
      --weights densemap_small_dense_pointmap/checkpoints/2026-08-30T14-15-47.930039/ckpt-best.pth \
      --seed "$s"
  done
  echo "DONE $(date)"
} 2>&1 | tee -a logs/cpu_eval.log
