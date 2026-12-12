#!/bin/bash
set -euo pipefail
cd /home/ordhktvu3862/SVDFormer_PointSea
source /home/ordhktvu3862/miniconda3/etc/profile.d/conda.sh
conda activate pointattn
mkdir -p logs results
{
  echo "START $(date)"
  python scripts/eval_checkpoint.py \
    --method pointsea --model small \
    --weights pointsea_small_pointsea/checkpoints/2026-08-31T00-19-08.622665/ckpt-best.pth \
    --split all --batch_size 12 --repeats 1 --device cpu \
    --out results/eval_pointsea_all_bs12_seed0.json
  python scripts/eval_checkpoint.py \
    --method dense_pointmap --model small \
    --weights densemap_small_dense_pointmap/checkpoints/2026-08-30T14-15-47.930039/ckpt-best.pth \
    --split all --batch_size 12 --repeats 3 --seed 0 --device cpu \
    --out results/eval_dense_all_bs12_seed0_r3.json
  echo "DONE $(date)"
} 2>&1 | tee -a logs/cpu_eval_bs12.log
