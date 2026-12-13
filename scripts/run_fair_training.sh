#!/bin/bash
set -euo pipefail
cd /home/ordhktvu3862/SVDFormer_PointSea
source /home/ordhktvu3862/miniconda3/etc/profile.d/conda.sh
conda activate pointattn
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
mkdir -p logs
{
  echo "START $(date)"
  echo "=== PointSea small, fixed loss/pretrained init, 30ep, seed 1 ==="
  python -u train_unified.py \
    --method pointsea --model small \
    --epochs 30 --batch_size 12 \
    --val_ratio 0.5 --split_seed 0 \
    --val_repeats 1 --eval_repeats 1 \
    --seed 1 \
    --output_dir pointsea_small_fair
  echo "POINTSEA DONE $(date)"
  echo "=== Dense PointMap small, fixed loss/pretrained init, 30ep, seed 1 ==="
  python -u train_unified.py \
    --method dense_pointmap --model small \
    --epochs 30 --batch_size 12 \
    --val_ratio 0.5 --split_seed 0 \
    --val_repeats 1 --eval_repeats 3 \
    --seed 1 \
    --output_dir densemap_small_fair
  echo "DENSE DONE $(date)"
} 2>&1 | tee -a logs/fair_train.log
