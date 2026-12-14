#!/bin/bash
set -euo pipefail
cd /home/ordhktvu3862/SVDFormer_PointSea
source /home/ordhktvu3862/miniconda3/etc/profile.d/conda.sh
conda activate pointattn
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
mkdir -p logs
COMMON="--epochs 30 --batch_size 12 --val_ratio 0.1 --split_seed 0 --seed 1 \
  --step1 4 --step2 8 --merge_points 256 --local_points 512 \
  --modes easy,median,hard"
{
  echo "START $(date)"
  echo "=== ShapeNet55 PointSea small, squared CD, 30ep ==="
  python -u train_shapenet55.py --method pointsea $COMMON \
    --output_dir shapenet55_small_fair
  echo "POINTSEA DONE $(date)"
  echo "=== ShapeNet55 Dense PointMap small, squared CD, 30ep ==="
  python -u train_shapenet55.py --method dense_pointmap $COMMON \
    --output_dir shapenet55_small_fair
  echo "DENSE DONE $(date)"
} 2>&1 | tee -a logs/shapenet55_train.log
