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
  echo "=== EXACT ORIGINAL PointSea: pristine bd7c6e8 code, depth3, 3 views, original BN, 30ep ==="
  python -u train_shapenet55.py \
    --method pointsea --model original_full --view_channels 3 --bn_mode running \
    --epochs 30 --batch_size 8 --val_ratio 0.1 --split_seed 0 --seed 1 \
    --step1 4 --step2 8 --merge_points 256 --local_points 512 \
    --modes easy,median,hard \
    --output_dir shapenet55_original_full_64m_fair
  echo "ORIGINAL64 DONE $(date)"
} 2>&1 | tee -a logs/full64m_original_pointsea.log
