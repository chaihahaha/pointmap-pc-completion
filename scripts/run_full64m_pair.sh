#!/bin/bash
set -euo pipefail
cd /home/ordhktvu3862/SVDFormer_PointSea
source /home/ordhktvu3862/miniconda3/etc/profile.d/conda.sh
conda activate pointattn
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
mkdir -p logs
COMMON="--method dense_pointmap --output_stride 16 --dilation 2 --aux_weight 0.1 \
  --epochs 30 --batch_size 8 --val_ratio 0.1 --split_seed 0 --seed 1 \
  --step1 4 --step2 8 --merge_points 256 --local_points 512 \
  --modes easy,median,hard --bn_mode batch"
{
  echo "START $(date)"
  echo "=== Full 64M PointSea (original) 30 epoch ==="
  python -u train_shapenet55.py $COMMON --model full \
    --output_dir shapenet55_full_64m_fair
  echo "FULL64 DONE $(date)"
  echo "=== Full 64M Hybrid (64.07M) 30 epoch ==="
  python -u train_shapenet55.py $COMMON --model hybrid_full \
    --hybrid_hidden1 760 --hybrid_hidden2 512 \
    --hybrid_fpn_channels 128 --hybrid_fusion_dim 64 \
    --output_dir shapenet55_hybrid_full_64m_fair
  echo "HYBRID64 DONE $(date)"
} 2>&1 | tee -a logs/full64m_pair.log
