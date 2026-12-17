#!/bin/bash
set -euo pipefail
cd /home/ordhktvu3862/SVDFormer_PointSea
source /home/ordhktvu3862/miniconda3/etc/profile.d/conda.sh
conda activate pointattn
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
mkdir -p logs
OLD=shapenet55_hybrid_fair_dense_pointmap/2026-12-16T08-22-34.944116
{
  echo "START $(date)"
  echo "=== Real-BN-batch hybrid resume epoch 11 -> 30 ==="
  python -u train_shapenet55.py \
    --method dense_pointmap --model hybrid --output_stride 16 --dilation 2 --aux_weight 0.1 \
    --epochs 30 --batch_size 12 --val_ratio 0.1 --split_seed 0 --seed 1 \
    --step1 4 --step2 8 --merge_points 256 --local_points 512 --modes easy,median,hard \
    --bn_mode batch \
    --resume_ckpt ${OLD}/checkpoints/ckpt-epoch10.pth \
    --resume_best_val 1.2355 \
    --resume_best_path ${OLD}/checkpoints/ckpt-best.pth \
    --resume_best_epoch 9 \
    --baseline_subset_json reports/shapenet55_test_subset_256_baselines_bn.json \
    --output_dir shapenet55_hybrid_bn_fair
  echo "HYBRID_BN DONE $(date)"
} 2>&1 | tee -a logs/shapenet55_hybrid_bn_train.log
