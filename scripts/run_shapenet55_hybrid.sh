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
  echo "=== ShapeNet55 Hybrid PointMap (FPN + normals + mask-gated conv + dense point->image cross-attention + aux), 30ep ==="
  python -u train_shapenet55.py \
    --method dense_pointmap --model hybrid --output_stride 16 --dilation 2 --aux_weight 0.1 \
    --epochs 30 --batch_size 12 --val_ratio 0.1 --split_seed 0 --seed 1 \
    --step1 4 --step2 8 --merge_points 256 --local_points 512 \
    --modes easy,median,hard \
    --test_at_epoch 10 --test_at_limit 256 --early_stop_ratio 1.25 \
    --baseline_subset_json reports/shapenet55_test_subset_256_baselines.json \
    --output_dir shapenet55_hybrid_fair
  echo "HYBRID DONE $(date)"
} 2>&1 | tee -a logs/shapenet55_hybrid_5p3_train.log
