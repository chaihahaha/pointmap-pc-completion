#!/bin/bash
set -euo pipefail
cd /home/ordhktvu3862/SVDFormer_PointSea
source /home/ordhktvu3862/miniconda3/etc/profile.d/conda.sh
conda activate pointattn
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
OLD=shapenet55_hybrid_full_64m_fair_dense_pointmap/2026-12-20T10-08-41.185775
{
  echo "RESUME_START $(date)"
  python -u train_shapenet55.py \
    --method dense_pointmap --output_stride 16 --dilation 2 --aux_weight 0.1 \
    --epochs 30 --batch_size 8 --val_ratio 0.1 --split_seed 0 --seed 1 \
    --step1 4 --step2 8 --merge_points 256 --local_points 512 \
    --modes easy,median,hard --bn_mode batch \
    --model hybrid_full --hybrid_hidden1 760 --hybrid_hidden2 512 \
    --hybrid_fpn_channels 128 --hybrid_fusion_dim 64 \
    --resume_ckpt "$OLD/checkpoints/ckpt-best.pth" \
    --resume_best_val 1.021897464546174 --resume_best_path "$OLD/checkpoints/ckpt-best.pth" \
    --resume_best_epoch 7 \
    --output_dir shapenet55_hybrid_full_64m_fair_resume7
  echo "RESUME_DONE $(date)"
} 2>&1 | tee -a logs/full64m_hybrid_resume7.log
