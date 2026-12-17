# ShapeNet55 Hybrid 30-epoch final result (batch-BN protocol)

Run: 2026-12-16 08:22 → 2026-12-17 22:18 CST. Resumed from the 10-epoch
checkpoint at epoch 11; final best epoch 27. The model is the parameter-matched
hybrid (5.316M vs PointSea/Dense 5.052M, +5.2%).

Protocol: canonical ShapeNet55 (10,518 official-test shapes, 8 viewpoints x
easy/median/hard); **all BatchNorm layers use batch statistics**
(`--bn_mode batch`), validation uses `model.eval()`, and the same protocol is
used for baselines. This fixes the train-mode validation and BN train/eval
mismatch found in the first hybrid run. The earlier eval/running-stat baseline
numbers (PointSea CD-Avg 2.049, Dense 2.030) are a different protocol and are
shown separately below.

## Final official test (full 10,518 shapes, best epoch 27)

| Method | CD-S | CD-M | CD-H | CD-Avg | DCD avg | F1 avg |
|---|---:|---:|---:|---:|---:|---:|
| **Hybrid 5.32M (batch BN)** | **0.848** | **1.403** | **2.988** | **1.7465** | **0.640** | **0.263** |
| PointSea 5.05M (batch BN, 256 subset, final) | 0.986 | 1.897 | 3.785 | 2.2228 | 0.674 | 0.227 |
| Dense 5.05M (batch BN, 256 subset, final) | 0.966 | 1.816 | 3.820 | 2.2009 | 0.671 | 0.228 |
| PointSea 5.05M (old eval/running protocol, full) | 1.455 | 1.839 | 2.852 | 2.0487 | 0.682 | 0.222 |
| Dense 5.05M (old eval/running protocol, full) | 1.424 | 1.816 | 2.849 | 2.0299 | 0.683 | 0.224 |
| Paper PointSea (64M/400ep) | 0.43 | 0.64 | 1.19 | 0.75 | 0.532 | 0.485 |

- Hybrid CD-L2 average is **21.4% lower than PointSea batch-BN** and **20.6%
  lower than Dense batch-BN** (256-shape subset baselines).
- It is also lower than the old full eval/running baselines (2.049/2.030), but
  that is a different BN protocol; the clean full batch-BN baseline evaluation
  is running and will replace the subset rows.
- Against the paper: still **2.33x** the paper CD-Avg, DCD 0.640 vs 0.532,
  F1 0.263 vs 0.485. No SOTA claim.
- Hybrid per-mode CDAvg: easy 0.848 (paper 0.43), median 1.403 (0.64), hard
  2.988 (1.19).

## Training summary

- Best val CD-L2 **0.8362 at epoch 27** (epoch-10 batch-BN check: 2.043 on the
  fixed 256 test subset, 1.242 val).
- Resumed from epoch 10 with optimizer state; the corrected 10-epoch check
  passed the 1.25x early-stop test under the batch-BN protocol, so training
  continued to epoch 30.
- Final epoch-30 val: 0.8394. Full final test uses the best epoch-27 checkpoint.
- Parameters: 5,315,709 (PointSea/Dense 5,052,473).
- Training log: `logs/shapenet55_hybrid_bn_train.log`.
- Final JSON: `shapenet55_hybrid_bn_fair_dense_pointmap/2026-12-17T08-26-28.113152/logs/final_test.json`.

## Module diagnosis (from the epoch-10 post-hoc ablations)

Under batch BN on the 256 subset: base 2.043; no point-to-image cross-attention
2.674; no mask-gated conv 2.113; no surface normals 2.036. Cross-attention and
mask-gated conv are useful; surface normals are neutral/slightly harmful
(within noise). Both normals and gated conv are still in the final model. The
first eval-mode collapse (3.688) was the BatchNorm train/eval mismatch, not a
new-module failure.

## Caveats

- Batch-BN vs eval/running BN flips the comparison; both protocols must be
  reported explicitly. The old eval-mode hybrid was 3.688 on the 256 subset.
- 5.32M/30ep is still far from the paper's 64M/400ep; further gains require
  scaling/compute and clean ablations.
- Baseline full batch-BN numbers are pending; current batch-BN baseline rows
  are a 256-shape subset.

## Next

1. Finish the full batch-BN PointSea/Dense evaluation (running in tmux
   `eval_baselines_bn`, log `logs/eval_shapenet55_baselines_bn.log`).
2. If normals are to be removed, do a clean retrain ablation (keep the gated
   conv, which helps); do not remove it based only on the post-hoc zeroing test.
3. Consider seed 2/3 and a clean ablation of aux loss/FPN under the same BN
   protocol.
