# Removal of fake PointSea code (2026-12-20)

Following the user's instruction, standalone fake PointSea training/evaluation
code was removed. Hybrid and the true official 25bd30c PointSea baseline were
preserved.

## Deleted

- Models: `models_PointSea/PointSea.py`, `PointSea_small.py`, `PointSea_dilated.py`
- Trainers/utilities: `train_unified.py`, `eval_unified.py`, `export_ply.py`,
  `test_all.py`, `run_training.py`
- Legacy launchers: `watchdog.sh`, `launch_all.sh`, `launch_training.sh`,
  `run_all.sh`, `next.sh`, `next2.sh`, `run_dilation_probe.sh`,
  `run_geom_train.sh`, `run_small_comparison.sh`
- Fake PointSea/eval scripts:
  - `scripts/run_fair_training.sh`
  - `scripts/run_shapenet55.sh`
  - `scripts/run_full64m_pair.sh`
  - `scripts/run_shapenet55_dil2.sh`
  - `scripts/run_shapenet55_dil2_hi8.sh`
  - `scripts/run_cpu_eval.sh`, `scripts/run_cpu_eval_bs12.sh`
  - `scripts/eval_checkpoint.py`, `scripts/eval_cpu_checkpoints.py`
  - `scripts/eval_shapenet55_subset_baselines.py`
  - `scripts/eval_shapenet55_baselines_bn_full.py`
  - `scripts/diag_bn_eval.py`, `scripts/diag_hybrid_epoch10_per_choice.py`,
    `scripts/diag_trainmode_test.py`
- Fake bd7c6e8 clone: `original_repos/fork_bd7c6e8_pointsea`
- Fake tests: `tests/test_model_channels.py`

## Preserved / isolated

- Hybrid code: `models_PointSea/PointSea_hybrid.py`,
  `models_PointSea/PointSea_hybrid_full.py`
- Required hybrid helper classes extracted from the deleted models:
  - `models_PointSea/HybridDepsFull.py` (FeatureExtractor, SDG, SDG_l,
    local_encoder, `_half_cd`)
  - `models_PointSea/HybridDepsSmall.py` (same helpers for the small hybrid)
  - `models_PointSea/HybridDepsCommon.py` (`_load_scaled_resnet`,
    `_copy_scaled_tensor`)
  These are internal hybrid dependencies; they are **not** standalone PointSea
  baseline code. Hybrid parameters and checkpoint loading were verified unchanged
  (`HFull`: 64,070,669 params; epoch-7 checkpoint loads; `HSmall`: 5,315,709).
- `train_shapenet55.py` now accepts only `--model hybrid` / `hybrid_full`; the
  fake small/dilated/full options and imports were removed.
- Official 25bd30c baseline: official clone
  `original_repos/czvvd_25bd30_pointsea_oldtrainer`, official unmodified
  `models_PointSea/PointSea.py` (sha256 `e4a91350...`), official Chamfer3D,
  no pytorch3d; queue `full64m_official25bd30_queue` is waiting for hybrid.

## Not deleted

- Hybrid outputs/checkpoints and the official PointSea queue.
- Historical fake PointSea reports/JSON/result directories on disk; they are not
  runnable and must not be cited as original PointSea.
- The official true PointSea model and its queue.
