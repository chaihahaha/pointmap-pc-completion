# Full 64M method registry (updated 2026-12-19)

This registry is part of the response to the mistaken "original PointSea" full
64M launch. No method may be called "original" unless its model code and input
path are unchanged from the source commit.

| Name | Code | Input | Params | BN | Status |
|---|---|---|---:|---|---|
| `original_full` (exact original PointSea) | `models_PointSea/PointSea_original.py` = pristine `bd7c6e8` PointSea | `--method pointsea`; **3-channel depth**; 3 fixed views; **no** dense, no ones, no mask, no normals, no aux, no FPN/cross/gating | 64,061,705 | original code behavior (image BN `track_running_stats=False`, point BN running), `--bn_mode running` | **queued after current pair** |
| `full` (current running baseline; NOT original) | `models_PointSea/PointSea.py` (current branch) | `--method dense_pointmap`; 4ch dense pointmap | 64,064,841 | all batch BN | running epoch 16/30 as of 2026-12-19 15:49 |
| `hybrid_full` | `models_PointSea/PointSea_hybrid_full.py` | dense pointmap 4ch + internally computed normals, FPN, mask-gated conv, point-to-image cross-attention, aux | 64,070,669 | all batch BN | queued after `full` |

## Important labeling corrections

- The currently running `shapenet55_full_64m_fair` is **full PointSea architecture
  on Dense PointMap input**, not original PointSea. Its results will be reported
  as "full PointSea architecture + dense point map (batch-BN)".
- Exact original PointSea will run as `shapenet55_original_full_64m_fair` with the
  pristine initial-commit code, 3-channel depth maps, 3 views, original BN.
- These two baselines use different BN protocols (batch vs original running); the
  comparison must state that. If a same-batch-BN original baseline is also
  desired, it must be a separate, explicitly named run.

## Queue

- `full64m_pair` (current): `full` dense control → `hybrid_full`.
- `full64m_orig_queue` (watcher): waits up to 8 days for `full64m_pair` to end,
  then runs exact `original_full` 30 epochs.
