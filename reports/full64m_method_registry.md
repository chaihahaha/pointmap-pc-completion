# Full 64M method registry (updated 2026-12-19)

This registry is part of the response to the mistaken "original PointSea" full
64M launch. No method may be called "original" unless its model code and input
path are unchanged from the source commit.

| Name | Code | Input | Params | BN | Status |
|---|---|---|---:|---|---|
| `original_full` (exact original PointSea) | Official `models_PointSea/PointSea.py` (untouched) | original 3-ch depth | 64,061,705 | original | **NOT QUEUED: no official PointSea ShapeNet55 trainer exists** |
| `full` (current running baseline; NOT original) | `models_PointSea/PointSea.py` (current branch) | `--method dense_pointmap`; 4ch dense pointmap | 64,064,841 | all batch BN | running epoch 16/30 as of 2026-12-19 15:49 |
| `hybrid_full` | `models_PointSea/PointSea_hybrid_full.py` | dense pointmap 4ch + internally computed normals, FPN, mask-gated conv, point-to-image cross-attention, aux | 64,070,669 | all batch BN | queued after `full` |

## Important labeling corrections

- The currently running `shapenet55_full_64m_fair` is **full PointSea architecture
  on Dense PointMap input**, not original PointSea. Its results will be reported
  as "full PointSea architecture + dense point map (batch-BN)".
- Exact original PointSea is **not queued**: after cloning the official repo
  (`czvvd/SVDFormer_PointSea` commit `25bd30c`), it was found that the official
  repo has no PointSea ShapeNet55 trainer; `main_55.py` trains SVDFormer. See
  `reports/original_pointsea_source_audit.md`. The stale watcher was stopped.
- These baselines use different BN protocols and must be labeled accordingly.

## Queue

- `full64m_pair` (current): `full` dense control → `hybrid_full`.
- No original queue is active; the stale `full64m_orig_queue` watcher was
  stopped because it used our trainer.
