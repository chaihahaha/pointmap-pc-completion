# Current 64M method registry (updated 2026-12-20)

This registry supersedes the earlier registry that listed fake PointSea
baselines. All standalone fake PointSea model/trainer/queue code has been removed.

| Name | Code | Input | Params | BN | Status |
|---|---|---|---:|---|---|
| `hybrid_full` | `models_PointSea/PointSea_hybrid_full.py` (+ isolated `HybridDeps*`) | Dense PointMap 4ch + hybrid modules | 64,070,669 | all batch BN | currently resuming from epoch 7 |
| official 25bd30c PointSea old-trainer baseline | Official `models_PointSea/PointSea.py` from `czvvd/SVDFormer_PointSea` commit `25bd30c` | official 3ch depth `PCViews_Real`, official Chamfer3D | 64,061,705 | official BN, no set_bn_batch | waiting behind hybrid (`full64m_official25bd30_queue`) |
| fake `full` (PointSea architecture + dense) | **removed** | — | — | — | code deleted; historical artifacts only |
| small `PointSea` / `dilated` | **removed** | — | — | — | code deleted; historical artifacts only |
| bd7c6e8 pytorch3d PointSea | **removed** | — | — | — | clone and queue code deleted |

## Notes

- Hybrid still needs PointSea-derived helper classes (FeatureExtractor, SDG,
  SDG_l, local_encoder, `_load_scaled_resnet`). These are isolated in
  `HybridDepsFull.py`, `HybridDepsSmall.py`, `HybridDepsCommon.py`; they are not
  standalone PointSea baselines and their behavior/parameter counts are unchanged.
- The official baseline uses `models_PointSea/PointSea.py` from the official
  clone only, never the removed fork model.
- Historical fake PointSea outputs/reports may remain on disk but no code can
  launch them.
