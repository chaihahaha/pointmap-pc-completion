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

## 2026-12-19 appended: old-code PointSea baseline (user-approved bd7c6e8 path)

Quoted method name:

"bd7c6e8_ShapeNet55_main_55_core_train_55_core_eval_55_core_test_55_original_SVDFormer_trainer__model_import_swapped_to_models_PointSea_PointSea_64.061705M__view_renderer_PCViews_1ch_to_PointSea_PCViews_Real_3ch_unsqueeze_removed_in_train_eval_test__network_config_changed_from_step1_2_step2_4_merge1024_local1024_to_step1_4_step2_8_merge256_local512_output8192__run_config_batch16_to_8_epochs300_to_30_device0_outputdir__AdamW_wd5e-4_lr1e-4_StepLR2_gamma0.98_warmup300_DataParallel__train_all_no_heldout__official_ShapeNet55_test_as_val_mode_easy_8crops_valbatch2__original_BN_running__squaredCD_seed1__final_old_test_net_all_3_modes__no_dense_no_normals_no_aux_no_hybrid"

- Clean clone `original_repos/fork_bd7c6e8_pointsea`; PointSea model code byte-identical to `bd7c6e8`; 64,061,705 params.
- 4 files changed, 20 lines: model imports, view path, config; no network code diff.
- Queue: after current `full64m_pair`, watcher `full64m_bd7c6e8_queue` runs preflight, 30 epochs, final all-3-mode test.
- This is the **only** approved old-fork baseline; prior small/10ep "PointSea" results are explicitly retracted as non-reference.
