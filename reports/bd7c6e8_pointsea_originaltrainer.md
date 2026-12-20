> **DEPRECATED (2026-12-20):** this queued path used the bd7c6e8 fork'
> PointSea, which is modified relative to official PointSea (pytorch3d half-CD,
> image-BN track false). It is **not** the official PointSea model and must not
> be used to reproduce original PointSea. Superseded by
> `reports/czvvd_25bd30c_pointsea_originaltrainer.md` (official model).
> The queue scripts were removed.

# `bd7c6e8` old-code PointSea ShapeNet55 baseline

## Method name (quoted; use this exact string)

"bd7c6e8_ShapeNet55_main_55_core_train_55_core_eval_55_core_test_55_original_SVDFormer_trainer__model_import_swapped_to_bd7c6e8_models_PointSea_PointSea_64.061705M_forkmodel_with_pytorch3d_knn_halfCD_and_imageBN_trackfalse_vs_official_25bd30c__view_renderer_PCViews_1ch_to_PointSea_PCViews_Real_3ch_unsqueeze_removed_in_train_eval_test__network_config_changed_from_step1_2_step2_4_merge1024_local1024_to_step1_4_step2_8_merge256_local512_output8192__run_config_batch16_to_8_epochs300_to_30_device0_outputdir__AdamW_wd5e-4_lr1e-4_StepLR2_gamma0.98_warmup300_DataParallel__train_all_no_heldout__official_ShapeNet55_test_as_val_mode_easy_8crops_valbatch2__old_trainer_BN_untouched_imageBN_trackfalse_from_fork_pointsea_and_pointBN_running__squaredCD_seed1__final_old_test_net_all_3_modes__no_dense_no_normals_no_aux_no_hybrid"

## Codebase

- Clean clone of this fork at **`bd7c6e8`** (initial commit):
  `original_repos/fork_bd7c6e8_pointsea`.
- The PointSea model file is bd7c6e8's file, untouched by this run:
  `models_PointSea/PointSea.py` sha256
  `0201bfb0e193f6659e1ed75f08f11b1dfe68a57a2da5517e3c0cf0f87abb0dc5`,
  identical to `git show bd7c6e8:models_PointSea/PointSea.py`.
- **Important audit finding:** bd7c6e8's PointSea is NOT byte-identical to the
  official repo (`czvvd/SVDFormer_PointSea` commit 25bd30c) PointSea:
  - bd7c6e8 uses `pytorch3d.knn_points` for the SDG half-CD; official uses
    `metrics.CD.chamfer3D.dist_chamfer_3D.chamfer_3DDist` (Chamfer-3D).
  - bd7c6e8 sets image `BatchNorm2d.track_running_stats = False`; official does
    not have that loop.
  - Both have 64,061,705 params at step1=4/step2=8/merge=256/local=512.
  - This run follows the user's bd7c6e8 instruction, so it uses the bd7c6e8
    model; it is **not** the official 25bd30c PointSea model. The quoted method
    name records this. Official PointSea would require Chamfer3D JIT (Ninja
    missing in the current env) and would not be the bd7c6e8 file.
- Parameter count at the chosen network config: **64,061,705**.
- No 4-channel/ones, no dense pointmap, no normals, no FPN, no cross-attention,
  no mask gating, no aux loss, no hybrid modules.

## Exact adaptations (all are in the quoted method name)

1. **Model import**: `core/train_55.py`, `core/eval_55.py`, `core/test_55.py`
   import `models_PointSea.PointSea.Model` instead of `models.SVDFormer.Model`.
2. **View path**: those three files replace SVDFormer's 1-channel
   `models.model_utils.PCViews` with PointSea's **3-channel**
   `models_PointSea.mv_utils_zs.PCViews_Real`; the `torch.unsqueeze(...,1)` in
   `core/train_55.py` / `core/eval_55.py` / `core/test_55.py` is removed because
   PointSea's `ResEncoder` expects 3-channel depth (SVDFormer's own image encoder
   consumed 1-channel depth). This is an input-pipeline change required to run
   PointSea, not a network change.
3. **Network config** (`config_55.py`): `step1 2→4`, `step2 4→8`,
   `merge_points 1024→256`, `local_points 1024→512` (to reach 64,061,705 params
   and 8192-point output, matching the 64M pair).
4. **Run config** (`config_55.py`): `batch_size 16→8`, `N_EPOCHS 300→30`,
   `CONST.DEVICE '0,1'→'0'`, output path set to the clone's `runs/`.
5. **Final evaluation add-on**: after training, `final_test_all_modes.py` runs
   the old `core/test_55.test_net` on the saved best checkpoint for easy, median,
   and hard. Training itself still uses the old trainer's easy-mode official test
   validation every epoch.
6. **Network config changes** are not network code changes; `PointSea.py` is
   byte-identical to `bd7c6e8`.

## Unchanged old-code training protocol

- ShapeNet55, `main_55.py` / `core/train_55.py` SVDFormer trainer.
- All training shapes (`train.txt`), no held-out split.
- Official ShapeNet55 test used as validation every epoch, mode `easy`, 8 fixed
  crops, val batch size 2.
- AdamW, weight decay 0.0005, lr 1e-4, StepLR step 2 / gamma 0.98, warmup 300.
- DataParallel (single visible GPU), squared CD loss (`sqrt=False`), seed 1.
- Original BN behavior (image BN `track_running_stats=False`, point BN running);
  **no** `set_bn_batch`.
- 3-channel depth maps from PointSea `PCViews_Real`, 3 fixed views.
- Final old `test_net` on easy/median/hard after training, using the best
  checkpoint selected by old easy-mode official-test validation.

## Diff

`reports/bd7c6e8_pointsea_oldtrainer_changes.diff` (4 files, 20 lines changed;
PointSea model has 0 diff lines).

## Queue

- Current `full64m_pair` continues unchanged (full dense control + hybrid).
- Watcher `full64m_bd7c6e8_queue` waits for `full64m_pair` to finish, then runs
  preflight (`preflight_pointsea.py`), the 30-epoch old-code training, and the
  final all-mode test. Logs: `logs/bd7c6e8_pointsea_queue.log`.
- The old trainer validates on the full official test every epoch (10,518 shapes
  × 8 crops, batch 2), so this baseline is expected to be much slower than the
  current held-out-val runs.

## Retraction of earlier small/10-epoch "PointSea" comparisons

All earlier 5.05M / 10-epoch / 30-epoch small "PointSea" results used the fork's
modified trainer, 4-channel depth+ones, and/or batch-BN. **They are not pristine
original 64M PointSea and must not be cited as "previous PointSea baseline" or
as evidence that the hybrid beat original PointSea.** The 5.32M hybrid result
only beat that modified 5.05M small baseline; it did not beat this 64.06M
old-code baseline.
