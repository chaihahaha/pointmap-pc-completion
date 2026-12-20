# Official 25bd30c PointSea ShapeNet55 baseline (replaces bd7c6e8 fork path)

## Method name (quoted)

"czvvd_SVDFormer_PointSea_25bd30c_ShapeNet55_main_55_core_train_55_core_eval_55_core_test_55_SVDFormer_trainer__model_import_swapped_to_official_models_PointSea_PointSea_64.061705M_Chamfer3D_halfCD_no_pytorch3d_imageBN_default__view_path_PCViews_1ch_to_official_PointSea_PCViews_Real_3ch_unsqueeze_removed__network_config_changed_from_official_step1_2_step2_4_merge1024_local1024_to_step1_4_step2_8_merge256_local512_output8192__run_config_batch16_to_8_epochs300_to_30_device0_outputdir__AdamW_wd5e-4_lr1e-4_StepLR2_gamma0.98_warmup300_DataParallel__train_all_no_heldout__official_test_as_val_easy_8crops_valbatch2__original_BN_no_set_bn_batch__squaredCD_seed1__final_old_test_net_all3__no_dense_no_normals_no_aux_no_hybrid"

## Source

- `git clone https://github.com/czvvd/SVDFormer_PointSea.git`
- commit **`25bd30c5572442b33160e78023567866c6ed42fc`** (2025-10-16)
- clean run clone: `original_repos/czvvd_25bd30_pointsea_oldtrainer`
- official PointSea model file **unchanged**:
  `models_PointSea/PointSea.py` sha256
  `e4a91350a37333158dce53918db0dee95fbfe1348000e5cddb733b1da3c69d78`;
  64,061,705 params at step1=4/step2=8/merge=256/local=512.
- **No pytorch3d**: this uses official `metrics.CD.chamfer3D.dist_chamfer_3D.chamfer_3DDist`
  (Ninja is installed in the pointattn env; Chamfer3D JIT loads successfully).
- PointSea model file diff lines: **0**.

## Adaptations from the official SVDFormer trainer (all named above)

1. `core/train_55.py`, `core/eval_55.py`, `core/test_55.py` import
   `models_PointSea.PointSea.Model` instead of `models.SVDFormer.Model`.
2. Their view renderer is switched from official SVDFormer's **1-channel**
   `models.model_utils.PCViews` to official PointSea's **3-channel**
   `models_PointSea.mv_utils_zs.PCViews_Real`; the `torch.unsqueeze(...,1)` is
   removed (PointSea's `ResEncoder` consumes 3 channels). This is an input
   pipeline adaptation, not a model-code change.
3. `config_55.py`: step1 2→4, step2 4→8, merge_points 1024→256,
   local_points 1024→512 (needed for 64,061,705 params / 8192-point output);
   batch_size 16→8, N_EPOCHS 300→30, device `'0,1'`→`'0'`, output path.
4. Final all-mode evaluation via old `core/test_55.test_net` after training.
5. **No PointSea network code change**; no pytorch3d, no dense, no normals, no
   aux, no FPN/cross/gating/hybrid modules.

## Unchanged official trainer behavior

AdamW, weight decay 0.0005, lr 1e-4, StepLR step 2 / gamma 0.98, warmup 300,
DataParallel, all train shapes (no held-out), official ShapeNet55 test as
validation every epoch (mode easy, 8 crops, val batch 2), official BN behavior
(no `set_bn_batch`), squared CD, seed 1.

## Queue

- Current hybrid resume (`full64m_hybrid_resume`) is running; the official
  PointSea watcher `full64m_official25bd30_queue` waits for it to finish.
- Logs: `logs/czvvd_25bd30_pointsea_queue_after_hybrid_resume.log`.
- The old bd7c6e8 pytorch3d path and its queue scripts have been removed.
