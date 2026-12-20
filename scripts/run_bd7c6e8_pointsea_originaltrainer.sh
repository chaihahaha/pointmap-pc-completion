#!/bin/bash
set -euo pipefail
ROOT=/home/ordhktvu3862/SVDFormer_PointSea
CLONE="$ROOT/original_repos/fork_bd7c6e8_pointsea"
cd "$CLONE"
source /home/ordhktvu3862/miniconda3/etc/profile.d/conda.sh
conda activate pointattn
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
METHOD_NAME='"bd7c6e8_ShapeNet55_main_55_core_train_55_core_eval_55_core_test_55_original_SVDFormer_trainer__model_import_swapped_to_bd7c6e8_models_PointSea_PointSea_64.061705M_forkmodel_with_pytorch3d_knn_halfCD_and_imageBN_trackfalse_vs_official_25bd30c__view_renderer_PCViews_1ch_to_PointSea_PCViews_Real_3ch_unsqueeze_removed_in_train_eval_test__network_config_changed_from_step1_2_step2_4_merge1024_local1024_to_step1_4_step2_8_merge256_local512_output8192__run_config_batch16_to_8_epochs300_to_30_device0_outputdir__AdamW_wd5e-4_lr1e-4_StepLR2_gamma0.98_warmup300_DataParallel__train_all_no_heldout__official_ShapeNet55_test_as_val_mode_easy_8crops_valbatch2__old_trainer_BN_untouched_imageBN_trackfalse_from_fork_pointsea_and_pointBN_running__squaredCD_seed1__final_old_test_net_all_3_modes__no_dense_no_normals_no_aux_no_hybrid"'
echo "METHOD_NAME=$METHOD_NAME"
echo "START_OLD_CODE_POINTSEA $(date)"
python preflight_pointsea.py
echo "PREFLIGHT_DONE $(date)"
python -u main_55.py
echo "TRAIN_DONE $(date)"
BEST=$(python - <<'PY'
import glob, os
from config_55 import cfg
print(sorted(glob.glob(os.path.join(cfg.DIR.OUT_PATH, '*', 'checkpoints', 'ckpt-best.pth')), key=os.path.getmtime)[-1])
PY
)
echo "BEST_CKPT=$BEST"
python final_test_all_modes.py
echo "FINAL_TEST_DONE $(date)"
