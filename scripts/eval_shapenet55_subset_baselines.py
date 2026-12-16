#!/usr/bin/env python3
"""Evaluate PointSea/Dense small baselines on the fixed 256-shape official-test subset.

The hybrid trainer uses the same subset at epoch 10 for early stopping.
"""
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_shapenet55 as T
from config_55 import cfg

cfg.DATASETS.SHAPENET55.COMPLETE_POINTS_PATH = '/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55/shapenet_pc/%s'
cfg.DATASETS.SHAPENET55.CATEGORY_FILE_PATH = '/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55'
cfg.DATASETS.SHAPENET55.N_POINTS = 2048
cfg.NETWORK.step1 = 4; cfg.NETWORK.step2 = 8
cfg.NETWORK.merge_points = 256; cfg.NETWORK.local_points = 512
cfg.NETWORK.view_distance = 1.5; cfg.NETWORK.VIEW_CHANNELS = 4
cfg.NETWORK.OUTPUT_STRIDE = 32; cfg.NETWORK.DILATION = 1
cfg.CONST.NUM_WORKERS = 0

import utils.data_loaders
from models_PointSea.PointSea_small import Model
from models_PointSea.mv_utils_zs import PCViews_Real
from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap

loader = utils.data_loaders.ShapeNet55DataLoader(cfg)
test_ds = loader.get_dataset(utils.data_loaders.DatasetSubset.TEST)
test_loader = torch.utils.data.DataLoader(
    test_ds, batch_size=12, num_workers=0,
    collate_fn=utils.data_loaders.collate_fn_55, pin_memory=True, shuffle=False)

checkpoints = {
    'PointSea': 'shapenet55_small_fair_pointsea/2026-12-14T12-57-39.469331/checkpoints/ckpt-best.pth',
    'Dense': 'shapenet55_small_fair_dense_pointmap/2026-12-15T09-13-03.600585/checkpoints/ckpt-best.pth',
}
out = {'subset': 256, 'modes': ['easy', 'median', 'hard']}
for name, ckpt_path in checkpoints.items():
    method = 'pointsea' if name == 'PointSea' else 'dense_pointmap'
    model = Model(cfg).cuda().eval()
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    render = (PCViews_Real(TRANS=-cfg.NETWORK.view_distance) if method == 'pointsea'
              else DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance))
    res = T.evaluate_test(cfg, model, test_loader, render, method,
                          ['easy', 'median', 'hard'], limit=256)
    modes = {m: res[m]['overall'] for m in ['easy', 'median', 'hard']}
    avg = {k: sum(modes[m][k] for m in modes) / 3.0 for k in ['CD_L1', 'CD_L2', 'DCD', 'F1']}
    out[name] = {'modes': modes, 'per_category': {m: res[m]['per_category'] for m in modes}, **avg}
    print(name, {k: round(v, 4) for k, v in avg.items()}, flush=True)
    del model
    torch.cuda.empty_cache()

os.makedirs('reports', exist_ok=True)
with open('reports/shapenet55_test_subset_256_baselines.json', 'w') as f:
    json.dump(out, f, indent=2)
print('saved reports/shapenet55_test_subset_256_baselines.json')
