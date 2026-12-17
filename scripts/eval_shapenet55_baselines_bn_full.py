#!/usr/bin/env python3
"""Full official-test evaluation of PointSea/Dense with the consistent batch-BN protocol."""
import os, sys, json
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_shapenet55 as T
from config_55 import cfg
cfg.DATASETS.SHAPENET55.COMPLETE_POINTS_PATH='/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55/shapenet_pc/%s'
cfg.DATASETS.SHAPENET55.CATEGORY_FILE_PATH='/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55'
cfg.DATASETS.SHAPENET55.N_POINTS=2048; cfg.CONST.NUM_WORKERS=0
cfg.NETWORK.step1=4; cfg.NETWORK.step2=8; cfg.NETWORK.merge_points=256; cfg.NETWORK.local_points=512
cfg.NETWORK.view_distance=1.5; cfg.NETWORK.VIEW_CHANNELS=4; cfg.NETWORK.OUTPUT_STRIDE=32; cfg.NETWORK.DILATION=1
import utils.data_loaders
from models_PointSea.PointSea_small import Model
from models_PointSea.mv_utils_zs import PCViews_Real
from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap
loader=utils.data_loaders.ShapeNet55DataLoader(cfg); ds=loader.get_dataset(utils.data_loaders.DatasetSubset.TEST)
dl=torch.utils.data.DataLoader(ds,batch_size=12,num_workers=0,collate_fn=utils.data_loaders.collate_fn_55,pin_memory=True,shuffle=False)
cases=[('PointSea','shapenet55_small_fair_pointsea/2026-12-14T12-57-39.469331/checkpoints/ckpt-best.pth','pointsea'),
       ('Dense','shapenet55_small_fair_dense_pointmap/2026-12-15T09-13-03.600585/checkpoints/ckpt-best.pth','dense_pointmap')]
out={'protocol':'batch_bn','subset':'full 10518','modes':['easy','median','hard']}
for name,path,method in cases:
    model=Model(cfg).cuda(); ck=torch.load(path,map_location='cpu'); model.load_state_dict(ck['model']); T.set_bn_batch(model); model.eval()
    render=PCViews_Real(TRANS=-cfg.NETWORK.view_distance) if method=='pointsea' else DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)
    with torch.no_grad():
        res=T.evaluate_test(cfg,model,dl,render,method,['easy','median','hard'],limit=0)
    modes={m:res[m]['overall'] for m in res}
    avg={k:float(np.mean([modes[m][k] for m in modes])) for k in ['CD_L1','CD_L2','DCD','F1']}
    out[name]={'modes':modes,'avg':avg}
    print('FULL_BATCH_BN',name,{k:round(v,4) for k,v in avg.items()},{m:{k:round(v,4) for k,v in modes[m].items()} for m in modes},flush=True)
    json.dump(out,open('reports/shapenet55_full_baselines_bn.json','w'),indent=2)
    del model; torch.cuda.empty_cache()
print('saved reports/shapenet55_full_baselines_bn.json')
