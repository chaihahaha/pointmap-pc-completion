import os, sys, json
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
from models_PointSea.PointSea_small import Model as SmallModel
from models_PointSea.PointSea_hybrid import Model as HybridModel
from models_PointSea.mv_utils_zs import PCViews_Real
from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap
loader=utils.data_loaders.ShapeNet55DataLoader(cfg); ds=loader.get_dataset(utils.data_loaders.DatasetSubset.TEST)
dl=torch.utils.data.DataLoader(ds,batch_size=12,num_workers=0,collate_fn=utils.data_loaders.collate_fn_55,pin_memory=True,shuffle=False)
cases=[('hybrid_epoch10','shapenet55_hybrid_fair_dense_pointmap/2026-12-16T08-22-34.944116/checkpoints/ckpt-epoch10.pth','hybrid','dense_pointmap'),
       ('pointsea','shapenet55_small_fair_pointsea/2026-12-14T12-57-39.469331/checkpoints/ckpt-best.pth','small','pointsea'),
       ('dense','shapenet55_small_fair_dense_pointmap/2026-12-15T09-13-03.600585/checkpoints/ckpt-best.pth','small','dense_pointmap')]
out={}
for name,path,kind,method in cases:
    cfg.NETWORK.OUTPUT_STRIDE=16 if kind=='hybrid' else 32
    cfg.NETWORK.DILATION=2 if kind=='hybrid' else 1
    model=(HybridModel(cfg) if kind=='hybrid' else SmallModel(cfg)).cuda().eval()
    ck=torch.load(path,map_location='cpu'); model.load_state_dict(ck['model'])
    render=PCViews_Real(TRANS=-cfg.NETWORK.view_distance) if method=='pointsea' else DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)
    rows=[]
    with torch.no_grad():
        for ci,choice in enumerate(T.CHOICES):
            m,_=T.eval_one_pass(cfg,model,dl,render,method,T.CROP_RATIO['easy'],choice,limit=256,desc=f'{name}-easy')
            rows.append({'choice':ci,'CD_L2':m.avg()[1],'CD_L1':m.avg()[0],'DCD':m.avg()[2],'F1':m.avg()[3]})
    out[name]=rows
    print('\n',name); [print(r) for r in rows]; print('avg',sum(r['CD_L2'] for r in rows)/8)
    del model; torch.cuda.empty_cache()
json.dump(out,open('results/hybrid_epoch10_per_choice.json','w'),indent=2)
