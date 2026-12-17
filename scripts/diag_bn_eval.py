import os,sys,torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_shapenet55 as T
from config_55 import cfg
cfg.DATASETS.SHAPENET55.COMPLETE_POINTS_PATH='/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55/shapenet_pc/%s'
cfg.DATASETS.SHAPENET55.CATEGORY_FILE_PATH='/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55'
cfg.DATASETS.SHAPENET55.N_POINTS=2048; cfg.CONST.NUM_WORKERS=0
cfg.NETWORK.step1=4; cfg.NETWORK.step2=8; cfg.NETWORK.merge_points=256; cfg.NETWORK.local_points=512
cfg.NETWORK.view_distance=1.5; cfg.NETWORK.VIEW_CHANNELS=4
import utils.data_loaders
from models_PointSea.PointSea_small import Model as Small
from models_PointSea.PointSea_hybrid import Model as Hybrid
from models_PointSea.mv_utils_zs import PCViews_Real
from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap
loader=utils.data_loaders.ShapeNet55DataLoader(cfg); tr=loader.get_dataset(utils.data_loaders.DatasetSubset.TRAIN)
val_idx,_=utils.data_loaders.stratified_split_indices(tr.file_list,0.1,0)
vl=torch.utils.data.DataLoader(torch.utils.data.Subset(tr,val_idx),batch_size=12,num_workers=0,collate_fn=utils.data_loaders.collate_fn_55,pin_memory=True,shuffle=False)
cases=[('hybrid_epoch10','shapenet55_hybrid_fair_dense_pointmap/2026-12-16T08-22-34.944116/checkpoints/ckpt-epoch10.pth','hybrid','dense_pointmap'),
       ('pointsea_best','shapenet55_small_fair_pointsea/2026-12-14T12-57-39.469331/checkpoints/ckpt-best.pth','small','pointsea'),
       ('dense_best','shapenet55_small_fair_dense_pointmap/2026-12-15T09-13-03.600585/checkpoints/ckpt-best.pth','small','dense_pointmap')]
for name,path,kind,method in cases:
    cfg.NETWORK.OUTPUT_STRIDE=16 if kind=='hybrid' else 32; cfg.NETWORK.DILATION=2 if kind=='hybrid' else 1
    model=(Hybrid(cfg) if kind=='hybrid' else Small(cfg)).cuda().eval(); ck=torch.load(path,map_location='cpu'); model.load_state_dict(ck['model'])
    render=PCViews_Real(TRANS=-cfg.NETWORK.view_distance) if method=='pointsea' else DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)
    with torch.no_grad():
        m,_=T.eval_one_pass(cfg,model,vl,render,method,0.25,T.CHOICES[0],desc=f'{name}-eval'); print(name,'default eval val CD_L2',m.avg()[1],flush=True)
        for mod in model.modules():
            if isinstance(mod,torch.nn.BatchNorm1d): mod.track_running_stats=False
        m,_=T.eval_one_pass(cfg,model,vl,render,method,0.25,T.CHOICES[0],desc=f'{name}-bnfalse'); print(name,'BNfalse eval val CD_L2',m.avg()[1],flush=True)
    del model; torch.cuda.empty_cache()
