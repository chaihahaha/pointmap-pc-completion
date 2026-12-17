import os,sys,copy,torch,torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_shapenet55 as T
from config_55 import cfg
cfg.DATASETS.SHAPENET55.COMPLETE_POINTS_PATH='/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55/shapenet_pc/%s'
cfg.DATASETS.SHAPENET55.CATEGORY_FILE_PATH='/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55'
cfg.DATASETS.SHAPENET55.N_POINTS=2048; cfg.CONST.NUM_WORKERS=0
cfg.NETWORK.step1=4; cfg.NETWORK.step2=8; cfg.NETWORK.merge_points=256; cfg.NETWORK.local_points=512
cfg.NETWORK.view_distance=1.5; cfg.NETWORK.VIEW_CHANNELS=4; cfg.NETWORK.OUTPUT_STRIDE=16; cfg.NETWORK.DILATION=2
import utils.data_loaders
from models_PointSea.PointSea_hybrid import Model
from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap
loader=utils.data_loaders.ShapeNet55DataLoader(cfg); ds=loader.get_dataset(utils.data_loaders.DatasetSubset.TEST)
dl=torch.utils.data.DataLoader(ds,batch_size=12,num_workers=0,collate_fn=utils.data_loaders.collate_fn_55,pin_memory=True,shuffle=False)
ckpt='shapenet55_hybrid_fair_dense_pointmap/2026-12-16T08-22-34.944116/checkpoints/ckpt-epoch10.pth'
render=DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)
class BypassFusion(nn.Module):
    def forward(self, local_feat, *args, **kwargs): return local_feat
class BypassGated(nn.Module):
    def forward(self, x, mask): return x
def set_bn_batch(model):
    for m in model.modules():
        if isinstance(m,(nn.BatchNorm1d,nn.BatchNorm2d)):
            m.track_running_stats=False; m.running_mean=None; m.running_var=None; m.num_batches_tracked=None
def run(name, no_normals=False, no_fusion=False, no_gated=False):
    model=Model(cfg).cuda(); ck=torch.load(ckpt,map_location='cpu'); model.load_state_dict(ck['model']); set_bn_batch(model)
    if no_fusion: model.fusion=BypassFusion()
    if no_normals:
        orig=model.encoder.augment_depth
        def aug(depth, _orig=orig):
            da,occ=_orig(depth); da=da.clone(); da[:,4:]=0; return da,occ
        model.encoder.augment_depth=aug
    if no_gated: model.encoder.img_feature_extractor.net.gated=BypassGated()
    model.eval()
    with torch.no_grad():
        res=T.evaluate_test(cfg,model,dl,render,'dense_pointmap',['easy','median','hard'],limit=256)
    avg={k:sum(res[m]['overall'][k] for m in res)/3 for k in ['CD_L1','CD_L2','DCD','F1']}
    print('ABL',name,{k:round(v,4) for k,v in avg.items()}, {m:{k:round(v,4) for k,v in res[m]['overall'].items()} for m in res},flush=True)
    del model; torch.cuda.empty_cache()
for name,kw in [('base',{}),('no_fusion',{'no_fusion':True}),('no_normals',{'no_normals':True}),('no_gated',{'no_gated':True}),('no_fusion_normals_gated',{'no_fusion':True,'no_normals':True,'no_gated':True})]:
    run(name,**kw)
