import os,sys,torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_shapenet55 as T
from config_55 import cfg
cfg.DATASETS.SHAPENET55.COMPLETE_POINTS_PATH='/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55/shapenet_pc/%s'
cfg.DATASETS.SHAPENET55.CATEGORY_FILE_PATH='/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55'
cfg.DATASETS.SHAPENET55.N_POINTS=2048; cfg.CONST.NUM_WORKERS=0
cfg.NETWORK.step1=4; cfg.NETWORK.step2=8; cfg.NETWORK.merge_points=256; cfg.NETWORK.local_points=512; cfg.NETWORK.view_distance=1.5; cfg.NETWORK.VIEW_CHANNELS=4; cfg.NETWORK.OUTPUT_STRIDE=16; cfg.NETWORK.DILATION=2
import utils.data_loaders
from models_PointSea.PointSea_hybrid import Model
from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap
loader=utils.data_loaders.ShapeNet55DataLoader(cfg); tr=loader.get_dataset(utils.data_loaders.DatasetSubset.TRAIN); te=loader.get_dataset(utils.data_loaders.DatasetSubset.TEST)
val_idx,_=utils.data_loaders.stratified_split_indices(tr.file_list,0.1,0)
def dl(ds,idx=None,limit=None):
    if idx is not None: ds=torch.utils.data.Subset(ds,idx)
    return torch.utils.data.DataLoader(ds,batch_size=12,num_workers=0,collate_fn=utils.data_loaders.collate_fn_55,pin_memory=True,shuffle=False)
model=Model(cfg).cuda(); ck=torch.load('shapenet55_hybrid_fair_dense_pointmap/2026-12-16T08-22-34.944116/checkpoints/ckpt-epoch10.pth',map_location='cpu'); model.load_state_dict(ck['model'])
for m in model.modules():
    if isinstance(m,(torch.nn.BatchNorm1d,torch.nn.BatchNorm2d)):
        m.track_running_stats=False; m.running_mean=None; m.running_var=None; m.num_batches_tracked=None
model.eval(); render=DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)
with torch.no_grad():
    mva,_=T.eval_one_pass(cfg,model,dl(tr,val_idx),render,'dense_pointmap',0.25,T.CHOICES[0],desc='val-batchbn'); print('VAL_BATCH_BN',mva.avg(),flush=True)
    res=T.evaluate_test(cfg,model,dl(te),render,'dense_pointmap',['easy','median','hard'],limit=256)
avg={k:sum(res[m]['overall'][k] for m in res)/3 for k in ['CD_L1','CD_L2','DCD','F1']}
print('TEST_BATCH_BN',{k:round(v,4) for k,v in avg.items()},{m:{k:round(v,4) for k,v in res[m]['overall'].items()} for m in res})
