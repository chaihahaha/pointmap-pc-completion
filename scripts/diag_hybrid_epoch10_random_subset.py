import os,sys,json,torch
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
g=torch.Generator().manual_seed(123); idx=torch.randperm(len(ds),generator=g)[:512].tolist()
sub=torch.utils.data.Subset(ds,idx)
dl=torch.utils.data.DataLoader(sub,batch_size=12,num_workers=0,collate_fn=utils.data_loaders.collate_fn_55,pin_memory=True,shuffle=False)
model=Model(cfg).cuda().eval(); ck=torch.load('shapenet55_hybrid_fair_dense_pointmap/2026-12-16T08-22-34.944116/checkpoints/ckpt-epoch10.pth',map_location='cpu'); model.load_state_dict(ck['model'])
render=DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)
res=T.evaluate_test(cfg,model,dl,render,'dense_pointmap',['easy','median','hard'],limit=512)
avg={k:sum(res[m]['overall'][k] for m in res)/3 for k in ['CD_L1','CD_L2','DCD','F1']}
print('RANDOM512', {k:round(v,4) for k,v in avg.items()}, {m:{k:round(v,4) for k,v in res[m]['overall'].items()} for m in res})
json.dump({'subset':'random512_seed123','idx':idx,'result':{m:res[m]['overall'] for m in res},'avg':avg},open('results/hybrid_epoch10_random512.json','w'),indent=2)
