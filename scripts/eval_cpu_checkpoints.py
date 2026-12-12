#!/usr/bin/env python3
"""Evaluate a small PointSea/Dense checkpoint on CPU with a held-out-friendly protocol.

This is a CPU fallback for environments where CUDA is unavailable.  It uses the
same val split as train_unified.py, but reports both CD-L1 (Euclidean) and
CD-L2 (squared), DCD and F1, and repeats the stochastic dense projection for
several seeds.

Example:
  python scripts/eval_cpu_checkpoints.py --method pointsea --weights ... --seed 0
  python scripts/eval_cpu_checkpoints.py --method dense_pointmap --weights ... --seed 0
"""
import argparse
import csv
import json
import os
import sys

import os as _os
_os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Force CPU: the projectors call .cuda() unconditionally.
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
torch.set_num_threads(max(1, min(32, os.cpu_count() or 1)))

import scripts.cpu_pointnet2 as cpu  # noqa: E402
cpu.patch()

from config_completion3d import cfg  # noqa: E402
from models_PointSea.PointSea_small import Model  # noqa: E402
from models_PointSea.mv_utils_zs import PCViews_Real  # noqa: E402
from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap  # noqa: E402
from utils.average_meter import AverageMeter  # noqa: E402
from utils.loss_utils import calc_cd, calc_dcd  # noqa: E402
import utils.data_loaders  # noqa: E402


def build_render(method):
    if method == 'pointsea':
        return PCViews_Real(TRANS=-cfg.NETWORK.view_distance)
    if method == 'dense_pointmap':
        return DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)
    raise ValueError(method)


def make_view(method, render, partial):
    if method == 'pointsea':
        img = render.get_img(partial)
        return torch.cat([img, torch.ones(img.size(0), 1, img.size(2), img.size(3))], 1)
    pm, mask = render.get_dense_pointmap(partial)
    return torch.cat([pm, mask], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=['pointsea', 'dense_pointmap'])
    ap.add_argument('--weights', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0, help='0 = all 800 val samples')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg.DATASETS.COMPLETION3D.ROOT = '/home/ordhktvu3862/shapenet'
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset_loader = utils.data_loaders.Completion3DDataLoader(cfg)
    ds = dataset_loader.get_dataset(utils.data_loaders.DatasetSubset.TEST)
    dl = torch.utils.data.DataLoader(
        ds, batch_size=1, num_workers=0,
        collate_fn=utils.data_loaders.collate_fn, shuffle=False)

    model = Model(cfg)
    ckpt = torch.load(args.weights, map_location='cpu')
    model.load_state_dict(ckpt['model'])
    model.eval()
    render = build_render(args.method)

    n = len(ds) if args.limit == 0 else min(args.limit, len(ds))
    overall = AverageMeter(['CD_L1', 'CD_L2', 'DCD', 'F1'])
    per_cat = {}
    rows = []

    from tqdm import tqdm
    with torch.no_grad():
        for idx, (tid, mid, data) in enumerate(tqdm(dl, total=n, desc=f'{args.method} seed={args.seed}')):
            if args.limit and idx >= args.limit:
                break
            taxonomy_id = tid[0]
            partial = data['partial_cloud'].float()
            gt = data['gtcloud'].float()

            if args.method == 'dense_pointmap':
                torch.manual_seed(args.seed * 100000 + idx)

            view = make_view(args.method, render, partial)
            pred = model(partial, view)[-1]
            cdl1, cdl2, f1 = calc_cd(pred, gt, calc_f1=True)
            dcd, _, _ = calc_dcd(pred, gt)
            metrics = [cdl1.mean().item() * 1e3, cdl2.mean().item() * 1e3,
                       dcd.mean().item(), f1.mean().item()]
            overall.update(metrics)
            per_cat.setdefault(taxonomy_id, AverageMeter(['CD_L1', 'CD_L2', 'DCD', 'F1'])).update(metrics)
            rows.append([idx, taxonomy_id, mid[0], *metrics])

    summary = {
        'method': args.method,
        'weights': args.weights,
        'seed': args.seed,
        'n': n,
        'overall': dict(zip(overall.items, overall.avg())),
        'per_category': {k: dict(zip(v.items, v.avg())) for k, v in per_cat.items()},
    }
    print(json.dumps(summary, indent=2))
    out = args.out or os.path.join(ROOT, 'results', f'cpu_eval_{args.method}_seed{args.seed}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    csv_path = out.replace('.json', '.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'taxonomy_id', 'model_id', 'CD_L1_x1000', 'CD_L2_x1000', 'DCD', 'F1'])
        w.writerows(rows)
    print('saved', out, csv_path)


if __name__ == '__main__':
    main()
