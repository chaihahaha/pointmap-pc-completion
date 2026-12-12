#!/usr/bin/env python3
"""Fair checkpoint evaluation with an explicit split and both CD conventions.

Examples:
  # CPU, held-out half at the training batch size (BN uses batch statistics)
  python scripts/eval_checkpoint.py --method pointsea --model small \
      --weights .../ckpt-best.pth --split test --val_ratio 0.5 \
      --batch_size 12 --device cpu

  # all 800 val, dense with 3 stochastic projections
  python scripts/eval_checkpoint.py --method dense_pointmap --model small \
      --weights .../ckpt-best.pth --split all --repeats 3 --device cuda

Important: the image BN uses batch statistics (`track_running_stats=False`), so
the metric depends on the evaluation batch size.  Use the same batch size as the
training/validation run for a like-for-like comparison (the original runs used
12).  The 800 Completion3D val shapes are split stratified by category with a
fixed seed; checkpoints selected on all 800 are not unbiased on the test half.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True,
                    choices=['pointsea', 'pointmap', 'dense_pointmap', 'geom_pointmap'])
    ap.add_argument('--model', default='small', choices=['small', 'full', 'dilated'])
    ap.add_argument('--weights', required=True)
    ap.add_argument('--split', default='all', choices=['all', 'val', 'test'])
    ap.add_argument('--val_ratio', type=float, default=0.5)
    ap.add_argument('--split_seed', type=int, default=0)
    ap.add_argument('--batch_size', type=int, default=1,
                    help='use 12 to match the original training/validation BN statistics')
    ap.add_argument('--repeats', type=int, default=1,
                    help='repeat stochastic dense projections (pointsea: forced 1)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--view_channels', type=int, default=None, choices=[3, 4])
    ap.add_argument('--out', default=None)
    return ap.parse_args()


def _set_cpu_env_and_patch():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    import scripts.cpu_pointnet2 as cpu
    cpu.patch()
    return torch


def main():
    args = _parse()
    if args.device == 'cpu':
        torch = _set_cpu_env_and_patch()
        torch.set_num_threads(max(1, min(32, os.cpu_count() or 1)))
    else:
        import torch

    from config_completion3d import cfg
    cfg.DATASETS.COMPLETION3D.ROOT = '/home/ordhktvu3862/shapenet'
    cfg.CONST.NUM_WORKERS = 0
    cfg.NETWORK.PRETRAINED_IMAGE_ENCODER = False

    if args.view_channels is None:
        if args.method in ('dense_pointmap', 'geom_pointmap'):
            args.view_channels = 4
        elif args.method == 'pointsea':
            args.view_channels = 4 if args.model in ('small', 'dilated') else 3
        else:
            args.view_channels = 3
    cfg.NETWORK.VIEW_CHANNELS = args.view_channels

    import utils.data_loaders
    from utils.loss_utils import calc_cd, calc_dcd
    from models_PointSea.mv_utils_zs import PCViews_Real
    from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap
    from models_PointSea.mv_utils_geompointmap import PCViews_GeomPointMap

    if args.model == 'small':
        from models_PointSea.PointSea_small import Model
    elif args.model == 'dilated':
        from models_PointSea.PointSea_dilated import Model
    else:
        from models_PointSea.PointSea import Model

    if args.method == 'pointsea':
        render = PCViews_Real(TRANS=-cfg.NETWORK.view_distance)
    elif args.method == 'dense_pointmap':
        render = DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)
    elif args.method == 'geom_pointmap':
        render = PCViews_GeomPointMap(TRANS=-cfg.NETWORK.view_distance)
    else:
        from models_PointSea.mv_utils_pointmap import PCViews_PointMap
        render = PCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)

    device = torch.device(args.device)
    model = Model(cfg)
    ckpt = torch.load(args.weights, map_location='cpu')
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    if missing or unexpected:
        raise RuntimeError(f'checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}')
    model.to(device).eval()

    loader = utils.data_loaders.Completion3DDataLoader(cfg)
    ds = loader.get_dataset(utils.data_loaders.DatasetSubset.TEST)
    val_idx, test_idx = utils.data_loaders.stratified_split_indices(
        ds.file_list, args.val_ratio, args.split_seed)
    if args.split == 'val':
        indices, split_name = val_idx, f'val({len(val_idx)})'
        print('[warning] only unbiased for runs that selected on the val half.')
    elif args.split == 'test':
        indices, split_name = test_idx, f'test({len(test_idx)})'
        print('[warning] the original small checkpoints were selected on all 800; '
              'this test half is not unbiased for them.')
    else:
        indices, split_name = list(range(len(ds))), f'all({len(ds)})'
    if args.limit:
        indices = indices[:args.limit]

    subset = torch.utils.data.Subset(ds, indices)
    dl = torch.utils.data.DataLoader(
        subset, batch_size=args.batch_size, num_workers=0,
        collate_fn=utils.data_loaders.collate_fn, shuffle=False)

    repeats = 1 if args.method == 'pointsea' else max(1, args.repeats)
    per_repeat = [[] for _ in range(repeats)]
    per_cat = {}
    rows = []

    from tqdm import tqdm
    with torch.no_grad():
        for batch_idx, (tid, mid, data) in enumerate(tqdm(dl, desc=f'{args.method}/{args.model} {split_name}')):
            partial = data['partial_cloud'].float().to(device)
            gt = data['gtcloud'].float().to(device)
            b = partial.size(0)
            metric_sum = torch.zeros(b, 4, device=device)
            for r in range(repeats):
                if repeats > 1:
                    seed = args.seed * 100000 + batch_idx * 100 + r
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                if args.method in ('dense_pointmap', 'geom_pointmap'):
                    pm, mask = render.get_dense_pointmap(partial)
                    view = torch.cat([pm, mask], 1)
                elif args.method == 'pointmap':
                    view = render.get_pointmap(partial)
                else:
                    img = render.get_img(partial)
                    view = torch.cat(
                        [img, torch.ones(img.size(0), 1, img.size(2), img.size(3),
                                         device=device)], 1) if args.view_channels == 4 else img
                pred = model(partial, view)[-1]
                cdl1, cdl2, f1 = calc_cd(pred, gt, calc_f1=True)
                dcd, _, _ = calc_dcd(pred, gt)
                r_sum = torch.stack([cdl1 * 1e3, cdl2 * 1e3, dcd, f1], dim=1)
                per_repeat[r].append([r_sum[:, j].mean().item() for j in range(4)])
                metric_sum += r_sum
            metric_sum /= repeats
            for i in range(b):
                m = [metric_sum[i, j].item() for j in range(4)]
                per_cat.setdefault(tid[i], []).append(m)
                rows.append([indices[batch_idx * args.batch_size + i], tid[i], mid[i], *m])

    def agg(vals):
        a = np.asarray(vals, dtype=np.float64)
        return [float(a[:, i].mean()) for i in range(4)]

    keys = ['CD_L1_x1000', 'CD_L2_x1000', 'DCD', 'F1']
    overall = agg([m for rr in per_repeat for m in rr])
    repeat_overall = [agg(rr) for rr in per_repeat]
    summary = {
        'method': args.method, 'model': args.model, 'weights': args.weights,
        'split': args.split, 'split_name': split_name, 'n': len(indices),
        'batch_size': args.batch_size, 'repeats': repeats,
        'view_channels': args.view_channels,
        'overall': dict(zip(keys, overall)),
        'per_repeat': [dict(zip(keys, x)) for x in repeat_overall],
        'per_category': {k: dict(zip(keys, agg(v))) for k, v in sorted(per_cat.items())},
    }
    print(json.dumps(summary, indent=2))

    out = args.out or os.path.join(
        _ROOT, 'results',
        f'eval_{args.method}_{args.model}_{args.split}_bs{args.batch_size}_seed{args.seed}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    with open(out.replace('.json', '.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['idx', 'taxonomy_id', 'model_id', *keys])
        w.writerows(rows)
    print('saved', out, out.replace('.json', '.csv'))


if __name__ == '__main__':
    main()
