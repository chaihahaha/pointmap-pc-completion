#!/usr/bin/env python3
"""Fair small-model PointSea / Dense PointMap training on ShapeNet-55.

ShapeNet-55 protocol:
  - complete clouds (8192 points), partials generated online;
  - squared CD loss (``get_loss_PM(..., sqrt=False)``), matching the paper's
    ShapeNet-55 ``ell^2`` convention;
  - official test.txt (10,518 shapes), 8 fixed viewpoints x easy/median/hard
    crops, reported as CD-S/CD-M/CD-H;
  - train/val split is a stratified 90/10 split of train.txt, so the official
    test is never used for checkpoint selection.

This uses the 5.05M ``small`` backbone (the paper's full 64M/400ep model is a
different, much more expensive run).
"""
import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime
from time import time

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
import numpy as np
import torch
from torch.optim.lr_scheduler import StepLR
from tensorboardX import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config_55 import cfg
import utils.data_loaders
import utils.helpers
from utils.average_meter import AverageMeter
from utils.helpers import seprate_point_cloud
from utils.loss_utils import get_loss_PM, calc_cd, calc_dcd
from models.model_utils import fps_subsample
from models_PointSea.PointSea_small import Model as SmallModel
from models_PointSea.PointSea_dilated import Model as DilatedModel
from models_PointSea.PointSea_hybrid import Model as HybridModel
from models_PointSea.PointSea import Model as FullModel
from models_PointSea.PointSea_hybrid_full import Model as HybridFullModel
from models_PointSea.mv_utils_zs import PCViews_Real
from models_PointSea.mv_utils_densepointmap import DensePCViews_PointMap

CROP_RATIO = {'easy': 1 / 4, 'median': 1 / 2, 'hard': 3 / 4}
CHOICES = [torch.Tensor([1, 1, 1]), torch.Tensor([1, 1, -1]),
           torch.Tensor([1, -1, 1]), torch.Tensor([-1, 1, 1]),
           torch.Tensor([-1, -1, 1]), torch.Tensor([-1, 1, -1]),
           torch.Tensor([1, -1, -1]), torch.Tensor([-1, -1, -1])]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', default='pointsea', choices=['pointsea', 'dense_pointmap'])
    ap.add_argument('--model', default='small', choices=['small', 'dilated', 'hybrid', 'full', 'hybrid_full'])
    ap.add_argument('--dilation', type=int, default=1,
                    help='dilation for --model dilated (2/4 = the prior dil2/dil4 experiments)')
    ap.add_argument('--output_stride', type=int, default=32, choices=[8, 16, 32],
                    help='image-encoder output stride; 8 -> 28x28, 16 -> 14x14, 32 -> 7x7 (legacy)')
    ap.add_argument('--data_root', default='/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55/shapenet_pc')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=12)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--val_ratio', type=float, default=0.1)
    ap.add_argument('--split_seed', type=int, default=0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--step1', type=int, default=4)
    ap.add_argument('--step2', type=int, default=8)
    ap.add_argument('--merge_points', type=int, default=256)
    ap.add_argument('--local_points', type=int, default=512)
    ap.add_argument('--view_distance', type=float, default=1.5)
    ap.add_argument('--view_channels', type=int, default=4,
                    help='3 = original 3-channel depth maps; 4 = depth+ones (pointsea) or dense pointmap')
    ap.add_argument('--output_dir', default='shapenet55_small_fair')
    ap.add_argument('--modes', default='easy,median,hard')
    ap.add_argument('--test_limit', type=int, default=0)
    ap.add_argument('--train_limit', type=int, default=0,
                    help='debug: max training batches per epoch (0 = all)')
    ap.add_argument('--hybrid_hidden1', type=int, default=768)
    ap.add_argument('--hybrid_hidden2', type=int, default=512)
    ap.add_argument('--hybrid_fpn_channels', type=int, default=128)
    ap.add_argument('--hybrid_fusion_dim', type=int, default=64)
    ap.add_argument('--aux_weight', type=float, default=0.1,
                    help='weight for the hybrid model pointmap-reconstruction auxiliary loss')
    ap.add_argument('--test_at_epoch', type=int, default=0,
                    help='run a fixed test-subset evaluation after this epoch (0 = disabled)')
    ap.add_argument('--test_at_limit', type=int, default=256,
                    help='number of official-test shapes for the mid-training test')
    ap.add_argument('--early_stop_ratio', type=float, default=1.25,
                    help='stop if mid-training test CD-L2 is worse than the baseline by this ratio')
    ap.add_argument('--baseline_subset_json', default='reports/shapenet55_test_subset_256_baselines_bn.json')
    ap.add_argument('--bn_mode', default='batch', choices=['batch', 'running'],
                    help='batch: force all BN to use batch stats in train/eval (consistent); running: standard running stats')
    ap.add_argument('--resume_ckpt', default='', help='checkpoint to resume (model + optimizer)')
    ap.add_argument('--resume_best_val', type=float, default=0.0)
    ap.add_argument('--resume_best_path', default='')
    ap.add_argument('--resume_best_epoch', type=int, default=0)
    ap.add_argument('--no_pretrained', action='store_true')
    return ap.parse_args()


def build_render(cfg, method):
    if method == 'pointsea':
        return PCViews_Real(TRANS=-cfg.NETWORK.view_distance)
    return DensePCViews_PointMap(TRANS=-cfg.NETWORK.view_distance)


def set_bn_batch(model):
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
            m.num_batches_tracked = None

def make_partial(gt, cfg, crop=None, fixed=None):
    """Generate an incomplete cloud; returns [B,2048,3]."""
    n = gt.size(1)
    if crop is None:
        partial, _ = seprate_point_cloud(
            gt, n, [int(n * 1 / 4), int(n * 3 / 4)], fixed_points=None)
        # seprate_point_cloud already FPS-subsamples list crops to 2048.
        return partial
    num_crop = int(n * crop)
    partial, _ = seprate_point_cloud(gt, n, num_crop, fixed_points=fixed)
    return fps_subsample(partial, cfg.DATASETS.SHAPENET55.N_POINTS)


def make_view(cfg, method, render, partial):
    if method == 'pointsea':
        img = render.get_img(partial)
        if cfg.NETWORK.get('VIEW_CHANNELS', 4) == 4:
            img = torch.cat([img, torch.ones(img.size(0), 1, img.size(2), img.size(3),
                                             device=img.device)], dim=1)
        return img
    pm, mask = render.get_dense_pointmap(partial)
    return torch.cat([pm, mask], dim=1)


def eval_one_pass(cfg, model, loader, render, method, crop_ratio, fixed, limit=0, desc='eval'):
    meters = AverageMeter(['CD_L1', 'CD_L2', 'DCD', 'F1'])
    cat_meters = {}
    n = 0
    with torch.no_grad():
        for tid, mid, data in tqdm(loader, desc=desc, mininterval=10.0, ncols=100):
            gt = data['gtcloud'].cuda(non_blocking=True)
            partial = make_partial(gt, cfg, crop=crop_ratio, fixed=fixed)
            view = make_view(cfg, method, render, partial)
            pred = model(partial, view)[-1]
            cdl1, cdl2, f1 = calc_cd(pred, gt, calc_f1=True)
            dcd, _, _ = calc_dcd(pred, gt)
            b = gt.size(0)
            for i in range(b):
                m = [cdl1[i].item() * 1e3, cdl2[i].item() * 1e3,
                     dcd[i].item(), f1[i].item()]
                meters.update(m)
                cat_meters.setdefault(tid[i], AverageMeter(['CD_L1', 'CD_L2', 'DCD', 'F1'])).update(m)
            n += b
            if limit and n >= limit:
                break
    return meters, cat_meters


def evaluate_val(cfg, model, loader, render, method):
    meters, cats = eval_one_pass(
        cfg, model, loader, render, method,
        CROP_RATIO['easy'], CHOICES[0], desc='val')
    return meters, cats


def evaluate_test(cfg, model, loader, render, method, modes, limit=0):
    results = {}
    for mode in modes:
        meters = AverageMeter(['CD_L1', 'CD_L2', 'DCD', 'F1'])
        cat_meters = {}
        for ci, choice in enumerate(CHOICES):
            m, c = eval_one_pass(
                cfg, model, loader, render, method, CROP_RATIO[mode], choice,
                limit=limit, desc=f'test-{mode}-{ci}')
            for i in range(4):
                meters._sum[i] += m._sum[i]
                meters._count[i] += m._count[i]
            for cat, cm in c.items():
                dst = cat_meters.setdefault(cat, AverageMeter(['CD_L1', 'CD_L2', 'DCD', 'F1']))
                for i in range(4):
                    dst._sum[i] += cm._sum[i]
                    dst._count[i] += cm._count[i]
        results[mode] = {
            'overall': dict(zip(['CD_L1', 'CD_L2', 'DCD', 'F1'], meters.avg())),
            'per_category': {k: dict(zip(['CD_L1', 'CD_L2', 'DCD', 'F1'], v.avg()))
                             for k, v in cat_meters.items()},
        }
    return results


def main():
    args = parse_args()
    cfg.DATASETS.SHAPENET55.COMPLETE_POINTS_PATH = os.path.join(args.data_root, '%s')
    cfg.DATASETS.SHAPENET55.CATEGORY_FILE_PATH = '/home/ordhktvu3862/SVDFormer_PointSea/datasets/ShapeNet55'
    cfg.DATASETS.SHAPENET55.N_POINTS = 2048
    cfg.CONST.NUM_WORKERS = 4
    cfg.NETWORK.step1 = args.step1
    cfg.NETWORK.step2 = args.step2
    cfg.NETWORK.merge_points = args.merge_points
    cfg.NETWORK.local_points = args.local_points
    cfg.NETWORK.view_distance = args.view_distance
    cfg.NETWORK.DILATION = args.dilation
    cfg.NETWORK.OUTPUT_STRIDE = args.output_stride
    cfg.NETWORK.HYBRID_HIDDEN1 = args.hybrid_hidden1
    cfg.NETWORK.HYBRID_HIDDEN2 = args.hybrid_hidden2
    cfg.NETWORK.HYBRID_FPN_CHANNELS = args.hybrid_fpn_channels
    cfg.NETWORK.HYBRID_FUSION_DIM = args.hybrid_fusion_dim
    cfg.NETWORK.VIEW_CHANNELS = args.view_channels
    cfg.NETWORK.PRETRAINED_IMAGE_ENCODER = not args.no_pretrained
    cfg.TRAIN.BATCH_SIZE = args.batch_size
    cfg.TRAIN.N_EPOCHS = args.epochs
    cfg.TRAIN.LEARNING_RATE = args.lr
    cfg.TRAIN.WARMUP_STEPS = 300
    cfg.TRAIN.LR_DECAY_STEP = 2
    cfg.TRAIN.GAMMA = 0.98

    torch.backends.cudnn.benchmark = True
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)

    out_root = f'{args.output_dir}_{args.method}'
    out_dir = os.path.join(out_root, datetime.now().isoformat().replace(':', '-'))
    ckpt_dir = os.path.join(out_dir, 'checkpoints')
    log_dir = os.path.join(out_dir, 'logs')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(format='[%(levelname)s] %(asctime)s %(message)s',
                        level=logging.INFO,
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(os.path.join(log_dir, 'train.log'))])
    train_writer = SummaryWriter(os.path.join(log_dir, 'tensorboard'))

    loader = utils.data_loaders.ShapeNet55DataLoader(cfg)
    train_ds = loader.get_dataset(utils.data_loaders.DatasetSubset.TRAIN)
    test_ds = loader.get_dataset(utils.data_loaders.DatasetSubset.TEST)
    val_idx, _ = utils.data_loaders.stratified_split_indices(
        train_ds.file_list, args.val_ratio, args.split_seed)
    val_set = set(val_idx)
    train_idx = [i for i in range(len(train_ds)) if i not in val_set]
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(train_ds, train_idx),
        batch_size=cfg.TRAIN.BATCH_SIZE, num_workers=cfg.CONST.NUM_WORKERS,
        collate_fn=utils.data_loaders.collate_fn_55, pin_memory=True,
        shuffle=True, drop_last=False)
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(train_ds, val_idx),
        batch_size=cfg.TRAIN.BATCH_SIZE, num_workers=cfg.CONST.NUM_WORKERS // 2,
        collate_fn=utils.data_loaders.collate_fn_55, pin_memory=True,
        shuffle=False)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=cfg.TRAIN.BATCH_SIZE,
        num_workers=cfg.CONST.NUM_WORKERS // 2,
        collate_fn=utils.data_loaders.collate_fn_55, pin_memory=True,
        shuffle=False)
    logging.info('ShapeNet55: train %d / val %d / official test %d',
                 len(train_idx), len(val_idx), len(test_ds))
    logging.info('data_root=%s step1=%d step2=%d merge=%d local=%d view_channels=%d',
                 args.data_root, args.step1, args.step2, args.merge_points,
                 args.local_points, cfg.NETWORK.VIEW_CHANNELS)

    if args.model == 'hybrid_full':
        model = HybridFullModel(cfg).cuda()
    elif args.model == 'full':
        model = FullModel(cfg).cuda()
    elif args.model == 'hybrid':
        model = HybridModel(cfg).cuda()
    elif args.model == 'dilated':
        model = DilatedModel(cfg).cuda()
    else:
        model = SmallModel(cfg).cuda()
    resume_ckpt = None
    if args.resume_ckpt:
        resume_ckpt = torch.load(args.resume_ckpt, map_location='cpu')
        # Checkpoints trained with --bn_mode batch have no BN running stats;
        # switch BN off before loading so strict load_state_dict succeeds.
        if args.bn_mode == 'batch':
            set_bn_batch(model)
        model.load_state_dict(resume_ckpt['model'])
    if args.bn_mode == 'batch':
        set_bn_batch(model)
    render = build_render(cfg, args.method)
    logging.info('params %.2fM, method=%s, model=%s, dilation=%d, output_stride=%d',
                 sum(p.numel() for p in model.parameters()) / 1e6, args.method,
                 args.model, args.dilation, args.output_stride)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                                 lr=cfg.TRAIN.LEARNING_RATE,
                                 weight_decay=cfg.TRAIN.WEIGHT_DECAY,
                                 betas=cfg.TRAIN.BETAS)
    if resume_ckpt is not None:
        optimizer.load_state_dict(resume_ckpt['optimizer'])
    steplr = StepLR(optimizer, step_size=cfg.TRAIN.LR_DECAY_STEP, gamma=cfg.TRAIN.GAMMA)
    start_epoch = 1
    steps = 0
    if resume_ckpt is not None:
        start_epoch = int(resume_ckpt['epoch']) + 1
        # Continue the same step-decay schedule: base lr is the original 1e-4,
        # last_epoch is the epoch already completed.
        steplr.base_lrs = [cfg.TRAIN.LEARNING_RATE for _ in optimizer.param_groups]
        steplr.last_epoch = int(resume_ckpt['epoch'])
        scheduler = steplr
        steps = cfg.TRAIN.WARMUP_STEPS + 1
        logging.info('Resuming from %s at epoch %d; optimizer LR=%s; scheduler=StepLR(last_epoch=%d)',
                     args.resume_ckpt, start_epoch,
                     [g['lr'] for g in optimizer.param_groups], steplr.last_epoch)
    else:
        from utils.schedular import GradualWarmupScheduler
        scheduler = GradualWarmupScheduler(optimizer, multiplier=1,
                                           total_epoch=cfg.TRAIN.WARMUP_STEPS,
                                           after_scheduler=steplr)
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    best_cd_l2 = args.resume_best_val if args.resume_best_val > 0 else float('inf')
    best_epoch = args.resume_best_epoch
    best_path = args.resume_best_path if args.resume_best_path else None
    early_stopped = False

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time()
        model.train()
        total = [0.0, 0.0, 0.0, 0.0]
        n_batches = min(len(train_loader), args.train_limit) if args.train_limit else len(train_loader)
        pbar = tqdm(total=n_batches, desc=f'ShapeNet55 {args.method} epoch {epoch}/{args.epochs}',
                    mininterval=10.0, ncols=100)
        for batch_idx, (tid, mid, data) in enumerate(train_loader):
            if args.train_limit and batch_idx >= args.train_limit:
                break
            gt = data['gtcloud'].cuda(non_blocking=True)
            partial = make_partial(gt, cfg)
            view = make_view(cfg, args.method, render, partial)
            pred = model(partial, view)
            loss, losses = get_loss_PM(pred, partial, gt, sqrt=False)
            aux_loss = getattr(model, 'aux_loss', None)
            total_loss = loss
            if args.aux_weight and aux_loss is not None:
                total_loss = loss + args.aux_weight * aux_loss
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                logging.warning('NaN/Inf loss at batch %d, skip', batch_idx)
                continue
            optimizer.zero_grad()
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                optimizer.zero_grad()
                continue
            optimizer.step()
            for i in range(3):
                total[i] += losses[i].item() * 1e3
            total[3] += total_loss.item() * 1e3
            pbar.update(1)
            if batch_idx % 50 == 0:
                pbar.set_postfix(loss='%.3f' % (loss.item() * 1e3),
                                 parts=['%.2f' % (losses[i].item() * 1e3) for i in range(3)])
            if steps <= cfg.TRAIN.WARMUP_STEPS:
                scheduler.step(); steps += 1
        pbar.close()
        scheduler.step()
        n = max(1, n_batches)
        logging.info('[Epoch %d/%d] time %.1fs losses(cdc,cd1,cd2,total)=%s',
                     epoch, args.epochs, time() - epoch_start,
                     ['%.4f' % (total[i] / n) for i in range(4)])
        train_writer.add_scalar('train/cdc', total[0] / n, epoch)
        train_writer.add_scalar('train/cd1', total[1] / n, epoch)
        train_writer.add_scalar('train/cd2', total[2] / n, epoch)

        model.eval()
        val_meters, _ = evaluate_val(cfg, model, val_loader, render, args.method)
        model.train()
        val = dict(zip(['CD_L1', 'CD_L2', 'DCD', 'F1'], val_meters.avg()))
        logging.info('[Val %d] CD_L1 %.4f CD_L2 %.4f DCD %.4f F1 %.4f',
                     epoch, val['CD_L1'], val['CD_L2'], val['DCD'], val['F1'])
        train_writer.add_scalar('val/CD_L1', val['CD_L1'], epoch)
        train_writer.add_scalar('val/CD_L2', val['CD_L2'], epoch)
        train_writer.add_scalar('val/F1', val['F1'], epoch)
        if val['CD_L2'] < best_cd_l2:
            best_cd_l2 = val['CD_L2']; best_epoch = epoch
            best_path = os.path.join(ckpt_dir, 'ckpt-best.pth')
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'epoch': epoch, 'val': val}, best_path)
            logging.info('Saved best %s (CD_L2 %.4f)', best_path, best_cd_l2)

        if args.test_at_epoch and epoch == args.test_at_epoch:
            epoch_ckpt = os.path.join(ckpt_dir, f'ckpt-epoch{epoch}.pth')
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'epoch': epoch, 'val': val}, epoch_ckpt)
            logging.info('Mid-training test at epoch %d on %d test shapes, modes=%s',
                         epoch, args.test_at_limit, modes)
            rng_cpu = torch.get_rng_state()
            rng_cuda = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
            model.eval()
            test_sub = evaluate_test(cfg, model, test_loader, render, args.method,
                                     modes, limit=args.test_at_limit)
            model.train()
            torch.set_rng_state(rng_cpu)
            if rng_cuda is not None:
                torch.cuda.set_rng_state(rng_cuda)
            avg = {k: float(np.mean([test_sub[m]['overall'][k] for m in modes]))
                   for k in ['CD_L1', 'CD_L2', 'DCD', 'F1']}
            base = {}
            if os.path.exists(args.baseline_subset_json):
                with open(args.baseline_subset_json) as f:
                    base = json.load(f)
            ratios = {}
            if 'PointSea' in base:
                ratios['vs_PointSea_CD_L2'] = avg['CD_L2'] / base['PointSea']['CD_L2']
            if 'Dense' in base:
                ratios['vs_Dense_CD_L2'] = avg['CD_L2'] / base['Dense']['CD_L2']
            stop = any(r > args.early_stop_ratio for r in ratios.values())
            check = {'epoch': epoch, 'val': val, 'test_subset': test_sub,
                     'avg': avg, 'baseline_subset': base, 'ratios': ratios,
                     'early_stop_ratio': args.early_stop_ratio, 'early_stop': stop,
                     'test_at_limit': args.test_at_limit}
            with open(os.path.join(log_dir, f'epoch{epoch}_early_check.json'), 'w') as f:
                json.dump(check, f, indent=2)
            logging.info('MIDTEST epoch %d avg %s ratios %s -> %s', epoch, avg, ratios,
                         'EARLY STOP' if stop else 'continue')
            if stop:
                early_stopped = True
                logging.info('Early stopping at epoch %d; checkpoint %s', epoch, epoch_ckpt)
                break

    train_writer.close()
    if early_stopped:
        logging.info('Training stopped early; mid-training check saved in %s', log_dir)
        return
    if best_path is None:
        raise RuntimeError('no checkpoint saved')
    logging.info('Best val CD_L2 %.4f at epoch %d', best_cd_l2, best_epoch)
    ckpt = torch.load(best_path, map_location='cpu')
    model.load_state_dict(ckpt['model'], strict=False)
    if args.bn_mode == 'batch':
        set_bn_batch(model)
    model.eval()
    modes = [m.strip() for m in args.modes.split(',') if m.strip()]
    logging.info('Final official test on %d shapes, modes=%s', len(test_ds), modes)
    test_results = evaluate_test(cfg, model, test_loader, render, args.method, modes,
                                 limit=args.test_limit)
    for mode, res in test_results.items():
        logging.info('TEST %s overall %s', mode, res['overall'])
    out = {'method': args.method, 'model': args.model, 'epochs': args.epochs,
           'best_epoch': best_epoch, 'best_val_cd_l2': best_cd_l2,
           'test': test_results,
           'config': {'model': args.model, 'dilation': args.dilation,
                      'output_stride': args.output_stride,
                      'step1': args.step1, 'step2': args.step2,
                      'merge_points': args.merge_points, 'local_points': args.local_points,
                      'batch_size': args.batch_size, 'val_ratio': args.val_ratio,
                      'seed': args.seed, 'split_seed': args.split_seed, 'bn_mode': args.bn_mode,
                      'data_root': args.data_root}}
    with open(os.path.join(log_dir, 'final_test.json'), 'w') as f:
        json.dump(out, f, indent=2)
    logging.info('Saved final test to %s', os.path.join(log_dir, 'final_test.json'))


if __name__ == '__main__':
    main()
