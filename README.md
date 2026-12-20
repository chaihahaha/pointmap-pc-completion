> **方法忠实度与代码清理（2026-12-20）**：所有 standalone 假 PointSea 模型、训练器、
> 队列脚本和旧 bd7c6e8 clone 已删除（包括 `models_PointSea/PointSea.py`、
> `PointSea_small.py`、`PointSea_dilated.py`、`train_unified.py`、`eval_unified.py`
> 及对应脚本）。因此，本 README 下文提到这些文件/命令的旧实验说明都是历史记录，
> **当前代码已无法运行那些假 PointSea 基线**。
>
> - 唯一真正的原版 PointSea 基线：官方 `czvvd/SVDFormer_PointSea` commit `25bd30c`
>   的模型 + 官方 Chamfer3D，见 `reports/czvvd_25bd30c_pointsea_originaltrainer.md`；
> - hybrid 仍可运行；它所需的少量 PointSea 派生组件已隔离在
>   `models_PointSea/HybridDeps*.py`（不是假 PointSea 基线入口），hybrid 代码
>   与参数不变；
> - 历史假 PointSea 的结果、checkpoint、报告若仍存在于磁盘，仅作为审计证据，
>   不得作为原版 PointSea 参考。

# SVDFormer: Complementing Point Cloud via Self-view Augmentation and Self-structure Dual-generator

This repository contains the PyTorch implementation of these papers:

> [**SVDFormer: Complementing Point Cloud via Self-view Augmentation and Self-structure Dual-generator**](https://arxiv.org/abs/2307.08492)           
> [Zhe Zhu](https://scholar.google.com/citations?user=pM4ebg0AAAAJ), [Honghua Chen](https://chenhonghua.github.io/clay.github.io/), Xing He, Weiming Wang, Jing Qin, [Mingqiang Wei](https://scholar.google.com/citations?user=TdrJj8MAAAAJ)      
> **ICCV 2023**

> [**PointSea: Point Cloud Completion via Self-structure Augmentation**](https://arxiv.org/abs/2502.17053)           
> [Zhe Zhu](https://scholar.google.com/citations?user=pM4ebg0AAAAJ), [Honghua Chen](https://chenhonghua.github.io/clay.github.io/), Xing He, [Mingqiang Wei](https://scholar.google.com/citations?user=TdrJj8MAAAAJ)       
> **IJCV 2025, journal extension of SVDFormer**

![example](teaser.png)

## Abstract

> In this paper, we propose a novel network, SVDFormer, to tackle two specific challenges in point cloud completion: understanding faithful global shapes from incomplete point clouds and generating high-accuracy local structures. Current methods either perceive shape patterns using only 3D coordinates or import extra images with well-calibrated intrinsic parameters to guide the geometry estimation of the missing parts. However, these approaches do not always fully leverage the cross-modal self-structures available for accurate and high-quality point cloud completion. To this end, we first design a Self-view Fusion Network that leverages multiple-view depth image information to observe incomplete self-shape and generate a compact global shape. To reveal highly detailed structures, we then introduce a refinement module, called Self-structure Dual-generator, in which we incorporate learned shape priors and geometric self-similarities for producing new points. By perceiving the incompleteness of each point, the dual-path design disentangles refinement strategies conditioned on the structural type of each point.
SVDFormer absorbs the wisdom of self-structures, avoiding any additional paired information such as color images with precisely calibrated camera intrinsic parameters. Comprehensive experiments indicate that our method achieves state-of-the-art performance on widely-used benchmarks.

## Dense PointMap: leveraging both image and point structure

This fork adds a **Dense PointMap** self-projection to the PointSea/SVDFormer
pipeline. Instead of collapsing each view into a single-channel depth image
(`[H, W, 1]`), we keep the full 3D coordinate of every projected point plus a
validity mask (`[H, W, 3 + 1]`). The resulting map is thus an **image** (a
regular H×W grid) *and* a **dense point cloud** at the same time, so the network
can exploit both 2D image structure and complete 3D geometry, without the
sparsity of voxels.

### Legacy result (Completion3D val, 800 shapes, small 5.05M model, 30 epochs)

| Method | CD-L1 (Euclidean, ×1000) ↓ | CD-L2 (squared, ×1000) | DCD ↓ | F1 ↑ | best epoch |
| --- | --- | --- | --- | --- | --- |
| PointSea (depth map) | 27.42 | 4.11 | 0.727 | 0.209 | 11 |
| **Dense PointMap** | **18.74** | **1.72** | **0.677** | **0.318** | 26 |

A CPU batch-12 re-evaluation of these exact legacy checkpoints reproduces the
table (27.4191 / 18.7350) and gives the actual squared CD: **PointSea 4.11,
Dense 1.72**. The paper's PointSea reference is **CD-L2 0.75**; raw ratios are
**5.5x / 2.3x**, and after scaling Completion3D (~0.57 max-norm) to ShapeNet-55's
unit sphere they are about **16.7x / 7.0x**. So Dense PointMap is better than the
same-size depth baseline, but **not better than the paper's PointSea**.

Under this **small-model / short-schedule / Completion3D-val** setting, Dense
PointMap is consistently better in the last epochs (last-5 CD-L1: 19.09 vs
30.35), so the relative gain is not only a best-epoch artifact. **It is not a
SOTA claim**, for four reasons:

1. This is **Completion3D val (800 shapes, 8 categories)**, not the paper's
   ShapeNet-55/34 or PCN benchmark.
2. The baseline is a **5.05M** model trained for **30 epochs**, not the paper's
   **64.08M** model trained for **400 epochs** with LR decay. The image encoder
   in the old runs was also trained from scratch (the pretrained base was not
   loaded).
3. The table reports **CD-L1 (Euclidean, average of two directions)**. The
   paper's ShapeNet-55 table reports **CD-L2 (squared, sum of two directions)**;
   `cd_t >= 2*cd_p^2`, so the two numbers must not be compared directly. Raw
   Completion3D distances are also on a smaller scale than ShapeNet-55's unit
   sphere.
4. Best epoch was selected on the same 800 val shapes that were reported, with a
   single seed. The new protocol splits them into val/test and reports both CD
   conventions, DCD and F1 on the held-out half.

The paper's PointSea reference (ShapeNet-55) is **CD-L2 0.75, DCD 0.532,
F1 0.485**; the legacy table's CD-L2 (4.11/1.72) and DCD/F1 are worse than that,
and the dataset/scale differ. See
[`reports/repro_audit.md`](reports/repro_audit.md) for the full audit.

> **Reproducibility note.** The legacy 27.42/18.74 numbers were produced with the
> old `chamfer_sqrt` implementation, which used PyTorch3D's Manhattan
> `norm=1` instead of Euclidean CD, and with a from-scratch image encoder.
> The current code fixes both (`chamfer_sqrt` is now Euclidean; the scaled
> ResNet loads ImageNet weights). The old checkpoints and the new code are
> therefore not the same training protocol; retrain before comparing.
> The CPU batch-12 check above confirms the legacy table is reproducible
> (27.4191/18.7350) and that its actual CD-L2 is 4.11/1.72 — still worse than
> the paper's 0.75.

### Fair 30-epoch result (fixed protocol, held-out test)

After the loss/pretrained-init fixes, both methods were retrained for 30 epochs
on the **same** 400/400 stratified val/test split. Best checkpoint was selected
on val CD-L1; the held-out 400 were evaluated once. PointSea uses 4-channel
depth+ones; Dense uses xyz+mask and averages 3 stochastic projections at test.

| Method | best val CD-L1 | best epoch | held-out CD-L1 | CD-L2 | DCD | F1 |
|---|---:|---:|---:|---:|---:|---:|
| PointSea (depth) | 21.15 | 12 | 22.07 | 2.55 | 0.702 | 0.257 |
| **Dense PointMap** | **19.58** | 25 | **20.29** | **2.27** | **0.684** | **0.305** |

Dense wins all four held-out metrics, but the margin is much smaller than the
legacy table: **8.1% lower CD-L1, 11.0% lower CD-L2, 2.6% lower DCD, 19.0%
higher F1**. The old 32%/52% gap was inflated by the Manhattan loss and the
from-scratch image encoder, which hurt the depth baseline more than Dense.
PointSea still peaks at epoch 12 and then oscillates (val CD-L1 up to 42),
while Dense is stable near 20; the relative gain is real, but **both are far
from the paper's PointSea (CD-L2 0.75, DCD 0.532, F1 0.485)**. This is still a
5M/30-epoch/Completion3D comparison, not SOTA. Full details:
[`reports/fair_30ep_results.md`](reports/fair_30ep_results.md),
[`imgs/fair_30ep_curves.png`](imgs/fair_30ep_curves.png).

### Reproduce (current, fair protocol)

Both methods are trained/evaluated with `train_unified.py` on Completion3D — set
`__C.DATASETS.COMPLETION3D.ROOT` in `config_completion3d.py` to your data path.
The training script now:

- uses **Euclidean CD** for the `sqrt=True` loss (matching the paper's Eq. 5);
- selects the best checkpoint on a **stratified val half** and reports the
  **held-out test half** once (`--val_ratio 0.5`);
- reports **CD-L1, CD-L2, DCD, F1** per category and overall;
- can average several stochastic dense projections (`--val_repeats`,
  `--eval_repeats`) with a fixed seed;
- **uses batch statistics in the image BN** (`track_running_stats=False`), so the
  evaluation batch size must match training (12). The final test loader uses
  `cfg.TRAIN.BATCH_SIZE`; for `scripts/eval_checkpoint.py`, pass
  `--batch_size 12`.

```bash
# PointSea baseline (depth self-projection, 4 channels: depth + ones)
python train_unified.py --method pointsea --model small \
    --epochs 30 --batch_size 12 --val_ratio 0.5 \
    --output_dir pointsea_small_fair

# Dense PointMap (full 3D-coordinate self-projection + mask)
python train_unified.py --method dense_pointmap --model small \
    --epochs 30 --batch_size 12 --val_ratio 0.5 \
    --val_repeats 1 --eval_repeats 3 \
    --output_dir densemap_small_fair

# Evaluate one checkpoint on the held-out half at the training batch size.
# (The image BN uses batch statistics, so batch_size should match training.)
python scripts/eval_checkpoint.py --method dense_pointmap --model small \
    --weights densemap_small_fair/checkpoints/<timestamp>/ckpt-best.pth \
    --split test --val_ratio 0.5 --batch_size 12 --repeats 3 --device cuda
```

For the paper protocol, train the **full 64M** model on **ShapeNet-55/34 or
PCN** for the paper's schedule (400 epochs, lr 0.7 every 40 epochs) and report
the same CD convention as the paper (squared for ShapeNet-55, Euclidean for
PCN). A 30-epoch small-model Completion3D result should not be described as
"SOTA".

Every training run prints a per-category table plus an `Overall` row
(CD-L1 / CD-L2 / DCD / F1) on the validation split, saves the best validation
CD-L1 to `checkpoints/<timestamp>/ckpt-best.pth`, and writes the final held-out
test metrics to `logs/<timestamp>/final_test.json`. The GPU-accelerated code
uses the CUDA pointnet2 extension for FPS/grouping; CD/DCD use PyTorch3D kNN and
work on CPU. `scripts/cpu_pointnet2.py` provides slow CPU fallbacks for
inspection/checkpoint evaluation.

### ShapeNet55 data note

For the ShapeNet-55 benchmark use the **canonical PoinTr `shapenet_pc`**
(52,470 `.npy` complete clouds + `train.txt`/`test.txt`).  The canonical zip is
downloaded in `datasets/ShapeNet55/ShapeNet55.zip` (8.37 GB) and extracted to
`datasets/ShapeNet55/shapenet_pc`.

- `zixiangAi/Projected-ShapeNet55-34` is the **Projected-ShapeNet55/34** dataset
  proposed in AdaPoinTr (30 GB, `projected_partial_noise/`); it is a different,
  projection-based benchmark, not the original ShapeNet55.
- `jxie/shapenet55` contains the original 52,470 clouds as parquet, but the
  parquet rows have `labels=-1` and no filenames/train-test split; it is not
  directly compatible with the canonical `train.txt`/`test.txt` protocol.
- `train_shapenet55.py` uses the canonical data: 90/10 stratified train/val,
  official test 10,518, squared CD (`get_loss_PM(..., sqrt=False)`), 8 fixed
  viewpoints x easy/median/hard crops, 8192-point output.

### Hybrid PointMap final result (batch-BN protocol)

The parameter-matched **Hybrid PointMap (5.316M)** was trained to 30 epochs on
canonical ShapeNet55 with all BatchNorm layers using batch statistics, validation
in eval mode, and the same protocol as the baselines. Best val CD-L2 was 0.8362
at epoch 27. Official full test (10,518 shapes, 8 viewpoints x S/M/H):

| Method | CD-S | CD-M | CD-H | CD-Avg | DCD | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Hybrid 5.32M (batch BN)** | **0.848** | **1.403** | **2.988** | **1.7465** | **0.640** | **0.263** |
| PointSea 5.05M (batch BN, full) | 1.020 | 2.031 | 4.102 | 2.3842 | 0.679 | 0.232 |
| Dense 5.05M (batch BN, full) | 1.009 | 1.903 | 3.993 | 2.3016 | 0.673 | 0.238 |
| Paper PointSea (64M/400ep) | 0.43 | 0.64 | 1.19 | 0.75 | 0.532 | 0.485 |

The hybrid is 26.7% below PointSea and 24.1% below Dense on the full batch-BN
baselines, but is still 2.33x the paper's CD-Avg, so it is not SOTA. The old
eval/running-stat tables (PointSea 2.049, Dense 2.030) use a different BN
protocol; the first hybrid eval-mode result (3.688) was caused by the BN
train/eval mismatch, not by the new modules. See
[`reports/shapenet55_hybrid_bn_30ep_results.md`](reports/shapenet55_hybrid_bn_30ep_results.md)
for the full protocol, ablations, and caveats.

### ShapeNet55 30-epoch small result (canonical, completed)

The **5.05M `small`** models were trained for 30 epochs on the canonical
ShapeNet55 data, with squared-CD loss, 37,755 train / 4,197 val, and the official
10,518-shape test (8 viewpoints x easy/median/hard). Best epoch was 29 for both.

| Method | CD-S | CD-M | CD-H | CD-Avg | DCD avg | F1 avg | best val CD-L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PointSea small | 1.455 | 1.839 | 2.852 | 2.049 | 0.682 | 0.222 | 1.024 (ep29) |
| **Dense PointMap small** | **1.424** | **1.816** | **2.849** | **2.030** | 0.683 | **0.224** | **0.997 (ep29)** |
| Paper PointSea (64M/400ep) | 0.43 | 0.64 | 1.19 | 0.75 | 0.532 | 0.485 | — |

Dense is marginally better on easy/median CD and F1, but the overall gap is
**~1%**, DCD is tied, and Dense is **worse on hard-mode DCD/F1**; with one seed
this is not a convincing win. Both models are 2.4–3.4x worse than the paper's
PointSea and far from SOTA. The large legacy gap does not survive the correct
benchmark: the projector-only gain is small and not robust. Full report:
[`reports/shapenet55_30ep_results.md`](reports/shapenet55_30ep_results.md),
[`imgs/shapenet55_30ep_val.png`](imgs/shapenet55_30ep_val.png).

## Pretrained Models
We provide pretrained SVDFormer models on PCN and ShapeNet-55/34 [here](https://drive.google.com/drive/folders/1qO1TAB-C2OOMKrUSoGUGY-nhThbBgQ5i?usp=drive_link).


## Get Started

### Requirement
- python >= 3.6
- PyTorch >= 1.8.0
- CUDA >= 11.1
- easydict
- opencv-python
- transform3d
- h5py
- timm
- open3d
- tensorboardX

Install PointNet++ and Density-aware Chamfer Distance.
```
cd pointnet2_ops_lib
python setup.py install

cd ../metrics/CD/chamfer3D/
python setup.py install

cd ../../EMD/
python setup.py install
```


### Dataset
Download the [PCN](https://gateway.infinitescript.com/s/ShapeNetCompletion) and [ShapeNet55/34](https://github.com/yuxumin/PoinTr) datasets, and specify the data path in config_*.py (pcn/55).
```
# PCN
__C.DATASETS.SHAPENET.PARTIAL_POINTS_PATH        = '/path/to/ShapeNet/%s/partial/%s/%s/%02d.pcd'
__C.DATASETS.SHAPENET.COMPLETE_POINTS_PATH       = '/path/to/ShapeNet/%s/complete/%s/%s.pcd'

# ShapeNet-55
__C.DATASETS.SHAPENET55.COMPLETE_POINTS_PATH     = '/path/to/shapenet_pc/%s'

# Switch to ShapeNet-34 Seen/Unseen
__C.DATASETS.SHAPENET55.CATEGORY_FILE_PATH       = '/path/to/datasets/ShapeNet34(ShapeNet-Unseen21)'
```
### Evaluation
```
# Specify the checkpoint path in config_*.py
__C.CONST.WEIGHTS = "path to your checkpoint"

python main_*.py --test (pcn/55)
```

### Training
```
python main_*.py (pcn/55) 
```

## Citation
```
@InProceedings{SVDFormer,
    author    = {Zhu, Zhe and Chen, Honghua and He, Xing and Wang, Weiming and Qin, Jing and Wei, Mingqiang},
    title     = {SVDFormer: Complementing Point Cloud via Self-view Augmentation and Self-structure Dual-generator},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2023},
    pages     = {14508-14518}
}
@article{PointSea,
  title={PointSea: Point Cloud Completion via Self-structure Augmentation},
  author={Zhu, Zhe and Chen, Honghua and He, Xing and Wei, Mingqiang},
  journal={International Journal of Computer Vision},
  volume={133},
  number={7},
  pages={4770--4794},
  year={2025}
}
```


## Acknowledgement
The repository is based on [SnowflakeNet](https://github.com/AllenXiangX/SnowflakeNet), some of the code is borrowed from:
- [PytorchPointNet++](https://github.com/erikwijmans/Pointnet2_PyTorch)
- [Density-aware Chamfer Distance](https://github.com/wutong16/Density_aware_Chamfer_Distance)
- [PoinTr](https://github.com/yuxumin/PoinTr)
- [GRNet](https://github.com/hzxie/GRNet)
- [PointAttN](https://github.com/ohhhyeahhh/PointAttN)
- [SimpleView](https://github.com/princeton-vl/SimpleView)

The point clouds are visualized with [Easy3D](https://github.com/LiangliangNan/Easy3D).

We thank the authors for their great work！

## License

This project is open sourced under MIT license.


