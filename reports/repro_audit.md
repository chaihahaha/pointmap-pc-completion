# 复现审计：Dense PointMap vs PointSea

> **2026-12-13 更新（已修复代码，旧数字是修复前 legacy）**：训练 loss、scaled ResNet 预训练初始化、full/small 3/4 通道、dense 投影确定性、val/test 划分、CD-L1/CD-L2/DCD/F1 评测、dense 多次投影平均都已在代码中修正。下面的 27.42/18.74 仍指修复前的 legacy 结果；当前代码需要重训，不能直接和旧 checkpoint 比较。**CPU batch-12 复核已复现 legacy 表格（27.4191/18.735），并测得实际 CD-L2 = 4.1087/1.7176；论文 PointSea ShapeNet-55 是 0.75，raw 5.5x/2.3x，按尺度归一化 16.7x/7.0x——两者都不如论文，dense 不是“好 53%”。** GPU 已于 2026-12-13 恢复；修复后的 fair 30ep 已跑完：held-out 400 上 Dense 20.29/2.27/0.684/0.305 vs PointSea 22.07/2.55/0.702/0.257，Dense 四项都赢但优势缩小到 CD-L1 8.1% / CD-L2 11.0% / F1 +19%；两者仍远于论文 0.75，不是 SOTA。详见 §14。**ShapeNet55 官方 test 的 5M/30ep 结果（§15）：PointSea CD-Avg 2.049、Dense 2.030、论文 0.75；Dense 只有 ~1% 的边缘优势，hard 模式 DCD/F1 还更差——在正确 benchmark 上没有明显赢，更不是 SOTA。**
审计对象：`README.md` 的对比表、`logs/pointsea_small.log`、`logs/densemap_small.log`、`train_unified.py`、`utils/loss_utils.py`、`models_PointSea/*`。

## 0. 结论（TL;DR）

1. **测试 CD 的实现本身是标准的**：`calc_cd` 用 `knn_points(..., norm=2)` 得到平方距离，再 `sqrt` 求均值，即 **Euclidean CD-L1 ×1000**；`calc_dcd`/F1 也是标准实现。没有发现“测试时忘记归一化”的代码 bug。
2. **但表格里的 CD 不能直接和论文的 0.75 比**：论文 ShapeNet-55 表格用的是 **squared CD**（原仓库 `core/eval_55.py` 里取 `cdl2`，是两个方向均方距离之和），这张表用的是 **Euclidean CD**（`cdl1`，两个方向平均距离的平均）。二者不是平方关系：可以证明 `cd_t ≥ 2·cd_p²`。代入 27.42，PointSea 的 squared CD 下界是 1.50；**CPU batch-12 实测 PointSea CD-L2=4.11、Dense=1.72**（两者都高于下界），论文是 0.75：raw 5.5x/2.3x，按 Completion3D 约 0.57 的尺度归一化后 16.7x/7.0x，两者都不如论文。Dense 不存在“18.74 比 0.75 好 53%”，实际 squared CD 1.72 仍比 0.75 差 2.3 倍（raw）。
3. **训练 loss 有一个真 bug**：`chamfer_sqrt` 调用 `pytorch3d.loss.chamfer_distance(norm=1)`，在 PyTorch3D 里这是 **Manhattan L1**，不是注释所说的“sqrt of squared”Euclidean。训练用 Manhattan、测试用 Euclidean，度量和优化目标不一致。
4. **“best epoch 11”不矛盾**：训练 loss 一直在降；是验证 CD 在第 11 epoch 后过拟合/震荡。论文训练 400 epochs 且每 40 epoch 衰减 LR；复现只有 30 epochs、LR 没衰减（milestones 从 40 开始）。第 11 epoch 的 27.4192 与第 28 epoch 的 27.4267 只差 0.0075，是噪声级的最小值。
5. **“只换投影器”不能直接解释全部提升**：Dense PointMap 同时改变了输入密度（约 50% 像素 vs 4–10%）、深度连续性（连续 z vs 8 级量化+高斯平滑）、mask（有效 mask vs 全 1）、x/y 位置通道，以及**随机高斯扩充（训练时相当于数据增强）**。baseline 还是 5.06M 的、从零训练的窄 ResNet，不是论文 64.08M 的预训练 ResNet18 模型。这个设置下出现较大差距是可能的，但不能归因成“projector 本身让方法超过 SOTA”。
6. **按论文指标看，dense 也没有打败论文 PointSea**：论文 PointSea 的 DCD/F1 是 0.532/0.485；复现的 PointSea 是 0.727/0.209，dense 是 0.677/0.318。dense 相对**小模型 baseline** 在 CD/DCD/F1 上都更好（CPU 复核：CD-L1 18.735 vs 27.419，CD-L2 1.718 vs 4.109），但相对**论文 PointSea**，CD-L2 1.72 vs 0.75（raw 2.3x，尺度归一化 7.0x），DCD/F1 也明显更差。
7. **修复后的 fair 30ep 结果**：Dense 在 held-out 400 上确实赢了 PointSea（CD-L1 20.29 vs 22.07，CD-L2 2.27 vs 2.55，DCD 0.684 vs 0.702，F1 0.305 vs 0.257），但优势只有 8.1%/11.0%/2.6%/+19%，远小于 legacy 的 31.7%/58%/+52%；说明 legacy 的巨大差距主要来自被削弱的 depth baseline。两者仍远差于论文 PointSea（CD-L2 0.75/DCD 0.532/F1 0.485），不能叫 SOTA。

**总判断：测试 CD 代码正常；这张表可以作为“Completion3D val、5M 小模型、30 epoch”的相对实验，但不能支持“Dense PointMap 打败 SOTA PointSea”。用户怀疑的三点里，第 2 点（结构相同、提升过大）和第 3 点（对比口径/归一化有问题）基本成立，但第 3 点不是测试代码忘了归一化，而是跨数据集/跨 CD 口径/跨尺度比较的问题；第 1 点（best epoch 11）是对训练曲线的误读。CPU 复核还确认：legacy 的 dense 相对提升是真实的（同设置下），但绝对 CD-L2 仍比论文 PointSea 差，不能叫 SOTA。**

---

## 1. 先确认：这不是 ShapeNet-55，而是 Completion3D val

- `train_unified.py:361-363` 写死 `from config_completion3d import cfg`，并把 `DATASETS.COMPLETION3D.ROOT` 设为 `/home/ordhktvu3862/shapenet`。
- `utils/data_loaders.py:336-340` 中 `Completion3DDataLoader._get_subset(TEST)` 返回 `'val'`；`val.list` 有 800 条；日志里是 67 个 batch（最后一批 8 个），共 800。
- 日志里的类别是 8 个（02691156 等），即 Completion3D/PCN 的 8 类；不是 ShapeNet-55 的 55 类、10,518 个 test 样本。
- `README.md:30` 表头也写了 “Completion3D validation, 800 shapes, small 5.05M backbone”。

所以：**论文的 ShapeNet-55 SOTA 数字（CD 0.75、DCD 0.532、F1 0.485）和这张 Completion3D val 表不是同一数据集、同一 split、同一尺度。**

---

## 2. 测试 CD 本身是标准的，但口径和尺度被混用了

### 2.1 代码口径

`utils/loss_utils.py:78-93`：

```python
dist1, dist2, idx1, idx2 = _chamfer_raw(gt, output)   # knn_points 默认 norm=2 -> squared L2
cd_p = (torch.sqrt(dist1).mean(1) + torch.sqrt(dist2).mean(1)) / 2
cd_t = (dist1.mean(1) + dist2.mean(1))
```

- `cd_p`（`cdl1`）是 **Euclidean CD**（先 sqrt 再平均）；
- `cd_t`（`cdl2`）是 **squared CD**；
- `train_unified.py:299-302` 取的是 `cdl1`，即 Euclidean；
- 原仓库的 Completion3D/PCN 协议 `core/test_pcn.py:66` 也是 `cdl1`，所以**对 Completion3D 来说测试口径是对的**；
- 原仓库的 ShapeNet-55 协议 `core/eval_55.py:76` 取的是 `cdl2`，所以**论文 ShapeNet-55 的 0.75 是 squared CD**。
- `calc_cd(..., normalize=False)` 里的 `normalize` 参数在函数体内没有被使用；官方 Completion3D/PCN 也不做逐物体归一化（数据本身已归一化）。所以“测试没归一化”不是这里的 bug；真正的问题是跨数据集/跨口径比较时没有做尺度对齐。

### 2.2 两种 CD 的定义不可直接比较

| 方法 | 复现 CD-L1（`cd_p`） | 下界 `2·cd_p²` | **实测 CD-L2（CPU bs12）** | 论文 PointSea（`cd_t`，ShapeNet-55） |
|---|---:|---:|---:|---:|
| PointSea (small) | 27.4192 | ≥ 1.504 | **4.1087** | 0.75 |
| Dense PointMap (small) | 18.7380 | ≥ 0.702 | **1.7176** | 0.75 |

记 `a = E[sqrt(d1)]`，`b = E[sqrt(d2)]`，则：

- `cd_p = (a+b)/2`
- `cd_t = E[d1] + E[d2] ≥ a² + b² ≥ (a+b)²/2 = 2·cd_p²`

所以 **`cd_t` 不是 `cd_p²`**，而是至少 `2·cd_p²`；实际值可能高很多（误差分布越宽，下界越松）。CPU batch-12 实测：

- PointSea：CD-L2 **4.1087**，是下界 1.504 的 2.7 倍；raw vs 论文 0.75 = **5.5 倍**；
- Dense：CD-L2 **1.7176**，是下界 0.702 的 2.4 倍；raw vs 论文 0.75 = **2.3 倍**。

也就是说，表格里的 27.42 / 18.74 是 Euclidean CD-L1，论文的 0.75 是 ShapeNet-55 的 squared CD-L2；拿它们直接比大小是**口径错误**。实际 squared CD 1.72 仍然比论文 0.75 差 2.3 倍（raw），不存在“18.74 比 0.75 好 53%”。PointSea 的 CD-L1/DCD/F1（27.4191/0.7266/0.2086）与日志（27.4192/0.7266/0.2085）几乎完全一致，说明 CPU 复核是可信的。

### 2.3 数据尺度不同

- 实测 Completion3D GT 的 max-norm 均值约 **0.573**（200 个 train 样本；val 约 0.582），范围约 0.50–0.86；
- ShapeNet-55 的 `pc_norm` 把每个形状除以 max-norm，**单位球 max-norm = 1.0**；
- CD 是绝对距离；数据整体缩小约 1.75 倍，squared CD 近似缩小 `0.573² ≈ 0.328` 倍。

把上面的 **squared CD 下界**按尺度归一化到单位球：

| 方法 | 实测 CD-L2（Completion3D） | 尺度归一化后（单位球） | 论文 PointSea（单位球） |
|---|---:|---:|---:|
| PointSea (small) | 4.1087 | **12.53** | 0.75 |
| Dense PointMap (small) | 1.7176 | **5.24** | 0.75 |

也就是说，**按尺度归一化后 dense 约为论文 PointSea 的 7 倍，PointSea baseline 约为 16.7 倍，两者都更差**。Completion3D（8 类）通常还比 ShapeNet-55（55 类）容易；如果在更容易的数据上归一化后仍不占优，就更不能声称 SOTA。

> 注意：`0.573` 是 max-norm 均值，逐形状会有差异；这里只做量级对齐。但结论是稳健的：**dense 的 CD-L2 实测 1.72 仍比论文 0.75 差 2.3 倍（raw）；按尺度归一化约 7 倍；PointSea 约 16.7 倍。**

### 2.4 F1/DCD 也不支持“打败 SOTA”

| 方法 | CD-L1 (Euclidean) | CD-L2 (squared) | DCD | F1 |
|---|---:|---:|---:|---:|
| 论文 PointSea (ShapeNet-55) | — | 0.75 | 0.532 | 0.485 |
| 复现 PointSea (Completion3D val) | 27.42 | 4.11 | 0.727 | 0.209 |
| 复现 Dense PointMap | 18.74 | 1.72 | 0.677 | 0.318 |

复现的 F1 阈值是 `dist² < 1e-4`（距离 < 0.01），在 Completion3D 约 0.57 的尺度下，这个阈值相当于单位球上的 1.75%，**比论文的 1% 更宽松**；即使这样，复现的 F1 仍只有 0.209，dense 也只有 0.318，远低于论文的 0.485。DCD 也更高（更差）。所以 dense 的 CD 优势更像是“粗形状更好”，而不是全面超过论文方法。

补充一个同口径参照：论文 PCN 表用的是 **Euclidean CD**（`core/test_pcn.py` 的 `cdl1`），PointSea 是 **6.35**；复现 Completion3D 是 **27.42**，即使不考虑数据集差异也差约 4.3 倍；full 64M 的 30ep 最好也只有 22.13。PCN 和 Completion3D 都是 8 类、尺度相近的 PCN 风格数据，这个对比比“27.42 vs 0.75”更能说明：**复现的绝对 CD 本身离论文水平很远，不能用它来声称 SOTA。**

---

## 3. 训练 loss 的 bug：Manhattan 而不是 Euclidean

`utils/loss_utils.py:15-18`：

```python
def chamfer_sqrt(p1, p2):
    """L1 Chamfer distance (sqrt of squared)"""
    loss, _ = pyt3d_cd(p1, p2, norm=1, single_directional=False)
    return loss
```

PyTorch3D 的 `norm=1` 是 **L1/Manhattan**，不是“squared 再 sqrt”。用简单点验证：

```
p1=[0,0,0], p2=[2,3,0]
norm=1 -> 5.0        (|2|+|3|, Manhattan)
norm=2 -> 13.0       (2²+3², squared L2)
sqrt(13) = 3.606     (Euclidean)
```

也就是说：

- 训练：`chamfer_sqrt` -> **Manhattan 距离**；
- 测试：`calc_cd` -> **Euclidean 距离**；
- 论文 Eq. 5 / 原仓库 `core/train_pcn.py:111` 的 `sqrt=True` 本意是 **Euclidean**（原 `chamfer_sqrt` 用 CUDA chamfer 的平方距离再 `sqrt`）；
- 原仓库 ShapeNet-55 则用 `get_loss_PM(..., sqrt=False)`，即 `norm=2` 的**squared L2**（`core/train_55.py:117`）。

这是一个真实的实现 bug，会影响收敛和绝对性能。它**对两个方法同样存在**，所以相对比较仍然是在同一个（错误的）loss 下做的；但在这种 loss 下得到的排名不能直接当成论文协议的排名。修复建议：

```python
from pytorch3d.ops import knn_points

def chamfer_sqrt(p1, p2):
    # Euclidean CD, sum of two directional means (paper Eq. 5)
    d1 = knn_points(p1, p2, K=1, norm=2).dists[..., 0].sqrt().mean()
    d2 = knn_points(p2, p1, K=1, norm=2).dists[..., 0].sqrt().mean()
    return d1 + d2
```

或者用原仓库的 CUDA 实现：

```python
from metrics.CD.chamfer3D.dist_chamfer_3D import chamfer_3DDist
_cd = chamfer_3DDist()
def chamfer_sqrt(p1, p2):
    d1, d2, _, _ = _cd(p1, p2)
    return torch.sqrt(d1).mean() + torch.sqrt(d2).mean()
```

另外，`pytorch3d_cd(single_directional=False)` 返回的是**两个方向之和**，而 `calc_cd` 返回**两个方向的平均**；训练 loss 约为测试 CD 的 2 倍（再叠加 Manhattan/Euclidean 差异）。这不是主要 bug，但报告数值时要说清楚。

---

## 4. “best epoch 11”怎么解释

从日志解析出的验证曲线（`results/val_metrics.csv`，图 `imgs/val_cd_curves.png`）：

| 方法 | best epoch | best CD | 最后 5 epoch 均值±std | best-CD epoch 的 F1 | 最后 epoch 的 F1 |
|---|---:|---:|---:|---:|---:|
| PointSea (depth) | 11 | 27.4192 | 30.35 ± 1.65 | 0.2085 | 0.2238（ep28 0.2479） |
| Dense PointMap | 26 | 18.7380 | 19.09 ± 0.34 | 0.3178 | 0.3215 |

- PointSea 的训练 loss 一直在降（fine2：48.34 @ep11 → 42.18 @ep30），所以“loss 一直在降”是对的；
- 但 val CD 在 ep11 之后反复震荡到 30–37，最后约 30.7，说明 **30 epoch、无 LR 衰减的小模型在 800 个 val 上过拟合/不稳定**；
- ep11 的 27.4192 与 ep28 的 27.4267 只差 0.0075，本质上是**噪声级的最小值**；“best epoch 11”不是“训练坏了”，而是“用 CD 在同一个 800 val 上挑最小”；
- 论文训练 **400 epochs**，每 40 epoch 把 LR 乘 0.7；复现只训练 **30 epochs**，`LR_DECAY_STEP=[40,80,...]` 在前 30 epoch 根本没触发。论文的 loss 曲线持续下降和这里的 val 早停并不矛盾；
- 更关键的是：如果按 F1 选，PointSea 的 best 并不是 ep11（ep28 的 F1 0.2479 更高）。表格用 CD 选 best，却又用 F1/DCD 做对比，选择标准不一致。

Dense 的 val 曲线从 31.4 平滑降到 18.7–19.6，最后 5 epoch 均值 19.09，说明在**这个设置下** dense 的相对优势不是单纯 best-epoch 挑选出来的；但这也无法弥补上面说的数据集/尺度/模型规模问题。

---

## 5. “结构几乎相同，只换投影器，为什么提升这么大？”

网络主体确实相同，但投影器改变的远不止“一个通道”：

| | PointSea 深度图 | Dense PointMap |
|---|---|---|
| 输入像素覆盖率（一个 val 样本实测） | 4.4%–10.2% 是物体 | 49.6%–54.5% 非零 |
| 有效通道 | 3 通道相同 + 全 1（约 1 个有效通道） | x/y/z + mask（4 个不同通道） |
| 深度 | 8 级量化 + Gaussian 平滑 | 连续 z |
| mask | 全 1 | 1% 原始点 / 0% 扩充点 |
| x/y | 隐含在像素坐标里 | 显式坐标网格（位置编码） |
| 随机性 | 确定性 | 每次随机高斯扩充（训练时=数据增强） |

再用的是 **5.06M 的小模型**：

- `PointSea_small.py:207` 的 image encoder 是 `ResEncoder(scale=0.25)`，即 `[16,32,64,128]` 的窄 ResNet；
- `PointSea_small.py:19-70` 的 `_scaled_resnet` 里虽然 `base = resnet18(weights=IMAGENET1K_V1)`，但 **`base` 的权重从未被加载**，实际是从零训练；
- `conv1` 是 4 通道随机初始化（`PointSea_small.py:33`）；
- 全模型是 64.08M、预训练 ResNet18、3 通道 conv1；两者不是同一个 regime。
- 另外 small 还用了 `merge_points=256`、`local_points=512`（`config_completion3d.py`，docs 明确说是“attention 序列减半以提速”），而 ShapeNet-55 配置是 1024/1024；`step1/2=4/8` 是 PCN 协议（ShapeNet-55 是 2/4）。这些都会改变容量和训练难度。

所以在小模型 + 从零训练 + 稀疏深度图的组合下，dense 的“更密、连续、带 mask、带位置通道、带随机增强”会带来很大优势；这可能是真实的表示优势，但它是**多个因素叠加**，不能直接说“projector 让方法超过了 PointSea”。至少要拆开做消融：

- depth + mask；
- continuous depth + mask（无 x/y）；
- x/y/z + mask（无随机扩充/固定扩充）；
- depth + 随机 jitter（对齐 dense 的增强）；
- 全模型/预训练 ResNet 下重复。

否则“dense 更好”无法归因。

---

## 6. 其他影响结论的复现问题

1. **best epoch 是在同一批 800 val 上选的，又在同一批 800 val 上报告**。`train_unified.py:215-229` 每个 epoch 用 `test_net` 的 val CD 选 best；`test_net` 的 `DatasetSubset.TEST` 又被 Completion3D loader 映射成 `'val'`。这是典型的“在测试集上选模型”，报告的 best CD 偏乐观。Completion3D 的 test 集只有 partial、没有 GT，本地无法算；但至少应把 800 val 切成 val/test，或明确写“val”。
2. **单 seed、无误差棒**。PointSea 的 val 曲线本身波动 27–37，单次 best 的置信度很低；dense 的曲线稳定一些，但也应跑 3 个 seed 报 mean±std。
3. **dense 的验证是随机的**。`get_dense_pointmap` 里 `torch.randint`/`torch.randn` 没有固定 seed；每个 epoch 的 val 是不同随机扩充。18.738 这个 best 可能包含一次“运气好”的采样。建议 eval 时固定 seed，或对 K 次投影取平均，并报告方差。
4. **`ply_out` 与表格对不上**。我用 `ply_out/{pointsea,densemap}` 的 PLY 复算第 0 个样本，得到 CD ≈ 128.8 / 97.5；而日志里第 0 个样本在 PointSea ep11 是 23.84、dense ep6/26 是 18.38/13.36。说明这些 PLY 不是表格 best checkpoint 导出的（可能是早期 epoch/另一版代码）。用它们做可视化可以，但不能拿来验证表格。
5. **full 模型与当前 4 通道输入不一致**。`PointSea.py` 的 `ResEncoder` 用预训练 `resnet.conv1`（3 通道），而 `train_unified.py` 对 `pointsea` 会拼一个第 4 通道；full checkpoint 的 `conv1` 也是 `[64,3,7,7]`。当前代码直接跑 `--model full --method pointsea` 会通道不匹配。dense 是 4 通道，full 模型同样不兼容。说明 full 实验和当前代码状态不是同一版本，复现时要先统一。
6. **论文的 400 epoch / LR 衰减 / 全模型没有复现**。这决定了绝对 CD 和 F1/DCD 不可能和论文对齐。补充：full 64M 的 30ep 跑（`pointsea_30ep`/`pointmap_30ep`）验证 CD 也在 22–42 之间大幅震荡（PointSea 最好 22.13 @ep23，PointMap 最好 24.62 @ep3），说明 30 epoch 远未收敛；论文的 400 epoch 不是可有可无的。

---

## 7. 建议的最小修正实验

优先级从高到低：

1. **修 loss**：把 `chamfer_sqrt` 改成 Euclidean（上面的 `knn_points(norm=2)+sqrt`，或 CUDA chamfer+sqrt）。两个方法用完全相同的固定 loss 重训。
2. **改评测协议**：800 val 切成 400 val / 400 test（或按类别分层），best 只在 val 上选，test 只报告一次；同时报告 last-5 mean、best、3 seed 的 mean±std。dense 的 eval 固定 seed 或平均 K 次投影。
3. **对齐模型规模**：至少用 full 64M + 预训练 ResNet18；如果坚持 5M，先修 `_scaled_resnet` 的预训练权重加载（或明确写“from scratch”），并把 `merge_points`、`local_points`、`step1/2` 与论文/协议对齐。30 epoch 不够，至少 150–200 epoch 并开 LR 衰减；论文是 400 epoch。
4. **做投影器消融**：depth / depth+mask / continuous depth+mask / dense xyz+mask / dense 无随机扩充 / depth+随机 jitter，全部同 backbone、同 loss、同 epoch、同 seed。
5. **对齐数据集和 CD 口径**：如果要比论文 SOTA，就在 ShapeNet-55/34 或 PCN 上按论文协议跑；如果只做 Completion3D，就明确写 “Completion3D val, 5M, 30 epochs”，并同时报 CD-L1 和 CD-L2，不要拿 18.74 直接和论文 0.75 比。跨数据集比较要先按 max-norm/尺度归一化，或干脆不比较。
6. **报全指标**：CD、DCD、F1 一起报。按当前数字，dense 的 F1/DCD 仍不如论文 PointSea，不能只说 CD。

---

## 8. 关键代码位置

- 测试 CD：`utils/loss_utils.py:78-93`（`calc_cd`），`utils/loss_utils.py:106-141`（`calc_dcd`）。
- 训练 loss：`utils/loss_utils.py:15-18`（`chamfer_sqrt`，bug），`utils/loss_utils.py:33-52`（`get_loss`）。
- 训练调用：`train_unified.py:143`（`get_loss(..., sqrt=True)`）。
- 测试/选 best：`train_unified.py:215-229`（best checkpoint），`train_unified.py:299-302`（`cdl1`）。
- 数据集：`utils/data_loaders.py:336-340`（TEST -> val）。
- 小模型：`models_PointSea/PointSea_small.py:19-70`（scaled ResNet，`base` 未使用），`:207`（scale=0.25）。
- 投影器：`models_PointSea/mv_utils_zs.py:99-180`（depth），`models_PointSea/mv_utils_densepointmap.py:47-123`（dense）。
- 原仓库协议：`core/train_pcn.py:111` / `core/test_pcn.py:66`（Euclidean, `cdl1`），`core/train_55.py:117` / `core/eval_55.py:76`（squared, `cdl2`）。
- 论文：Table 1/7 的 ShapeNet-55 CD 为 squared；正文写 “400 epochs, lr 0.0001, decay 0.7 every 40 epochs”。

## 9. 相关产物

- 验证曲线：`imgs/val_cd_curves.png`
- 逐 epoch 指标：`results/val_metrics.csv`
- 解析/绘图脚本：`scripts/plot_val_curves.py`


---

## 10. 代码修复记录（2026-12-13）

| 问题 | 修复 | 位置 | 验证 |
|---|---|---|---|
| 训练 loss 用 Manhattan (`pytorch3d norm=1`) | 改为 Euclidean CD（`knn_points(norm=2)` + `sqrt`，两方向求和）；`chamfer` 保持 squared L2 | `utils/loss_utils.py:9-45` | `tests/test_loss_metrics.py`；全部 16/16 通过 |
| small ResNet 的 `base` 预训练权重从未加载 | 逐层切片加载 ImageNet ResNet18；4 通道 conv1 的第 4 通道用 RGB 均值初始化；`--no_pretrained` 可关闭 | `models_PointSea/PointSea_small.py:19-150` | `tests/test_model_channels.py` |
| full/dilated 模型只支持 3 通道，dense 的 4 通道无法跑 | `ResEncoder(in_channels=3/4)`；4 通道时复制预训练 RGB、额外通道用均值；`train_unified.py` 统一 view 构建和 `--view_channels` | `models_PointSea/PointSea.py:42-80`、`PointSea_dilated.py:19-127`、`train_unified.py:25-49` | 3/4 通道 checkpoint 加载/前向测试 |
| dense 投影重复像素写入导致同 seed 结果不同 | 用 `scatter_reduce(amin)` 做确定性 first-hit（原始点优先，组内最小 index 优先），去掉重复 index 的 in-place 写 | `models_PointSea/mv_utils_densepointmap.py:93-127` | `tests/test_projectors.py::test_no_gt_dependency` |
| best epoch 在同一批 800 val 上选、又在这批上报 | 默认 `--val_ratio 0.5`，按类别分层切 400 val / 400 test；best 只在 val 上选；训练结束加载 best 在 test 上评一次并写 `final_test.json` | `train_unified.py:70-89`、`:267-280`、`utils/data_loaders.py:91-126` | 分层切分 400/400，8 类各 50 |
| `test_net` 按 batch 取 `taxonomy_id[0]`，batch>1 时类别统计错误 | 改为逐样本累计 CD_L1/CD_L2/DCD/F1；类别计数正确 | `train_unified.py:283-420` | CPU batch 2/12 验证 |
| 只报 CD-L1，且 dense eval 随机 | 同时报 CD-L1/CD-L2；dense 固定每 batch/重复 seed，保存/恢复 RNG；`--val_repeats/--eval_repeats` | `train_unified.py:283-420`、`scripts/eval_checkpoint.py` | CPU eval smoke |
| eval batch 与训练 batch 不同，BN 统计量不同 | 最终 test loader 用 `cfg.TRAIN.BATCH_SIZE`；`eval_checkpoint.py --batch_size 12`；README 说明 | `train_unified.py:81-89`、`README.md` | batch 1 vs 12 差异已实测 |
| README 把 Completion3D 小模型结果写成 SOTA 对比 | 改为 “Legacy result”，明确 4 条不能声称 SOTA 的理由；加公平协议和重训命令 | `README.md` | — |

**单元测试**：`python -m unittest discover -s tests -v` -> 16 passed。
**CPU fallback**：`scripts/cpu_pointnet2.py` 提供 FPS/gather/grouping 的纯 PyTorch 实现，5M 模型 CPU 单样本前向约 0.3–0.4s；batch 12 约 8–10s/批。仅用于复核，不用于训练。

---

## 11. GPU 状态与重训 runbook

### 11.1 2026-12-13 之前的阻塞（已解决）

- `nvidia-smi` 报 `Failed to initialize NVML: Unknown Error`；
- `strace` 显示 `openat("/dev/nvidiactl", O_RDWR) = -1 EACCES`；
- `/proc/driver/nvidia/gpus/.../information` 能看到 GTX 1070，`nvidia/nvidia_uvm/nvidia_drm` 都是 580.159.03，**不是驱动版本不匹配**；
- 容器的 device cgroup 没有给当前进程写 `/dev/nvidiactl` 的权限；`sudo` 又被 `no new privileges` 禁止；
- `torch.cuda.is_available()` 为 False（error 304），因此不能跑 GPU 训练/评测。

这是**容器权限/设备直通问题**，不是代码问题。2026-12-13 恢复 root/device 权限后，`nvidia-smi` 正常、`torch.cuda.is_available()` 为 True，fair 30ep 已经实际跑完（见 §14）。上面的 `strace` 记录保留作为历史排查依据；现在不需要再按“不可用”处理。

### 11.2 有 GPU 后的公平重训（Completion3D，先验证相对结论）

```bash
# 0) 环境检查
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

# 1) 修 loss + 预训练初始化 + held-out split 的 30ep 小模型
python train_unified.py --method pointsea --model small \
    --epochs 30 --batch_size 12 --val_ratio 0.5 --split_seed 0 \
    --output_dir pointsea_small_fair
python train_unified.py --method dense_pointmap --model small \
    --epochs 30 --batch_size 12 --val_ratio 0.5 --split_seed 0 \
    --val_repeats 1 --eval_repeats 3 --output_dir densemap_small_fair

# 2) 用同一 loss/同 split/同 seed 评 held-out test（不要用被选过的 val 报）
python scripts/eval_checkpoint.py --method pointsea --model small \
    --weights pointsea_small_fair/checkpoints/<timestamp>/ckpt-best.pth \
    --split test --val_ratio 0.5 --batch_size 12 --device cuda
python scripts/eval_checkpoint.py --method dense_pointmap --model small \
    --weights densemap_small_fair/checkpoints/<timestamp>/ckpt-best.pth \
    --split test --val_ratio 0.5 --batch_size 12 --repeats 3 --device cuda

# 3) 至少 3 个 split/seed，报 mean±std，而不是单个 best epoch
```

- **30 epoch 只能验证“修复后相对差距是否还在”**，不能补 SOTA 的洞。论文是 400 epoch、64.08M、ShapeNet-55/34/PCN。
- 训练脚本的 `chamfer_sqrt` 已修，`final_test.json` 会同时给出 CD-L1/CD-L2/DCD/F1；不要再拿 `best epoch` 单点值当结论。

### 11.3 要补“超过 SOTA”的洞，最低要求

1. **同 benchmark**：ShapeNet-55/34 或 PCN，而不是 Completion3D 8 类 val；用论文的 split/视角/难度。
2. **同模型规模/训练预算**：full 64M、400 epoch、lr 0.7/40；如果只想用 5M，结论只能限定在 “5M/30ep” 的 regime。
3. **同 CD 口径**：ShapeNet-55 用 squared (`cd_t`, `core/eval_55.py` 的 `cdl2`)；PCN 用 Euclidean (`cd_p`, `core/test_pcn.py` 的 `cdl1`)；两种都报。
4. **held-out test + 3 seeds + mean±std**；best epoch 只在 val 上选，test 只报一次。
5. **全指标**：CD、DCD、F1 都要；论文 PointSea ShapeNet-55 是 CD-L2 0.75 / DCD 0.532 / F1 0.485，不能只比 CD。
6. **投影器消融**：depth / depth+mask / continuous depth+mask / dense xyz+mask / dense 无随机扩充 / depth+随机 jitter；同 backbone、同 loss、同 epoch、同 seed。
7. **dense 的随机性**：现在投影已确定性 first-hit；如果还要随机高斯扩充，固定 seed 或平均 K 次并报方差。

只有满足这些，才能写 “beats PointSea”；否则只能写 “在 Completion3D 8 类 val、5M/30ep 下，Dense PointMap 比同规模 depth baseline 好”。

---

## 12. CPU 复核（batch 12，800 val，legacy checkpoints）

> 说明：这是用 CPU fallback 对**修复前**的 legacy checkpoint 做的复核，不是新训练结果。CPU 的 FPS/KNN 实现与 CUDA 有细微差异，绝对值会和日志略有出入；重点看两种方法在**同一 CPU 管线、同一 batch=12** 下的相对关系，以及实际 CD-L2。

评测脚本：`scripts/eval_checkpoint.py --batch_size 12`；原始 JSON/CSV 在 `results/eval_*_bs12_*.json`/`.csv`。

| 方法 | split | CD-L1 | CD-L2 | DCD | F1 | 说明 |
|---|---:|---:|---:|---:|---:|---|
| PointSea small | all 800, bs=12 | **27.4191** | **4.1087** | 0.7266 | 0.2086 | 与日志 27.4192/0.7266/0.2085 一致；legacy checkpoint |
| Dense PointMap small | all 800, bs=12, repeats=3 | **18.7350** | **1.7176** | 0.6770 | 0.3176 | 与日志 18.7380/0.6769/0.3178 一致；legacy checkpoint；旧随机投影 |

**结论**：

- CPU 复核**精确复现了 legacy 表格**：PointSea 27.4191（表 27.42）、Dense 18.7350（表 18.74），DCD/F1 也在小数点后 3 位一致。这说明表本身不是编的，**相对提升是真实的**（同设置下 dense CD-L1 低 31.7%、CD-L2 低 58.2%、F1 0.318 vs 0.209）。
- 但**实际 CD-L2 是 4.11 / 1.72，不是 0.75 的“好 53%”**：raw 下 PointSea 比论文差 5.5 倍、Dense 差 2.3 倍；按 Completion3D 约 0.57 的尺度归一化后约 16.7 倍 / 7.0 倍。Dense 只是“比同规模 depth baseline 好”，**并没有打败论文的 PointSea**。
- 注意：这是修复前 legacy checkpoint + 旧随机投影的结果；当前代码的 loss/初始化/确定性投影已改，**必须重训**才能评价新协议下的方法。不能把这张 legacy 表当成当前代码的结果或 SOTA 证据。

Batch-1 复核（同一 legacy PointSea，3 个样本）CD-L1 20.67、CD-L2 2.20；batch-12 的 12 个样本 CD-L1 23.14、CD-L2 2.85。**BN 使用 batch 统计量，batch 1 与 12 的指标不可混用**；原始日志和这张表是 batch 12。

---

## 13. 仍需要做的验证

- [x] GPU 恢复后用修复后的 loss/初始化重跑 pointsea 与 dense_pointmap 的 30ep 小模型（已完成；见 §14）。
- [x] 用 `scripts/eval_checkpoint.py --batch_size 12` 复核 legacy 表格（已完成：27.4191/18.7350，实际 CD-L2 4.11/1.72）。
- [x] fair 30ep 的 held-out 400 test（已完成：Dense 20.29 vs PointSea 22.07，见 §14）。
- [x] canonical ShapeNet55 官方 test 10,518、5M/30ep（已完成：PointSea CD-Avg 2.049 / Dense 2.030，见 §15）。
- [ ] 用 `--split test` 在修复后重训的 held-out test 上各报一次；不要用 val 的 best。
- [ ] full 64M + 400 epoch + ShapeNet-55/PCN；3 seeds。
- [ ] 投影器消融（depth+mask、continuous depth+mask、dense 无随机扩充、depth+jitter）。
- [ ] 把 legacy 表格替换成新结果；在新结果出来前，README 的 “Legacy result” 不要被引用成 SOTA。

---

## 14. 修复后的 fair 30ep GPU 结果（2026-12-14）

完整报告：[`fair_30ep_results.md`](fair_30ep_results.md)；曲线：`imgs/fair_30ep_curves.png`；日志：`logs/fair_train.log`。

### 14.1 协议

- 5.05M `small`，30 epoch，batch 12，seed 1；**Euclidean loss**；ImageNet 预训练 scaled ResNet18；4 通道输入。
- 800 val 按类别分层切 **400 val / 400 held-out test**（`--val_ratio 0.5 --split_seed 0`）；best 只在 val 上选。
- PointSea：depth+ones；Dense：xyz+mask，确定性 first-hit，final test 3 次随机投影平均。
- 官方 Completion3D test 本地没有 GT；这里的“test”是 held-out 400 val，不是官方 server test。

### 14.2 结果（held-out 400）

| 方法 | best val CD-L1 | best epoch | held-out CD-L1 | CD-L2 | DCD | F1 |
|---|---:|---:|---:|---:|---:|---:|
| PointSea (depth) | 21.1519 | 12 | 22.0715 | 2.5545 | 0.7019 | 0.2566 |
| **Dense PointMap** | **19.5785** | 25 | **20.2856** | **2.2746** | **0.6836** | **0.3052** |

Dense 在 held-out 上四项都更好：

- CD-L1：20.2856 vs 22.0715 → **8.1% lower**
- CD-L2：2.2746 vs 2.5545 → **11.0% lower**
- DCD：0.6836 vs 0.7019 → **2.6% lower**
- F1：0.3052 vs 0.2566 → **19.0% higher**

### 14.3 怎么解读

- **Dense 确实赢了同规模 PointSea**，而且不是 best-epoch 偶然：Dense 的 val 曲线在 epoch 20 后稳定在 ~20；PointSea 在 ep12 峰值 21.15 后震荡到 42，最后 ep30 23.24。
- **但优势比 legacy 小很多**：legacy 的 CD-L1 差 31.7%、F1 差 52%；fair 只有 8.1%/19%。修复 loss/预训练初始化后，depth baseline 从 legacy 27.42 提升到 fair 22.07，Dense 从 18.74 变成 20.29（不同 split/口径，不能逐位比），大部分 legacy 差距是 baseline 被削弱造成的。
- **仍然不是 SOTA**：论文 PointSea ShapeNet-55 是 CD-L2 0.75 / DCD 0.532 / F1 0.485；fair Dense 2.27/0.684/0.305，按尺度 0.328 粗归一化约 6.9，仍约为论文 9 倍；PointSea 约 7.8，约 10 倍。5M/30ep/Completion3D 的结果不能补 SOTA 的洞。
- **下一步**：seeds 2/3 的 mean±std；full 64M + 400 epoch + ShapeNet-55/PCN；投影器消融；官方 test/server。

---

## 15. ShapeNet55 官方 test：5M/30ep 结果（2026-12-16）

完整报告：[`shapenet55_30ep_results.md`](shapenet55_30ep_results.md)；曲线：`imgs/shapenet55_30ep_val.png`；日志：`logs/shapenet55_train.log`。

### 15.1 协议

- canonical PoinTr `shapenet_pc`（52,470 个 `.npy`），不是 Projected-ShapeNet55/34。
- 5.05M `small`，30 epoch，batch 12，seed 1；squared CD（`get_loss_PM(..., sqrt=False)`），8192 点输出（step1=4/step2=8）。
- train.txt 41,952 分层切 37,755 train / 4,197 val；官方 test 10,518 只在最后评一次。
- 官方 test：8 个固定视角 × easy/median/hard；best epoch 29（两个方法都是，仍在改进）。

### 15.2 结果

| 方法 | CD-S | CD-M | CD-H | CD-Avg | DCD avg | F1 avg |
|---|---:|---:|---:|---:|---:|---:|
| PointSea small | 1.455 | 1.839 | 2.852 | 2.049 | 0.682 | 0.222 |
| Dense PointMap small | 1.424 | 1.816 | 2.849 | 2.030 | 0.683 | 0.224 |
| 论文 PointSea (64M/400ep) | 0.43 | 0.64 | 1.19 | **0.75** | 0.532 | 0.485 |

### 15.3 解读

- **在正确的 ShapeNet55 benchmark 上，Dense 没有明显赢**：CD-S/M 低 2.1%/1.3%，CD-H 基本持平，CD-Avg 低 0.9%；DCD 持平，F1 +1.0%；**hard 模式的 DCD/F1 反而更差**。单 seed 下这是 ~1% 的差别，不能称为“打败”。
- **legacy 的 31.7% 和 fair Completion3D 的 8.1% 都没有在 ShapeNet55 上复现**：投影器带来的优势对 benchmark/模型预算很敏感，之前的大差距主要来自被削弱的 baseline。
- **两者都远差于论文**：论文 CD 0.43/0.64/1.19、DCD 0.532、F1 0.485；5M/30ep 是 2.4–3.4 倍 CD、明显更差 DCD/F1。full 64M/400ep 才可能补 SOTA 的洞，GTX 1070 不现实。
- best epoch 29/30；30 epoch 还没收敛，所有结论都是小模型/短 schedule 的 probe。

### 15.4 下一步

- 3 个 seed 的 mean±std，确认 ~1% 是否只是噪声；
- full 64M + 400 epoch + ShapeNet55（需要更大 GPU）；
- 投影器消融；官方 test 的 accepted protocol。
