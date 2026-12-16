# Dilation diagnosis for Dense PointMap

## 1. 问题确认：dilation 确实做在了非常小的 feature map 上

`models_PointSea/PointSea_dilated.py` 使用 `scale=0.25` 的 ResNet：

- 输入 224×224
- conv1 stride 2 → 112
- maxpool stride 2 → 56
- layer1 stride 1 → 56
- layer2 stride 2 → **28**
- layer3 stride 2 → **14**
- layer4 stride 2 → **7**

原来的 dilation 只传给 layer3/layer4，即作用在 **14×14 和 7×7** 的 feature map 上；最终 image feature 只有 **7×7 = 49 个 token**。随后 `viewattn` 对这 49 个 token 做 self-attention，再 `adaptive_max_pool1d` 成全局向量。对 7×7 来说，dilation=2 的 3×3 卷积已经覆盖接近整张图，且全局 attention 本身就能看到所有 token，所以 dilation 的额外作用很小。

仓库里旧的 `dil2_iso` / `dil4_iso` 日志（Completion3D，仅 5 epoch，旧 loss）也吻合：

| 方法（Completion3D 5ep，旧代码） | CD |
|---|---:|
| Dense 无 dilation | 25.0768 |
| Dense dil2（deep, 7×7） | 25.5002 |
| Dense dil4（deep, 7×7） | 27.0870（best ep4） |

**结论：你的记忆是对的；旧 dilation 位置在一个信息量很小的 7×7/14×14 深层 feature 上，作用有限。**

## 2. 修复：高分辨率 dilation

`PointSea_dilated.py` 新增 `output_stride` 参数：

- `output_stride=32`：原版 `/32`，7×7；
- `output_stride=16`：layer3/4 不降采样，输出 14×14；
- `output_stride=8`：layer3/4 都不降采样，输出 28×28。

同时把 dilation 从 **layer2** 就开始应用，而不是只在最后两层：

- 224 → 28×28 feature map (784 tokens) 上做 dilated conv；
- image token 数从 49 提高到 784，view attention 能保留更多空间结构；
- 参数量仍是 5.05M，没有增加参数；显存开销来自更长的 attention 序列；
- 实测 batch 12 forward/backward：**6.16 GB peak，0.78 s/step**，可行。

当前已启动的运行：

- `output_stride=8`、`dilation=2`、Dense PointMap、5M/30ep、canonical ShapeNet55；
- tmux `shapenet55_dil_hi8`，日志 `logs/shapenet55_dil2_hi8_train.log`；
- GPU ~7.08 GB / 8 GB，约 1.1 it/s，预计 24h 左右训练 + 1.3h 官方 test；
- 对比目标：无 dilation Dense CD-Avg 2.030，PointSea 2.049。

注意：要严格区分“dilation 的贡献”和“高分辨率本身”的贡献，还需要一个 **output_stride=8、dilation=1** 的 control；如果 hi8+dilation 有效，下一步补这个 control。

## 3. 如果不用 dilation，哪些结构更可能帮助 pointmap？

按我的优先级：

1. **Dense point-to-image feature fusion / point→image cross-attention（最推荐）**  
   当前 image branch 最终被全局 pool，pointmap 的局部几何（x/y/z、边缘、遮挡）在解码器里几乎丢失。可以把当前 partial/coarse/fine 点投影到 3 个视角的 feature map，用 bilinear `grid_sample` 采样高分辨率特征，再和点特征 concat；或者让 point tokens 作为 query、image tokens 作为 key/value 做 cross-attention。这样点生成器能直接查询“它附近的 pointmap 特征”，比全局 pooling 更贴合数据结构的 2.5D 性质。

2. **FPN / U-Net 多尺度融合 + 高分辨率 skip**  
   不要只用 layer4 的 7×7；把 layer2/3/4 通过 FPN 或 U-Net decoder 融合，保留 28/14×14 的深度不连续性和边缘。高分辨率 dilated 只解决“感受野”，FPN 解决“多尺度细节”。

3. **Partial / gated convolution**  
   Dense PointMap 有大量空像素（mask=0）和 mask=1 的原点；普通卷积把 0 当真实几何。PartialConv/gated conv 可以让特征只在有效像素传播，更适合稀疏/变密度的 pointmap。

4. **多深度层 / 法线 / 曲率 / 梯度通道**  
   当前每像素只存一个点，遮挡后的表面丢失。可加 near/far 多层深度（仓库已有 `mv_utils_multidepth.py`）、surface normal、z 梯度、mask 距离变换；这些是 2.5D 几何更直接的先验。

5. **Geometry-aware tokenization / 局部 attention**  
   只在有效像素上建 token，用 local window attention、deformable attention 或 point transformer，而不是把 7×7 全局 pool；或者用 graph conv 在 2D 像素邻域上传播。

6. **Dense auxiliary supervision**  
   在 image encoder 上加深度/法线/occupancy 的辅助预测（或重构 pointmap），迫使高分辨率特征真正保留几何，而不是只服务分类式的全局特征。

7. **Multi-view visibility / epipolar fusion**  
   当前 3 视角只做特征 attention；可以加入视角可见性、遮挡 mask、跨视角对应关系，让 pointmap 的 3 个 view 真正利用几何一致性。

## 4. 结论

- **dilation 位置问题已确认并修复**：从 7×7 深层改到 28×28、从 layer2 开始；hi8 run 正在跑。
- **如果 hi8 dilation 仍没有明显收益**，第一优先不是继续调 dilation，而是做 **point→image dense feature sampling/cross-attention**，因为全局池化才是 pointmap 空间信息的主要瓶颈。
- 5M/30ep 的结果仍不能补论文 64M/400ep 的 SOTA 洞；但可以公平判断“这个结构改动是否对 pointmap 有帮助”。
