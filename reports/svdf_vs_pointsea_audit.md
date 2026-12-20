# Audit: is the "SVDFormer" in ShapeNet55 training actually PointSea?

## Answer

**No.** The `SVDFormer.py` used by the official repo's ShapeNet55 trainer is
original SVDFormer, not PointSea. It is also byte-identical in the official
repo, the fork's bd7c6e8, and the current working tree.

Hashes (SHA256):

- official `czvvd/SVDFormer_PointSea` commit 25bd30c `models/SVDFormer.py`:
  `14b77ce0c5b3718ffa0a2ee63cff6449658d4767a5fd9f15df1905cd4abd9542`
- fork bd7c6e8 `models/SVDFormer.py`:
  `14b77ce0c5b3718ffa0a2ee63cff6449658d4767a5fd9f15df1905cd4abd9542`
- current `models/SVDFormer.py`:
  `14b77ce0c5b3718ffa0a2ee63cff6449658d4767a5fd9f15df1905cd4abd9542`
- `diff` official vs bd7c6e8: **empty**.

## Architectural proof

SVDFormer (the file above):

- image encoder: `nn.Conv2d(1, feat_size, ...)` (1-channel depth),
  custom ResNet image layers (`get_img_layers`);
- one view attention: `self.viewattn = self_attention(128+256, 256)`;
- has an internal `SVFNet`; parameter count at step1=4/step2=8/merge=256/local=512
  is **44,299,705**.

PointSea (`models_PointSea/PointSea.py`):

- image encoder: `ResEncoder()` with 3-channel depth (ResNet18 stem);
- two view attentions (`viewattn1`, `viewattn2`) and `view_feature`;
- parameter count at the same config is **64,061,705**.

They are different models. The ShapeNet55 old trainer imports
`from models.SVDFormer import Model`; it does not import PointSea. The official
trainer's view path is also 1-channel `PCViews`, not PointSea's 3-channel
`PCViews_Real`.

## Why SVDFormer is not PointSea (paper-level)

- SVDFormer paper (arXiv:2307.08492) explicitly defines the depth input as
  `D ∈ R^{N_V × 1 × H × W}` (1 channel) and uses a feature fusion module at the
  intra-view level.
- PointSea paper (arXiv:2502.17053) explicitly says it is an improved version of
  SVDFormer: it adds **inter-view plus intra-view** fusion and a **path selection
  module** in the local stage. The official README also labels PointSea as the
  "IJCV 2025, journal extension of SVDFormer".
- Official `models/SVDFormer.py` has one view attention and 1-channel depth,
  matching SVDFormer; official `models_PointSea/PointSea.py` has two view
  attentions (`viewattn1/2`) and 64,061,705 params. They are distinct files and
  distinct models.

## bd7c6e8 was a modified PointSea (now removed from queue)

The bd7c6e8 PointSea model differs from official 25bd30c:
- bd7c6e8 uses `pytorch3d.knn_points` for SDG half-CD; official uses Chamfer3D;
- bd7c6e8 sets image BN `track_running_stats=False`; official does not.

The old bd7c6e8 queue was stopped and its scripts were removed. The new queued
baseline uses the clean official 25bd30c clone, official PointSea model
(sha256 `e4a91350...`), official Chamfer3D (Ninja installed; JIT tested OK), and
the official SVDFormer ShapeNet55 trainer with only the model import and
view-path swap plus named config changes. See
`reports/czvvd_25bd30c_pointsea_originaltrainer.md`.
