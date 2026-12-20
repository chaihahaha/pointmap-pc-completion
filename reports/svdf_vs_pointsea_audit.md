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

## Additional finding (important for the queued old-code baseline)

The **bd7c6e8 PointSea model** is not identical to the official 25bd30c PointSea:

- bd7c6e8 uses `pytorch3d.knn_points` for the SDG half-CD; official uses
  `metrics.CD.chamfer3D.dist_chamfer_3D.chamfer_3DDist`.
- bd7c6e8 sets image BN `track_running_stats=False`; official has no such loop.
- Both have 64,061,705 params at step4/8/merge256/local512.

The queued old-code baseline (not started) follows the user's instruction to use
bd7c6e8; its quoted method name now explicitly records these bd7c6e8 model
differences. If the user wants official 25bd30c PointSea instead, the model file
must be replaced and the method renamed; official PointSea requires the
Chamfer-3D extension (currently JIT fails on this host for missing Ninja).
