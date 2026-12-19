# Full 64M pair: original PointSea vs hybrid, 30 epochs

**ERRATUM (2026-12-19):** the currently running `full` job uses
`--method dense_pointmap` and 4-channel dense pointmaps. It is **not** the
original PointSea. It is a full PointSea architecture + Dense PointMap control.
Exact original PointSea is NOT queued: the clean official repository was
cloned and audited; it contains the PointSea model but no PointSea ShapeNet55
training script. See `reports/original_pointsea_source_audit.md`.

Goal (as originally intended, and now corrected in the queue): train the
**original 64.08M PointSea** and the **64.07M Hybrid** with the same ShapeNet55
configuration for 30 epochs.

## Parameter alignment

| Model | Parameters | Difference |
|---|---:|---:|
| Original full PointSea (`models_PointSea/PointSea.py`) | 64,064,841 | — |
| Full Hybrid (`models_PointSea/PointSea_hybrid_full.py`) | 64,070,669 | +5,828 (+0.009%) |

Full Hybrid uses the full backbone/decoder widths (ResNet18 / 512 image channels,
point feature 256, channel 64, SDG 128, SDG_l 128), plus FPN/high-resolution
pointmap encoder, surface normals, mask-gated conv, dense point-to-image
cross-attention, and auxiliary pointmap reconstruction. To pay for the added
modules while staying at 64M, the full hybrid's SDG hidden width is 760 instead
of the original 768 (SDG_l remains 512); total parameters match to 0.009%.

## Shared training configuration

- Dataset: canonical ShapeNet55; 37,755 train / 4,197 val; official test 10,518.
- 30 epochs, batch size **8**, optimizer Adam, lr 1e-4, StepLR (step 2, gamma
  0.98), seed 1, split seed 0, val ratio 0.1.
- output: 8192 points (step1=4, step2=8), merge_points 256, local_points 512,
  view distance 1.5.
- Dense PointMap views (4ch); hybrid adds computed normals internally.
- BN protocol: **all BatchNorm layers use batch statistics** (`--bn_mode batch`);
  validation/test use `model.eval()`.
- Hybrid auxiliary loss weight 0.1; original PointSea has no auxiliary loss.
- Full official test: 3 crop levels x 8 viewpoints.
- No early stopping; both models train all 30 epochs.

## Batch size and runtime

- Batch 8 fits both models on the GTX 1070 8GB: test peak ~5.33GB (original)
  and ~5.68GB (hybrid); batch 12/16 OOM.
- One-step timing: original ~0.65 s/batch, hybrid ~0.76 s/batch at batch 8.
- Training estimate: original ~25-26h, hybrid ~30h for 30 epochs; plus
  validation and full final test (~6h each). Total pair ~3 days.

## Files

- Full hybrid: `models_PointSea/PointSea_hybrid_full.py`.
- Shared trainer: `train_shapenet55.py` (`--model full|hybrid_full`).
- Launch: `scripts/run_full64m_pair.sh`; log `logs/full64m_pair.log`.
- Outputs: `shapenet55_full_64m_fair`, `shapenet55_hybrid_full_64m_fair`.
