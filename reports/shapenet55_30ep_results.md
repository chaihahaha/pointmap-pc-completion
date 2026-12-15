# ShapeNet55 30-epoch small-model result

Run: 2026-12-14 12:57 → 2026-12-15 09:13 (PointSea), 2026-12-15 09:13 → 2026-12-16 03:52 (Dense), CST. GPU: GTX 1070 8GB.

This is the **canonical ShapeNet55** benchmark (PoinTr `shapenet_pc`, 52,470 clouds),
not the Projected-ShapeNet55/34 benchmark. The model is the fork's **5.05M
`small`** backbone, **30 epochs**, not the paper's 64.08M / 400 epoch model.

## Protocol

- Data: canonical ShapeNet55 (`datasets/ShapeNet55/shapenet_pc`, 52,470 `.npy`);
  train.txt 41,952, test.txt 10,518.
- Stratified 90/10 split of train: **37,755 train / 4,197 val**; best checkpoint on
  val CD-L2; official test 10,518 evaluated once.
- Loss: squared CD (`get_loss_PM(..., sqrt=False)`), matching the paper's
  ShapeNet55 `ell^2` convention.
- Output: 8192 points (`step1=4`, `step2=8`), `merge_points=256`,
  `local_points=512`; 4-channel views; ImageNet-initialized scaled ResNet18.
- Official test: 8 fixed viewpoints x easy (1/4), median (1/2), hard (3/4) crops.
- Seed 1; Dense uses deterministic first-hit + random Gaussian expansion.
- Best epoch for both models: **29** (still improving at the end of 30 epochs).

## Official test result (10,518 shapes, CD-L2 = squared CD)

| Method | CD-S | CD-M | CD-H | CD-Avg | DCD avg | F1 avg | best val CD-L2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PointSea small | 1.455 | 1.839 | 2.852 | **2.049** | 0.682 | 0.222 | 1.024 (ep29) |
| Dense PointMap small | 1.424 | 1.816 | 2.849 | **2.030** | 0.683 | 0.224 | 0.997 (ep29) |
| Paper PointSea (64M/400ep) | 0.43 | 0.64 | 1.19 | **0.75** | 0.532 | 0.485 | — |

### Dense vs PointSea (same 5M/30ep setup)

- CD-S: 1.424 vs 1.455 → **2.1% lower**
- CD-M: 1.816 vs 1.839 → **1.3% lower**
- CD-H: 2.849 vs 2.852 → **0.1% lower** (tie)
- CD-Avg: 2.030 vs 2.049 → **0.9% lower**
- DCD avg: 0.683 vs 0.682 → **0.1% worse** (tie)
- F1 avg: 0.224 vs 0.222 → **1.0% higher**
- Hard-mode DCD/F1: **worse** than PointSea (DCD 0.736 vs 0.730, F1 0.191 vs 0.194)
- Best val: 0.997 vs 1.024 → 2.7% lower.

## Interpretation

1. **No convincing win on the correct benchmark.** Dense PointMap is marginally
   better on easy/median CD and F1, but the overall difference is **~1%** and it
   is **worse on hard-mode DCD/F1**. This is a single seed; a ~1% difference is
   not evidence of a meaningful advantage.
2. **The large legacy gap does not survive the correct benchmark.** The old
   Completion3D table claimed 31.7% lower CD and 52% higher F1; the fair
   Completion3D result was 8.1%/19%; on ShapeNet55 official test it is ~1% or
   mixed. The projector-only change is not a robust accuracy gain.
3. **Both are far from the paper.** The paper's PointSea is CD 0.43/0.64/1.19
   (CD-Avg 0.75), DCD 0.532, F1 0.485. Our 5M/30ep models are 2.4–3.4x worse in
   CD and clearly worse in DCD/F1. Full 64M/400ep training is required for a SOTA
   comparison and is not feasible on the GTX 1070.
4. Both models are still improving: best epoch is 29/30. The 30-epoch comparison
   is a small-model, short-schedule probe, not a converged benchmark result.
5. Best val is easy-crop, single fixed partial; the official test averages 8
   viewpoints x 3 crop levels. The test is the harder, paper-style protocol.

## Artifacts

- Training log: `logs/shapenet55_train.log`
- Final test JSONs:
  - `shapenet55_small_fair_pointsea/2026-12-14T12-57-39.469331/logs/final_test.json`
  - `shapenet55_small_fair_dense_pointmap/2026-12-15T09-13-03.600585/logs/final_test.json`
- Checkpoints:
  - `shapenet55_small_fair_pointsea/2026-12-14T12-57-39.469331/checkpoints/ckpt-best.pth`
  - `shapenet55_small_fair_dense_pointmap/2026-12-15T09-13-03.600585/checkpoints/ckpt-best.pth`
- Val curves: `imgs/shapenet55_30ep_val.png`
- Per-epoch val metrics: `results/shapenet55_30ep_val_metrics.json`

## Next steps

- 3 seeds on ShapeNet55 to decide whether the ~1% edge is real.
- Full 64.08M / 400 epochs, lr 0.7 every 40, on ShapeNet55 (requires a bigger GPU).
- Projector ablations (depth, depth+mask, continuous depth+mask, dense xyz+mask,
  dense without random expansion, depth+jitter).
- Report paper-style CD-S/M/H, DCD, F1; no SOTA claim from this 5M/30ep run.
