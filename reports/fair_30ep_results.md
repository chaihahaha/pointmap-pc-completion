# Fair 30-epoch result: Dense PointMap vs PointSea

Run date: 2026-12-13 10:22 → 2026-12-14 05:49 (CST). GPU: GTX 1070 8GB.
This is the **fixed protocol** run, not the legacy pre-fix table.

## Protocol

- 5.05M-parameter `small` backbone, 30 epochs, batch size 12, Adam lr 1e-4 (warmup).
- Training loss: **Euclidean CD** (`sqrt=True`; two directional means summed), not the old Manhattan `norm=1`.
- Image encoder: **ImageNet-initialized scaled ResNet18** (4-channel conv1; the old small runs trained it from scratch).
- PointSea: 4-channel input = 3-channel depth + all-ones channel.
- Dense PointMap: 4-channel input = normalized x/y/z + mask; deterministic first-hit projection, random Gaussian expansion.
- **400 val / 400 held-out test**, stratified by category from the 800 Completion3D val shapes (`--val_ratio 0.5 --split_seed 0`).
- Best checkpoint selected on val CD-L1 only; final held-out test reported once.
- Train seed 1. Dense final test averages 3 stochastic projections (`--eval_repeats 3`); PointSea is deterministic.
- The official Completion3D test set has no GT locally; this "test" is the held-out 400 val shapes, not the official server test.

## Held-out test result (400 samples)

| Method | best val CD-L1 | best epoch | **held-out CD-L1** | **CD-L2** | **DCD** | **F1** |
|---|---:|---:|---:|---:|---:|---:|
| PointSea (depth) | 21.1519 | 12 | **22.0715** | **2.5545** | **0.7019** | **0.2566** |
| **Dense PointMap** | 19.5785 | 25 | **20.2856** | **2.2746** | **0.6836** | **0.3052** |

Dense vs PointSea on the held-out test:

- CD-L1: **20.2856 vs 22.0715 → 8.1% lower**
- CD-L2: **2.2746 vs 2.5545 → 11.0% lower**
- DCD: **0.6836 vs 0.7019 → 2.6% lower**
- F1: **0.3052 vs 0.2566 → 19.0% higher**

Dense wins all four metrics, and wins CD-L1 on 7/8 categories (the chair
category is slightly worse in CD-L1 but better in F1/DCD). The relative gain is
**not** a best-epoch artifact: Dense's val curve is stable around 20 after
epoch 20, while PointSea peaks at epoch 12 and then oscillates up to 42.

## The legacy 32% gap was inflated

| | legacy (pre-fix) | fair (fixed) |
|---|---:|---:|
| PointSea CD-L1 | 27.42 | 22.07 (held-out) |
| Dense CD-L1 | 18.74 | 20.29 (held-out) |
| Dense advantage in CD-L1 | **31.7%** | **8.1%** |
| Dense advantage in F1 | **52%** | **19%** |

Fixing the Manhattan loss and the from-scratch image encoder improved the
depth baseline much more than Dense PointMap. Under the fair protocol the
projector change is still a real gain, but it is **modest**, not the huge
"32% / 52%" gap in the legacy table.

## Still not SOTA

The paper's PointSea on ShapeNet-55 reports **CD-L2 0.75, DCD 0.532, F1 0.485**.
The fair run's Dense result is CD-L2 **2.27**, DCD **0.684**, F1 **0.305** on
Completion3D held-out. Even after the rough max-norm scale correction
(Completion3D ~0.573 vs ShapeNet-55 unit sphere), Dense is about **6.9**
squared-CD, i.e. ~9x the paper number; PointSea is ~7.8, ~10x. Both are far
from the paper's PointSea. This is a **5M/30-epoch/Completion3D** comparison,
not a SOTA claim.

## Next steps

1. Run seeds 2 and 3 for both methods; report mean ± std on the same 400/400 split.
2. Full 64M model, 400 epochs, lr 0.7 every 40, on ShapeNet-55/34 or PCN; use the
   paper's CD convention (`cdl2` for ShapeNet-55, `cdl1` for PCN) and report F1/DCD.
3. Ablate the projector: depth, depth+mask, continuous depth+mask, dense xyz+mask,
   dense without random expansion, depth+jitter; same loss/epochs/seed.
4. Use the official test/server where available; do not call the held-out
   Completion3D val split "SOTA".

## Artifacts

- Training log: `logs/fair_train.log`
- Final test JSONs:
  - `pointsea_small_fair_pointsea/logs/2026-12-13T10-22-17.553137/final_test.json`
  - `densemap_small_fair_dense_pointmap/logs/2026-12-13T20-46-17.114139/final_test.json`
- Best checkpoints:
  - `pointsea_small_fair_pointsea/checkpoints/2026-12-13T10-22-17.553137/ckpt-best.pth`
  - `densemap_small_fair_dense_pointmap/checkpoints/2026-12-13T20-46-17.114139/ckpt-best.pth`
- Per-epoch val metrics: `results/fair_30ep_val_metrics.json`
- Plot: `imgs/fair_30ep_curves.png`
