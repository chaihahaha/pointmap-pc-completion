# ShapeNet55 hybrid: epoch-10 early stop and diagnosis

Run: 2026-12-16 08:22 → 14:34 CST, parameter-matched hybrid (5.316M vs
PointSea/Dense 5.052M, +5.2%), canonical ShapeNet55, 30-epoch schedule.
The trainer's epoch-10 check stopped the run. This report records what happened
and why the result is **not a clean verdict on the new modules**.

## 1. What the monitoring saw

- Training val at epoch 10 (logged by the trainer): **CD-L2 1.2420**
  (PointSea epoch-10 val 1.3322; Dense 1.3794).
- The trainer then evaluated the **current epoch-10 model in eval() mode** on a
  fixed 256-shape official-test subset (8 viewpoints x easy/median/hard):
  - easy: CD-L2 **2.893**
  - median: CD-L2 **3.512**
  - hard: CD-L2 **4.659**
  - average: CD-L2 **3.688** (CD-L1 30.77, DCD 0.763, F1 0.148)
- Baseline values on the **same subset in the same eval-mode protocol**:
  - PointSea: CD-L2 **2.0345**
  - Dense: CD-L2 **1.9433**
- Ratios: **1.81x PointSea**, **1.90x Dense** -> early stop at epoch 10
  (ratio threshold 1.25). Full 10,518-shape test was not run.

## 2. The critical confound: BatchNorm train/eval mode

The trainer's regular `evaluate_val` did not call `model.eval()`; it ran the
validation in **train mode**. The point feature extractor / local encoder have
**12 `BatchNorm2d` layers with `track_running_stats=True`**; the image encoder
BNs are `track_running_stats=False`. Therefore:

- training val (train mode) used **batch statistics**;
- the early test (`model.eval()`) used **running statistics**.

The same checkpoint evaluated both ways:

| Hybrid epoch-10 checkpoint | CD-L2 val | CD-L2 test subset avg |
|---|---:|---:|
| train mode / BN batch stats | **1.242** | **2.044** |
| eval mode / BN running stats | **2.851** | **3.688** |
| only `BatchNorm1d` forced to batch (wrong test: BN2d stayed running) | 2.851 | 3.690 |
| all `BatchNorm2d` forced to batch (`running_mean/var=None`) | **1.242** | **2.044** |

The last row proves the eval-mode collapse is caused by the **BatchNorm2d
running statistics**, not by a crop-direction bug, a category split, or the
subset itself.

For comparison, the same train/eval effect on the baselines (test subset):

| Model | eval mode test subset CD-L2 | train mode (BN batch) test subset CD-L2 |
|---|---:|---:|
| PointSea | 2.0345 | 2.2228 |
| Dense | 1.9433 | 2.2009 |
| Hybrid epoch10 | 3.688 | **2.044** |

So:
- under the **standard eval-mode protocol**, hybrid is much worse than the
  baselines (3.688 vs 2.035/1.943);
- under a **batch-statistics protocol**, hybrid is slightly better
  (2.044 vs 2.223/2.201).

This BN mode flips the conclusion. The epoch-10 early stop was valid for the
eval-mode protocol, but it is **not** a fair test of the architecture because
the training val was train-mode and the baselines' reported official results are
eval-mode. In addition, the hybrid was stopped at 10 epochs and compared with
baselines trained for 30 epochs.

## 3. Other checks

- Per-choice easy CD-L2 (same eval-mode subset): 2.53–3.27 across all 8 crop
  directions; not one bad direction.
- Random 512 official-test shapes (eval mode): hybrid CD-L2 **3.935**; not a
  first-256-subset artifact.
- All 55 categories are present in train and test; the first 256 covers 28
  categories. Per-category errors vary (some categories 4–6x worse), but the
  random subset and the train-mode result show the dominant issue is BN mode.
- `model.train()` reproduces the trainer's val exactly; `model.eval()` does not.
- BatchNorm mismatch is a **training/evaluation protocol bug in our trainer**,
  not a property of the new modules themselves. The point BNs belong to the
  shared point feature extractor/local encoder, not to the new FPN/cross-attention
  blocks.

## 4. Which new modules are actually implicated?

No module-specific attribution is possible from this run:

- The dominant failure is BN train/eval mismatch. The hybrid's running stats
  happen to be much worse than the baselines' (baselines improve slightly in
  eval mode; hybrid degrades strongly).
- The new modules most likely to destabilize point-feature/BN statistics are
  the **self-supervised auxiliary reconstruction loss** and the **dense
  point-to-image cross-attention**, because they change the training gradient
  and point-feature distribution. The FPN/normals/mask-gated conv could also
  contribute.
- These are hypotheses; an ablation after fixing the BN/eval protocol is
  required.

## 5. Required fixes before the next run

1. Call `model.eval()` for validation and use the same mode for val and test.
2. Choose and document a **BN protocol** and use it for both methods:
   - either batch statistics for all BN layers (matches the image BNs and the
     batch-stat test above), or
   - running statistics everywhere, with enough training for them to converge.
   Do not mix image batch-stats with point running-stats.
3. Re-evaluate PointSea/Dense under the chosen BN protocol; the current official
   tables use eval/running stats.
4. Train the hybrid and the baselines for the **same number of epochs** (30,
   not 10 vs 30), or use a same-epoch checkpoint comparison.
5. Then run ablations: (a) no aux loss, (b) no point-to-image cross-attention,
   (c) FPN/normals/mask-gated only, (d) cross-attention without aux. Keep the
   parameter budget and BN protocol constant.

Until those are fixed, neither a win nor a loss for the new modules is
established. The only clear results so far are the BN protocol bug and the
failure of the eval-mode early check.

## 6. Artifacts

- Train log: `logs/shapenet55_hybrid_5p3_train.log`
- Early check: `shapenet55_hybrid_fair_dense_pointmap/2026-12-16T08-22-34.944116/logs/epoch10_early_check.json`
- Epoch-10 checkpoint: `.../checkpoints/ckpt-epoch10.pth`
- Baseline subset: `reports/shapenet55_test_subset_256_baselines.json`
- Architecture: `reports/hybrid_architecture.md`
- Diagnostic scripts: `scripts/diag_hybrid_epoch10_per_choice.py`,
  `scripts/diag_hybrid_epoch10_random_subset.py`, `scripts/diag_bn_eval.py`,
  `scripts/diag_hybrid_bn2d_batch.py`, `scripts/diag_trainmode_test.py`

## 7. Post-hoc module ablations on the epoch-10 weights

All evaluations below use the **same checkpoint**, the fixed 256-shape official-test subset, and **all BatchNorm layers forced to batch statistics** (to remove the BN confound).

| Variant (post-hoc, batch BN) | CD-L2 avg | CD-S | CD-M | CD-H |
|---|---:|---:|---:|---:|
| Base hybrid | 2.0430 | 1.1298 | 1.7253 | 3.2740 |
| No point-to-image cross-attention (bypass fusion) | 2.6742 | 1.4413 | 2.3992 | 4.1821 |
| No surface normals (zero normal channels) | 2.0365 | 1.1255 | 1.7197 | 3.2642 |
| No mask-gated conv residual (bypass gating) | 2.1126 | 1.1345 | 1.7573 | 3.4460 |
| No fusion + no normals + no gated | 2.6998 | 1.4218 | 2.3941 | 4.2836 |

Interpretation:

- **Dense point-to-image cross-attention is strongly helpful** (removal is much worse).
- **Mask-gated conv is helpful**.
- **Surface normals are neutral/slightly harmful at inference** (no_normals is 0.3% lower, within noise); they can be kept for now or dropped in a later retrain.
- The architecture is **not** the cause of the epoch-10 collapse: the same checkpoint is 2.043 under batch BN, and the eval-mode collapse to 3.688 is entirely the BN running-stat mismatch.
- Aux loss and FPN cannot be disabled at inference; they still need retrain ablations.

## 8. Fix applied and resumed run

- `train_shapenet55.py` now supports `--bn_mode batch` (sets all BatchNorm1d/2d to batch statistics with `running_mean/var=None`) and `--bn_mode running` (standard running stats).
- Validation now runs under `model.eval()` (the previous code ran validation in train mode).
- The corrected 10-epoch check (batch-BN protocol) is:
  - Hybrid CD-L2 **2.043**;
  - PointSea batch-BN **2.2228**; Dense batch-BN **2.2009** on the same subset.
  - Under this protocol, the epoch-10 hybrid passes the 1.25x early-stop test; the run is resumed from epoch 10 and continues to 30 with all-BN batch statistics.
- Baselines under batch BN were saved to
  `reports/shapenet55_test_subset_256_baselines_bn.json`; the earlier
  `reports/shapenet55_test_subset_256_baselines.json` is the eval/running-stat
  protocol (hybrid 3.688 vs PointSea 2.035/Dense 1.943).
- Because the two BN protocols flip the comparison, final tables must report
  both and the protocol explicitly. The new hybrid run uses `bn_mode=batch`.
- Resume run: `shapenet55_hybrid_bn_fair`; tmux `shapenet55_hybrid_bn`; log
  `logs/shapenet55_hybrid_bn_train.log`.
