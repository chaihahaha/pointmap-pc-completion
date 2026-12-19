# Original PointSea source audit (2026-12-19)

## Official repository

- Clone: `https://github.com/czvvd/SVDFormer_PointSea.git`
- Path: `official_repos/czvvd_SVDFormer_PointSea`
- Commit: `25bd30c5572442b33160e78023567866c6ed42fc` (2025-10-16)
- README: PointSea paper points to this repository.
- Branch/tags: only `main`; no tags.

### What the official repo actually contains

- `models_PointSea/PointSea.py` — 64,061,705-param full PointSea model,
  `ResEncoder()` with 3-ch depth input, no `--method` abstraction.
- `models_PointSea/model_utils.py`, `mv_utils_zs.py`.
- `main_55.py` and `core/train_55.py` import **`models.SVDFormer.Model`** and
  train SVDFormer; `config_55.py` has SVDFormer-style step1=2/step2=4,
  batch=16, 300 epochs.
- No `train_unified.py`, no PointSea trainer, no `main_55` PointSea switch.
- Checked all commits/branches/tags/history: no PointSea ShapeNet55 training
  script was ever present.

## Fork initial commit

- Fork initial commit `bd7c6e8` adds `train_unified.py` / `train_pointsea.bat`,
  but `train_unified.py` imports `config_completion3d` (Completion3D) only; it
  is not a ShapeNet55 trainer.
- The fork's `PointSea_original.py` extracted from `bd7c6e8` is therefore only
  a pristine *model* file, not a complete original ShapeNet55 training system.
- The stale queue `full64m_orig_queue` used the current `train_shapenet55.py`
  around that model file; it was **not** an untouched original. It has been
  stopped and the misleading scripts removed.

## Consequence

An exact "original 64M PointSea + ShapeNet55, 30 epochs" run cannot be started
from a clean clone of either available repository because the PointSea
ShapeNet55 trainer is missing from the official repo and the old trainer only
supports Completion3D.

Possible paths (requires user decision):

1. Provide/point to the official PointSea ShapeNet55 trainer/config and run it
   in the clean official clone.
2. Use official PointSea model + official SVDFormer `core/train_55.py` with a
   single model-import change. This is the closest available adaptation but is
   **not** one-line-identical original; must be labeled as adapted.
3. Train the official/clean PointSea on Completion3D using the clean fork
   initial `train_unified.py`; different dataset, not the current 30-entry
   ShapeNet55 protocol.
4. Our current `full` (dense control) and `hybrid_full` (both using our
   trainer) continue unchanged; they are not original PointSea.

## Current state

- `full64m_pair` remains running (not stopped): full dense control + hybrid.
- No original PointSea baseline is running or queued after stopping the stale
  watcher.
- Official clone is kept for inspection at
  `official_repos/czvvd_SVDFormer_PointSea` (not part of the training queue).


## Follow-up 2026-12-19 (user instruction)

The user rejected the "no trainer" stopping point and instructed: use the fork's
`bd7c6e8` ShapeNet55 trainer (`main_55.py`/`core/train_55.py`, originally
SVDFormer), swap only the model to PointSea, do not change network structure, and
put every modification in the method name.

A clean clone at `original_repos/fork_bd7c6e8_pointsea` is now used. The old
trainer is run with:
- model import swapped to `models_PointSea.PointSea.Model`;
- input view renderer switched from SVDFormer's 1-channel `PCViews` to PointSea's
  3-channel `PCViews_Real` (and the unsqueeze removed), because PointSea expects
  3-channel depth;
- network config 2/4/1024/1024 -> 4/8/256/512; batch 16->8; epochs 300->30;
- all other old-code behavior kept and documented in
  `reports/bd7c6e8_pointsea_originaltrainer.md`.

This is not an untouched official PointSea trainer (none exists in the official
repo), but it is the user's specified old-code path with every change named.
Queued after current `full64m_pair`.
