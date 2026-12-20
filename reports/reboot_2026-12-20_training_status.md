# Reboot impact, 2026-12-20

## Facts

- Host boot: **2026-12-20 19:33:24 CST** (uptime at 22:28: 2h54m).
- All tmux/training sessions from before the reboot were gone.
- Current time of check: 2026-12-20 22:28 CST.

## What was affected

### Full dense control ("fake PointSea") — completed before reboot; no resume

- `shapenet55_full_64m_fair_dense_pointmap` final official test completed
  **2026-12-20 10:08:30**, before the reboot.
- It is **full PointSea architecture + Dense PointMap input + batch-BN**, not
  original PointSea. Per the user's instruction, it is not resumed.
- Final test results (recorded):
  - easy: CD_L2 0.8547, DCD 0.5691, F1 0.3380
  - median: CD_L2 1.5372, DCD 0.6300, F1 0.2766
  - hard: CD_L2 2.9483, DCD 0.7135, F1 0.2075

### Full 64M hybrid — interrupted during epoch 8; resumed

- `shapenet55_hybrid_full_64m_fair_dense_pointmap/2026-12-20T10-08-41.185775`
- Completed epochs 1–7, last best checkpoint **epoch 7, val CD_L2 1.021897**
  saved 2026-12-20 18:51:35.
- Reboot happened during epoch 8; epoch 8 was not saved. Best checkpoint is intact
  (model + optimizer + epoch 7 val), so resume from epoch 7 (redo epoch 8).
- Resume first attempt failed because BN-batch checkpoints have no running stats
  and the trainer loaded the checkpoint before switching BN to batch mode.
  Fixed `train_shapenet55.py` to call `set_bn_batch` before `load_state_dict` in
  `--bn_mode batch` resume.
- Resume launched **2026-12-20 22:29:27** with `--resume_ckpt <epoch7 best>`,
  `--resume_best_epoch 7`, same model/config; log:
  `logs/full64m_hybrid_resume7.log`; output:
  `shapenet55_hybrid_full_64m_fair_resume7_dense_pointmap`.
- Resume log confirms: `Resuming ... at epoch 8; optimizer LR=[9.41192e-05];
  scheduler=StepLR(last_epoch=7)`.
- Remaining: epochs 8–30 (23 epochs × ~4318s ≈ 27.6h) + final easy/median/hard
  test. GPU is active (≈7.4GB, 100%).

### bd7c6e8 old-code "true original" baseline — had not started

- The old-code queue watcher (`full64m_bd7c6e8_queue`) was waiting for the pair
  to finish; the hybrid never finished before the reboot, so the old-code
  baseline **never started**. No weights/progress lost.
- The watcher tmux died in the reboot. It was requeued behind
  `full64m_hybrid_resume` at 22:29:52 (`full64m_bd7c6e8_queue`).
- No old-code preflight/training process is running while hybrid resumes.

## Bottom line

- Fake dense control: complete, not resumed.
- Hybrid: recoverable from epoch 7; resumed and running; lost about one partial
  epoch (plus downtime), not the first 7 epochs.
- Old-code baseline: not started; no loss; requeued.
