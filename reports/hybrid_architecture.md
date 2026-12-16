# Hybrid PointMap architecture (new method)

The high-resolution dilation run was stopped on 2026-12-16; this is the
follow-up that combines the pointmap-oriented ideas discussed in
`reports/dilation_diagnosis.md`.

Model file: `models_PointSea/PointSea_hybrid.py`
Launch script: `scripts/run_shapenet55_hybrid.sh`
Training log: `logs/shapenet55_hybrid_5p3_train.log`
tmux: `shapenet55_hybrid`

## Included

1. **High-resolution FPN image encoder**
   - Scaled ResNet18 (scale 0.25), output stride 16 -> 14x14 features
     (196 tokens vs the original 7x7 / 49 tokens).
   - FPN lateral 1x1 convs + top-down fusion of f2 (28x28), f3 (14x14),
     f4 (14x14); final fused 14x14 map.
   - Dilation is applied from layer2 onward, so it operates at 28x28/14x14,
     not only at 7x7.

2. **Geometry-augmented pointmap input**
   - Input is 4ch (x,y,z,mask); the model computes surface normals from the
     depth z channel and feeds 7ch (x,y,z,mask,nx,ny,nz) to the encoder.
   - Occupancy is derived from xyz/mask and used as a mask for the gated
     convolution and the attention tokens.

3. **Mask-gated convolution**
   - `MaskedGatedConv` on the fused FPN map: depthwise-separable `3x3` + pointwise gated conv, `x + y*g`.
   - This is partial-style gating; it suppresses empty pixels and lets valid
     geometry propagate. It is not the full original PartialConv
     normalization (see "not included").

4. **Dense point-to-image cross-attention**
   - Local FPS point features (512 points) are projected to 64-d queries;
     a coordinate MLP adds point geometry.
   - Keys/values are 3 views x 196 FPN tokens (588 tokens), projected
     128 -> 64, with view embeddings and 2D sinusoidal pixel positions.
   - Occupancy is used as `key_padding_mask`, so empty image tokens do not
     receive attention (geometry-aware tokenization/visibility).
   - Cross-attention output is gated and added residually to the 832-d local
     features before SDG refinement.

5. **Self-supervised dense auxiliary supervision**
   - An auxiliary 1x1 head predicts the 4ch input pointmap (xyz+mask) from the
     FPN feature; the loss is MSE(xyz) + BCE(mask).
   - Weighted by 0.1 in the training loss (`--aux_weight 0.1`).

## Not included in this run (and why)

- **Multi-depth peeling / near-far depth**: requires a different pointmap
  projector and input representation; it should be a separate representation
  experiment, not mixed into the first hybrid run.
- **True PartialConv normalization**: current mask-gated convolution is stable
  and uses the occupancy mask, but is not the exact PartialConv operator.
- **Deformable/local attention**: current cross-attention is global over 196
  tokens per view with occupancy masking; a local-window/deformable variant is
  a follow-up.
- **Multi-view epipolar/visibility consistency**: occupancy masks provide
  basic visibility, not learned epipolar correspondence.
- **Curvature/mask distance transform channels**: normals are included;
  curvature/distance-transform channels are deferred.

These are deliberately left for ablations. The hybrid changes several factors
at once (resolution, normals, gating, cross-attention, aux loss), so a win
would not by itself attribute the gain to one factor; ablation is needed.

## Runtime and protocol

- **5.316M parameters** (baseline small: **5.052M**, +5.2%): the first hybrid
  version was 7.20M and was rejected. The large full 2*832->832 gate (1.34M)
  was replaced by a 16-channel bottleneck gate, the gated/smooth 3x3 convs
  became depthwise-separable, and the cross-attention dim was reduced to 64
  with a 128->64 key projection. This is an approximately parameter-matched
  comparison, not an exact one.
- Canonical ShapeNet55, 37,755 train / 4,197 val, official test 10,518.
- 30 epochs, batch 12, seed 1, same split as PointSea/Dense baselines.
- Squared CD, 8192 output (step1=4, step2=8), 4-channel dense pointmap input.
- Smoke (5.32M): batch 12 fits; ~1.0-1.4 it/s. Target ~18-22h + final test.
- Targets: Dense (no new modules) full-test CD-Avg 2.030; PointSea 2.049.

## Epoch-10 monitoring (automatic)

The trainer now has `--test_at_epoch 10`:

- after epoch 10 it saves `ckpt-epoch10.pth` and evaluates the **current** model
  on the first 256 official-test shapes with the 8 viewpoint x easy/median/hard
  protocol (same subset for all models);
- baselines on this exact subset: **PointSea CD-L2 avg 2.0345**, **Dense
  CD-L2 avg 1.9433** (see `reports/shapenet55_test_subset_256_baselines.json`);
- if hybrid CD-L2 avg > 1.25 x PointSea subset avg (2.543), or > 1.25 x Dense
  subset avg (2.429), training stops early and writes
  `epoch10_early_check.json` for diagnosis. The full official test is skipped
  on early stop.
- The check is a fixed 256-shape subset, not the full 10,518 test; it is an
  early-warning signal. The epoch-10 val (4,197 shapes) is also in the JSON.

## Caveats

- 7.20M vs 5.05M is not a parameter-matched comparison; a parameter/compute
  control is needed before attributing gains to structure.
- 5M-ish/30ep is still far from the paper's 64M/400ep SOTA; this run tests
  whether the structural changes help on the correct benchmark.
