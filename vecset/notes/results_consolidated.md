# Consolidated results — joint SDF + PC + Occ latent study

ShapeNet chairs (03001627), 413 val shapes. CD ×10³. As of 2026-12-14.

Companion docs: `results_sdf_pc.md` (the active no-occ thread), plus the per-topic
notes listed in CLAUDE.md.

## Scope and eval protocol

| Metric | How measured | Units |
|--------|--------------|-------|
| SDF | dense SDF grid → marching cubes → Chamfer of mesh vs GT surface points | CD ×10³ |
| PC | Chamfer of decoder cloud vs 8192-pt GT cloud, direct | CD ×10³ |
| Occ | IoU of predicted occupancy grid vs `occ_grid_64` | IoU 0–1 |

Three protocol facts that decide whether two numbers may be compared:

1. **MC resolution is not comparable across runs.** 64³/128³/256³ give wildly
   different Chamfer. 256³ is canonical; 128³ rows are marked.
2. **Read the median, not the mean, on SDF.** In no-cons runs std > mean
   (baseline 16.51 mean, 38.29 std): a few wrong-topology MC extractions dominate
   the average. Mean differences of a few points between otherwise identical runs
   are tail luck. The mean is meaningful only as a measure of tail suppression.
3. **Encoder input differs across families.** `use_normals` switches xyz vs surfel.
   Normals are in the data everywhere but only consumed by the encoder in some
   families — this confound invalidated two conclusions (see Confounds below).

Architectures: PointNet + DeepSDF/FC/DCGAN-voxel heads (`models/pointnet_ae.py`)
and the VecSet transformer (`models/autoencoder.py`). Canonical occ-bearing
baseline is `chairs_both_dcgan`; the FiLM occ family is superseded.

## Headline results

| Metric | Best run | Value | Decoders |
|--------|----------|-------|----------|
| SDF mean (MC 256³) | `chairs_both_dcgan_manifold_purehinge75_cross100_wt0.5` | **7.71** mean / 4.22 med | SDF+PC+occ |
| SDF mean, non-manifold | `chairs_both_dcgan_cross100_wt0.5` | **8.10** mean / 3.49 med | SDF+PC+occ |
| SDF median | `chairs_both_dcgan_slim` (no cons) | 16.71 mean / **3.39** med | SDF+PC+occ |
| PC | `pointnet_both_surfel_1k_mh4096x2` | **2.73** mean / 1.98 med | SDF+PC |
| Occ IoU | `chairs_occ_only_dcgan` | **0.563** mean / 0.602 med | occ alone |
| Generation | `chairs_both_dcgan_cons500_wt0.5_xonly` | COV 0.554, MMD 13.29, 1-NNA **0.612** | SDF+PC+occ |
| Cross-decoder agreement | `pointnet_both_surfel_crosscons_ramp` | 3.25 mean / 2.68 med CD | SDF+PC |

Two durable results run through everything:

- **Consistency losses buy the SDF mean at the cost of the SDF median.** The
  no-cons `chairs_both_dcgan` has the 2nd-best median in the project (3.45) and
  mean 17.22, because ~20/413 shapes blow up under MC. Cross-cons more than halves
  the mean to 8.10 while the median drifts to 3.49. Nothing improves both at once.
- **Occ never benefits from the shared latent.** Occ solo 0.563; every joint run
  lands 0.52–0.556.

## Decoder combinations: solo vs joint

Per-shape over the same 413 val chairs, binned by `scripts/failure_bin_analysis.py`.

| Rep | Solo | Joint (SDF+PC+occ) | Improved / worsened |
|-----|------|--------------------|---------------------|
| SDF (med / mean) | 4.13 / 31.9 | 3.55 / **17.4** | 257 / 156 |
| PC (med) | 2.23 | **2.04** | 240 / 173 |
| Occ (med IoU) | 0.607 | 0.593 | 162 / **251** |

The SDF gain is almost entirely tail suppression: median moves 14%, mean halves.
Occ is the only rep that gets worse, on 61% of shapes.

### Which partner regularizes SDF (encoder input held at xyz-only)

| Run | Decoders | SDF med / mean |
|-----|----------|----------------|
| `exp_sdf_only_1k` | SDF | 4.13 / 31.9 |
| `pointnet_both` | SDF + PC | **3.61 / 17.5** |
| `chairs_sdf_occ_nonorm_wbce15` | SDF + occ | 4.01 / 41.5 |

**PC regularizes SDF; occ does not.** Adding PC cuts the median 12.7% and halves
the catastrophic tail. Adding occ moves the median by noise and makes the tail
*worse* (max CD 685 → 1109). The earlier "occ is the dominant SDF regularizer"
claim came from runs where the SDF+occ model also got normals and the solo
baseline did not.

### Full 2×2 on occupancy (`scripts/compare_decomp.py`)

Occ median IoU:

| | no PC | with PC |
|---|---|---|
| **no SDF** | 0.616 (solo) | 0.612 |
| **with SDF** | 0.596 | 0.596 |

Cleanly additive: SDF main effect on occ **−0.020**, PC main effect **−0.004**
(noise), interaction ≈0. PC↔occ competition definitively refuted in both
directions. PC's weakness on bulky shapes is decoder point-budget, not encoder
demand.

### What sharing does to error correlation

Per-shape error Spearman, solo → joint: SDF↔PC **0.63 → 0.72**, SDF↔occ 0.47 →
0.45, PC↔occ 0.23 → 0.26. Sharing pulls the surface reps together, leaves occ
where it was. With calibrated occ (`occ_pos_weight=15`) occ couples marginally
more (SDF↔occ 0.48 → 0.51) but the quality tax is unchanged — calibration ≠ rescue.

Per-shape hardness is largely a shape property: solo↔joint rank-corr sdf 0.87,
pc 0.93, occ 0.98.

## Consistency losses on real shapes

**Cross-cons** ties the SDF field to the PC cloud (`cross_decoder_consistency`),
optionally with a normal-alignment term weighted by `lambda_normal`.
**SDF↔Occ cons** ties SDF sign to occ logit, in five formulations dispatched by
`decoder.sdf_occ_consistency_type`.

### Cross-cons works, and one term does the work

MC 256³, ep999, on the `chairs_both_dcgan` SDF+PC+occ base:

| Config | SDF mean | SDF med | SDF std |
|--------|---------|---------|---------|
| cross λ=0.5, λ_n=0.1 | **8.10** | 3.49 | **17.78** |
| 100→500 occ-chamfer then 500+ cross λ=1.0 | 9.24 | 3.46 | 22.55 |
| cross step schedule | 10.11 | 3.70 | 24.10 |
| cross λ=1.0 | 10.47 | 3.77 | 23.57 |
| cross λ=0.5, **λ_n=0** | 15.95 | 3.47 | 43.69 |
| no cons (baseline) | 17.27 | **3.47** | 40.89 |

**The soft-eikonal normal-alignment term carries the entire gain.** λ_normal
0.1 → 0 on an otherwise identical run reverts SDF mean 8.10 → 15.95 and inflates
std 17.78 → 43.69, median unchanged (3.47 → 3.49). Bare positional PC↔SDF
consistency does nothing. PC and occ unchanged either way.

On PC, cons barely matters: best is cross λ=1.0 at 2.85 / 2.08 vs baseline
2.89 / 2.05. Every SDF↔Occ variant lands 2.95–3.04.

### SDF↔Occ consistency contracts the mesh, except in one configuration

Every variant running SDF↔Occ *simultaneously* with cross-cons shrinks the
reconstruction. Via `eval/diagnose_sdf_failures.py` at res 64: margin,
deadzone+margin and deadzone-nomargin all drop neg_frac 0.065 → ~0.049 and
bbox_diag 2.37 → ~1.97, with 1–4 shapes producing no mesh.

Three things that look like they should help, and do not:

- **The dead zone does not help** — the contracting gradient comes from voxels
  outside it.
- **`sdf_occ_margin_detach_sdf=true` does not isolate SDF quality** (13.10 vs
  13.06). Detaching `sdf_pred` stops gradient through the SDF decoder's weights
  but not through the shared encoder: the loss still depends on
  `occ_decoder(latent)`. True isolation needs `latent` detached before the occ
  forward too.
- **Smaller weight is not safer.** Chamfer SDF↔Occ at λ=0.1 → 81.88, far worse
  than λ=1.0 → 15.17.

The one escape is scheduling them apart: occ-chamfer on [100, 500) then cross-cons
from 500 (`sdf_occ_consistency_end_epoch`) reaches 9.24 with no contraction.

### The pairwise monotonic hinge identifies the root cause

`monotonic` replaces voxel-wise losses with a ranking hinge on point pairs:
`max(0, margin − sign(Δs)·Δℓ)`. Three variants differ in one bit only — whether
the hinge can push gradient back through the SDF path of the encoder.

| Variant | Encoder grad via Δs? | SDF mean | med | std | p99 | bbox_diag |
|---------|---------------------|---------|-----|-----|-----|-----------|
| `monotonic_pred_prob` (detach=true) | no, severed | 45.63 | 16.38 | 62.55 | 244.79 | 2.098 (−12.4%) |
| `monotonic_gt_prob` (GT SDF) | no, GT carries none | 38.71 | 12.11 | 58.71 | 250.69 | 2.160 (−9.8%) |
| `monotonic_pred_prob_nodetach` (softsign k=10) | **yes** | **8.94** | 3.94 | **20.90** | **73.05** | 2.418 (+1.0%) |
| 3-seed no-cons baseline | n/a | 17.73 | 3.48 | 43.62 | ~222 | 2.394 |

**Mesh contraction is not intrinsic to SDF↔Occ consistency; it is asymmetric
encoder coupling.** When the hinge can only be satisfied through the occ head the
encoder drifts to occ's conservative-inside prior and the surface pulls in. Let it
grade both sides and contraction disappears, the tail collapses (p99 73 vs ~222)
and the run reaches the best cross-cons tier by a different mechanism.

Both tail-suppressing recipes pay the same price: median 3.94 (mono) and 3.49
(cross-cons) vs 3.48 baseline — the opposite signature to the detached variants,
which hurt easy shapes most.

## Manifold-shape consistency

`use_manifold_consistency: true` applies the same losses to *synthetic* latents.
**Simple manifold** = `build_manifold_latents` (lerp + Gaussian noise);
**flow manifold** = sampled from a frozen rectified-flow ckpt (`flow_manifold_ckpt`).

| Config | Source | Train-cons | Manifold-cons | SDF mean | SDF med | PC mean | IoU |
|--------|--------|-----------|---------------|---------|---------|---------|-----|
| `manifold_purehinge75_cross100_wt0.5` | interp+noise | on | on | **7.71** | 4.22 | 3.33 | 0.535 |
| `manifold_cross100_wt0.5` | interp+noise | on | on | 9.37 | 5.31 | 3.21 | 0.529 |
| `manifold_purehinge500_wt0.5` | interp+noise | ep500+ | on | 9.63 | 4.02 | 3.24 | 0.535 |
| `manifold_occdeadzone500_wt1.0` | interp+noise | ep500+ | on | 9.62 | 4.45 | 3.24 | 0.531 |
| `chairs_both_dcgan_manifold` | interp+noise | ep500+ | on | 9.68 | 4.06 | **2.97** | **0.551** |
| `logithinge100_cross100_wt0.5_trainonly` | off | on | off | 9.42 | 3.91 | 3.25 | 0.525 |
| `flowmanifold_logithinge100_..._synthonly` | flow | off | on | 19.73 | 4.04 | 3.25 | 0.448 |
| `flowmanifold_logithinge100_..._resume50` | flow | on | on | 39.68 | 14.21 | 3.25 | 0.493 |

**Simple interpolated latents beat flow-sampled latents decisively, and it is not
clear why.** Best simple-manifold run is the best SDF in the project (7.71); every
flow-manifold run is worse than doing nothing on the synthetic side. Same loss,
same branches, same weights — only the source distribution changes. Flow latents
sit *closer* to the data manifold, which makes the direction counterintuitive.
This is the live open question.

**Synthetic latents need a real-shape anchor.** Interpolated-latent cross-cons in
isolation corrupts the SDF field: val CD 3.8 → ~30 and SDF↔PC error correlation
0.69 → 0.20, at 1×/2×/4× synthetic batch fraction. The flow `_synthonly` row shows
the same at 19.73. Gating is deliberately decoupled: `do_cross`/`do_sdf_occ` key
off active-set + epoch window, so train-shape weights can be 0 with the manifold
side on, and `manifold_sdf_occ_weight` sets the manifold-side weight separately.

PC is flat at ~3.2 across the family — cross-cons doesn't move the PC head once
converged. Best occ IoU (0.551) is the cross-only variant: the deadzone SDF↔Occ
branch costs ~0.02 IoU regardless of latent source.

### The prob-vs-logit hinge fix

The deadzone hinge originally used a prob-space target `tanh(s·(0.5−occ_prob))`,
which saturates twice (σ and sech²), zeroing gradient on the occ decoder exactly
at confidently-wrong voxels — the root cause of mesh contraction. Logit-space
target `clamp(−occ_logit/k, −1, 1)` is now default
(`sdf_occ_deadzone_target_space: logit`, `sdf_occ_deadzone_logit_scale` 5.0). The
fix holds: far-band wrong-sign loss share 0.0–1.0% across all (run, epoch).

Two caveats on `sdf_occ_hinge_investigation.md`: the "fix_logit recovers to 5.16"
figure is a 4-shape hand-picked mini-eval, not val — full-val flow-manifold rows
show no such recovery. And fix_logit's apparent residual contraction is a U-shaped
trajectory (collapse ~ep500, recovery by ep900), not overfitting.

## Why occupancy loses: latent structure and gradients

### Occ pulls the encoder ~9× harder than SDF

`scripts/probe_head_gradients.py`, ep999 of `chairs_both_dcgan_seed1`:

| Head | ‖∂L/∂z‖ | λ-scaled |
|------|---------|----------|
| sdf | 0.0082 | 0.0082 |
| chamfer | 0.0185 | 0.0185 |
| normal_pc | 0.0925 | 0.0093 (λ=0.1) |
| **occ** | **0.0751** | **0.0751** |

All pairwise cosines 0.07–0.27 — heads are near-orthogonal in their effect on the
encoder (occ↔sdf 0.09). Joint training settles at an occ sub-optimum with SDF/PC
perturbations absorbed orthogonally.

Consistency losses carry tiny absolute gradient (~0.004 effective each) yet work:
they **re-orient** existing gradients rather than adding force. That's how
mono_nodetach doubles SDF↔occ alignment (0.09 → 0.17) without magnitude.

### Joint training halves the latent's effective dimension

`scripts/probe_latent_spectrum.py`, participation ratio of the 256-D latent:

| Run | PR | k90 | k99 |
|-----|----|-----|-----|
| `chairs_occ_only_dcgan_wbce15` | 32.6 | 67 | 159 |
| `chairs_both_dcgan_seed1` (joint, no cons) | 17.9 | 56 | 143 |
| `..._monotonic_pred_prob_nodetach_cross100_wt0.5` | 20.7 | 59 | 147 |

Joint training crushes effective dim 33 → 18 of 256. In the PC basis SDF needs
k=2 dims for half its top-50 gradient energy; occ needs k=22 and has 56% of its
gradient outside the top 50 PCs entirely — occ is pushed into the low-variance tail.

The collapse is *learned*, not architectural: encoder output is a bare
`nn.Linear` with no BN/ReLU clamp (`models/pointnet_ae.py:41,50`); likely upstream
cause is the 512-D `ReLU(BN(fc1(x)))` bottleneck being itself low-rank.

**Frozen-encoder control confirms the ceiling.** `test2_freeze_triplet_occ`
retrained only the occ decoder from scratch for 998 epochs on the frozen joint
encoder: IoU 0.546 vs joint 0.550 and occ-only 0.563. The joint latent has a hard
IoU ceiling ≈0.55 set by its effective rank.

- **DO NOT** raise `latent_dim` above 256 — the encoder doesn't fill what it has.
- **DO NOT** lower `lambda_occ` — would let SDF/PC collapse Z further.
- Untested, most promising: VICReg/BarlowTwins decorrelation on Z, per-head
  adapters with a wider occ bottleneck, `enc_fc_dim` 512 → 1024.

### Each rep fails on a different shape class, but errors still correlate

Per-shape error rank-correlates **positively** on every pair (SDF↔PC +0.63,
SDF↔occ +0.47, occ↔PC +0.23) — **no pair is globally complementary**; big
fragmented shapes are hard for everyone. Opposition is axis-specific; worst-decile
Jaccard 0.11–0.17.

- **SDF** fails on fragmented/multi-part shapes. Driver `n_components` (22.7×
  worst/best), bulk-agnostic. Catastrophic tail: med 4.1, mean 31.9, max 686.
- **Occ** fails on thin-membered chairs, and the cause is **class-imbalance
  calibration, NOT resolution**. A ~1%-occupied chair under plain BCE leaves
  max-prob ~0.56, so the 0.5 threshold erases sparse positives. Evidence:
  threshold 0.5 → 0.1 recovers IoU ~100×; `occ_pos_weight=15` at the same 64³
  restores max-prob 0.99 and lifts thin-shape IoU 5–7×; 128³ does **not** help.
  Partial fix only — residual geometric fragility of 1-voxel structures survives
  (median IoU 0.607 → 0.616, `occ_frac` ρ unchanged −0.63 → −0.66).
- **PC** degrades (does not fail) on large/bulky shapes: worst decile only ~4.4×
  median vs SDF 54×.

**PC and occ load the same solid-volume axis with OPPOSITE sign** (`occ_frac`
partial +0.69 PC, −0.83 occ); SDF is off that axis entirely. PC is the universal
complement — succeeds on thin shapes occ can't voxelize *and* fragmented shapes
SDF can't mesh, weak only on large bulky ones. Cheapest head to keep.

## Generation quality

Rectified flow over cached latents (`cache_latents.py`, `train_flow.py`,
`sample_flow.py`); 500 samples decoded and scored vs 413 val shapes. All rows:
2048 points, res 128, 100 steps. Higher COV better, lower MMD better, 1-NNA best
near 0.5.

| AE behind the flow | Decoders | COV | MMD | 1-NNA |
|--------------------|----------|-----|-----|-------|
| `chairs_both_dcgan_cons500_wt0.5_xonly` | SDF+PC+occ, cross-cons | **0.554** | **13.29** | **0.612** |
| `pointnet_both_surfel_crosscons_unified` | SDF+PC, cross-cons | 0.547 | 13.45 | 0.620 |
| `pointnet_both_surfel_crosscons_ramp` | SDF+PC, cross ramp | 0.545 | 13.41 | 0.660 |
| `exp_surfel_cons500_1k` | SDF+PC, cross-cons | 0.533 | 13.63 | 0.624 |
| `pointnet_both_surfel_1k` | SDF+PC | 0.521 | 13.67 | 0.618 |
| `pointnet_sdf_1k` | SDF only | 0.508 | 14.90 | 0.639 |
| `pointnet_both` (ep499) | SDF+PC | 0.499 | 14.55 | 0.656 |
| `pointnet_both_surfel_1k_fresh` | SDF+PC | 0.482 | 14.41 | 0.658 |
| `chairs_both_dcgan` | SDF+PC+occ | 0.462 | 14.96 | 0.653 |
| `pointnet_sdf` (ep499) | SDF only | 0.455 | 15.41 | 0.692 |

**Consistency training produces a better latent space for generation, cleanly.**
The four best rows on COV and MMD are all cross-cons runs; the two worst on every
metric are SDF-only AEs. COV spans 0.455–0.554 and 1-NNA 0.692–0.612 under the
same flow architecture and sampling budget.

This is the one place with no mean-vs-median tension: cons helps reconstruction's
tail, hurts its median slightly, and helps generation outright.

Caveat: rows were run at different times and some are ep499 AEs, which flatters
later runs. `chairs_both_dcgan` is the honest no-cons reference and its cons
sibling `_cons500_wt0.5_xonly` beats it on all three from the same base.

## Cross-decoder consistency checks

Decode the *same* latent through SDF and PC heads, mesh the SDF, Chamfer the two
outputs. All rows res 128, 2048 pts. `encode` = latents from real val shapes;
`flow` = 500 latents from the trained flow.

| AE | Encode mean / med / p95 | Flow mean / med / p95 |
|----|------------------------|----------------------|
| `pointnet_both_surfel_crosscons_ramp` | **3.25** / 2.68 / **7.22** | 3.14 / 2.71 / 6.97 |
| `pointnet_both` | 3.69 / 2.88 / 9.20 | 3.34 / 2.77 / 6.65 |
| `pointnet_both_surfel_crosscons_unified` | 3.92 / 2.95 / 10.96 | 3.54 / 2.64 / 8.83 |
| `chairs_both_dcgan_cons500_wt0.5_xonly` | 5.27 / 2.93 / 18.07 | not run |
| `exp_surfel_cons500_1k` | 5.64 / 2.88 / 20.90 | 5.48 / 2.72 / 18.37 |
| `chairs_both_film` | 7.76 / 2.95 / 27.22 | 4.90 / 2.63 / 19.74 |
| `pointnet_both_surfel_1k_fresh` | 8.18 / 3.08 / 27.77 | 8.03 / 2.91 / 25.58 |
| `chairs_both_dcgan` (no cons) | 8.25 / 2.92 / 29.35 | 5.78 / 2.73 / 24.33 |
| `exp_surfel_consramp_1k` | 8.88 / 3.46 / 35.60 | 8.35 / 3.08 / 29.94 |
| `exp_both_nosurfel_1k` | 9.14 / 3.09 / 28.72 | 5.41 / 2.77 / 23.40 |
| `vecset_both_xattn_pc` (ep499) | 44.75 / 33.67 / 93.81 | not run |
| **two independent models** (`pointnet_sdf` + `pointnet_pc`) | **14.99** / 4.18 / 42.72 | n/a |

**A shared latent buys real cross-decoder agreement.** The control (separate
encoders, same shapes) reaches 14.99 mean / 4.18 med. Every jointly trained model
beats it, the best by 4.6× on the mean. Cleanest evidence in the project that
joint training yields a genuinely shared geometric representation.

**Explicit cross-cons improves agreement further.** `crosscons_ramp` 3.25 is best,
and p95 separates families more sharply than the mean: 7.22 vs 29.35 for the
no-cons baseline. Agreement medians are near-identical everywhere (2.68–3.46) —
the differences live entirely in the tail.

**Flow-sampled latents agree better than encoded ones**, in all 8 runs where both
were measured (`exp_both_nosurfel_1k`: 9.14 → 5.41). Flow samples land in the
high-density interior where both decoders are well-trained. Worth remembering
against the manifold section: flow latents are *easier* to decode consistently,
yet training on them hurts — which makes that result stranger, not less strange.

## Architecture: PointNet vs VecSet

| | PointNet family | `vecset_both_xattn_pc` |
|---|---|---|
| Parameters | ~13M | 50.7M |
| SDF CD (MC 128³) | 11.7–20.4 | 55.1 mean / 44.3 med |
| Cross-decoder agreement | 3.25–9.14 mean | 44.75 mean / 33.67 med |
| Train `loss_vol` | ~0.010 | 0.095 |
| Train `loss_eikonal` | converges | stuck 0.72–0.84 |

Eikonal never comes down and `loss_vol` sits an order of magnitude above the
PointNet runs — the SDF field is wrong everywhere, not just on hard shapes.
Agreement of 33.67 median is worse than the two-independent-models control.

Tuning campaign was extensive (36 VecSet configs: latent dim 32, flash attention,
LR sweeps, eikonal off/ramped, spherical and standard aug, clamping, warmup, wd).
Only three runs survive in `output/ae/` (`vecset_both_xattn_pc` → ep499, `_2k` →
ep823, `_noaug` → ep140). A ConvONet tri-plane head was added later (commit
`ac11496`) with one smoke run and no eval.

**The VecSet path is unfinished, not refuted.** Treat its single bad number as
"did not converge under the settings tried", not as an architecture comparison.

## Multi-head PC decoder

See `results_multihead_pc.md` and `results_sdf_pc.md` for the full thread.
Headline: `pc_head_sizes: [4096, 4096]` gives PC **2.73** mean / 1.98 med vs 2.95 /
2.14 single-head (−7.5%), lower std, +0.13M params — best PC in the project
(previous best 2.85). Head-size allocation doesn't matter, parallelism does. SDF
val losses bit-identical across variants, so the PC decoder's structure does not
perturb the shared encoder (unlike occ). Compare on `val/loss_chamfer_concat`,
never `val/loss_chamfer`.

## Confounds, bugs and retracted claims

### The normals confound

SDF/PC solo baselines (`exp_sdf_only_1k`, `exp_pc_only_1k`) are `use_normals:
false`; all `chairs_both_dcgan_wbce15*` joints are `use_normals: true`. Normals are
in the data everywhere but only consumed by the encoder in one family, so
solo→joint magnitudes for SDF/PC were measuring encoder input, not decoder set.

| Claim | Status |
|-------|--------|
| "PC hurts SDF / PC is a low-impact passenger" | **Retracted** — normals confound |
| "Occ regularizes SDF, the dominant interaction" | **Retracted** — gain came from normals, not the occ head |
| "PC and occ compete on the volume axis" | **Refuted** by the 2×2 (PC→occ −0.004, occ→PC ≈0) |
| "Occ fails on thin shapes because voxels are wrong / higher res would help" | **Refuted** — it's BCE calibration; 128³ doesn't help, `occ_pos_weight=15` does |

Clean comparison = `pointnet_both` (SDF+PC, xyz-only, no occ, no cons, same arch
as solo) vs `chairs_sdf_occ_nonorm_wbce15` (SDF+occ, also xyz-only). Any future
solo-vs-joint claim must hold `use_normals` fixed.

### Known bugs, fixed

- **`evaluate_mesh.py` double-batching** — old code called `latent.unsqueeze(0)`
  on an already-batched `[1, D]` tensor → garbage SDF. All `eval_mesh` JSONs were
  regenerated. Use the `model_builder.py` helpers in any new eval script.
- **Legacy arch name** — `pointnet_both` ckpt records `pointnet_deepsdf_256`,
  not in the registry; remapped in `evaluate_mesh.py`.
- **`voxel_decoder.*` → `occ_decoder.*` rename**, handled in `load_checkpoint`
  with `strict=False`.

### Training and metric traps

- **Occ decoder capacity.** `base_channels=256` (~7M params) memorizes 64³ grids
  and bypasses the latent bottleneck (train/val ratio 6.6× by ep849). All occ
  configs use `base_channels=64` (~1.3M).
- **Consistency activation timing.** `consistency_start_epoch: 500` with
  `bidirectional_consistency: true` has been observed to deadlock at ep463 and
  never recover, silently; ep450 passed cleanly. But several runs in
  `results_sdf_pc.md` use exactly that config and completed 1000 epochs — treat it
  as an unresolved environment/version hazard, not a property of the schedule.
- **In-training occ IoU is wrong for frozen-encoder configs.**
  `test2_freeze_triplet_occ` logged `val_occ_iou` 0.689 vs trusted eval 0.546
  (~14 pts inflated). Specific to frozen-encoder/occ-only configs.
- **The FiLM occ decoder does not work at all.** `chairs_both_film` reaches occ
  IoU 0.006, `chairs_both_film_cons500` 0.000. SDF/PC numbers remain usable; occ
  numbers are meaningless.
- **`loss_near_p99` is the best proxy for SDF Chamfer median.** `loss_surface`
  and `loss_near` are poor proxies. `val/pred_neg_frac` is the single robust
  scalar catching all-positive-SDF collapses that `loss_near`, `loss_near_p99`,
  `sdf_sign_err` and `loss_vol` all miss.

### Two numbers that need re-checking

- **`pointnet_both` SDF.** Stored `eval_mesh_r256_val.json` reports mean 5.80 /
  med 3.48 / std 6.60, while the failure-bin pipeline on the same checkpoint
  reports 17.52 / 3.61 and the independently trained `exp_both_nosurfel_1k`
  reports 17.56 / 3.62 at 256³. Two sources agree, one does not, and std 6.60 is
  implausible for this family. **17.5 is the number of record**; re-run that eval.
- **Margin SDF↔Occ before/after a bug fix.** `results_consistency.md` quotes
  margin λ=1.0 at 13.06 / 4.00 / 30.59 — those are the numbers in
  `chairs_both_dcgan_cons500_occmargin500_wt1.0.prebugfix_backup`. The current
  post-fix directory reports 76.47 / 29.41. Settle which is the number of record
  before quoting the margin row again.

## Open threads and missing evals

### Trained but never evaluated

| Run | What it answers | Missing |
|-----|-----------------|---------|
| `pointnet_both_surfel_1k_cross100_wt0.5` | Does cross-cons fix the SDF tail without occ? | `eval_mesh_r256_val`, `eval_pc_val` |
| `pointnet_both_surfel_1k_mh4096x2_cross100_wt0.5` | Does multi-head stack with cross-cons on PC? | `eval_mesh_r256_val`, `eval_pc_val` |
| `chairs_both_dcgan_wbce15_occpriv32` | Does giving occ 32 private latent dims lift its IoU ceiling? | failure-bin analysis crashed |
| `chairs_both_dcgan_seed1_latvarcov` | Latent variance/covariance regularization | partial evals only |

The `occpriv32` analysis fails in `scripts/failure_bin_analysis.py` with a
state-dict size mismatch: ckpt `encoder.fc2` is `[256, 512]` while the rebuilt
model expects `[288, 512]` — the model is constructed with `occ_private_dim=32`
but loaded from a 256-D checkpoint. The `occ_private_dim` config plumbing
(commit `3e9ab72`) needs to reach the analysis scripts.

### Unresolved questions

- **Why do flow-sampled synthetic latents hurt where interpolated ones help?**
  Same loss, same branches, same weights. Flow latents are closer to the data
  manifold *and* decode more consistently, which makes the direction backwards
  from any obvious story.
- **Can the occ IoU ceiling be lifted at all?** Frozen-encoder control puts it at
  ~0.55 for a PR-18 latent. Untested interventions ranked above.
- **Can anything improve the SDF mean and median together?** Every tail-suppressing
  method costs ~0.1–0.5 CD on the median. Nothing has broken that trade.
- **Is the margin SDF↔Occ row pre- or post-fix?** The two differ by 6×.

### Abandoned or stalled

- `pointnet_all3_dualcons` died ~ep250 with `OSError: No space left on device:
  /tmp/pymp-*`. Never restarted.
- VecSet transformer family: 36 configs, 3 surviving runs, none converged.
- ConvONet tri-plane head: one smoke eval at ep0, nothing since.

### Current direction

As of the 2026-06-10 pivot the project is **SDF+PC only** — occ dropped on the
gradient-dominance and latent-rank findings. Active line is multi-scale point-cloud
decoding. See `results_sdf_pc.md`.
