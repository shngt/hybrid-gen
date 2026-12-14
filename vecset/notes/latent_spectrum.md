# Latent effective dimensionality at ep999 (2026-05-12)

`scripts/probe_latent_spectrum.py` encodes all 413 val shapes → Z ∈ R^{N×256},
then computes the singular value spectrum of (Z − μ), the participation
ratio PR = (Σσ²)² / Σσ⁴, and the cumulative-variance thresholds k90 / k99.

For joint runs it also projects each head's mean encoder-latent gradient
into the PCA basis of Z to see *which singular directions* each head pulls.

## Spectrum summary

| Run | PR | k90 | k99 | σ₁ | σ₁₀ | σ₁₀₀ |
|---|---:|---:|---:|---:|---:|---:|
| `chairs_occ_only_dcgan_wbce15` | **32.6** | 67 | 159 | 2.53 | 1.37 | 0.28 |
| `chairs_both_dcgan_seed1` (joint, no cons) | **17.9** | 56 | 143 | 1.57 | 0.57 | 0.11 |
| `chairs_both_dcgan_monotonic_pred_prob_nodetach_cross100_wt0.5` | **20.7** | 59 | 147 | 1.50 | 0.60 | 0.12 |

Three findings:

1. **Even OCC-only uses only PR≈33 of 256.** The encoder is operating in a
   strongly low-rank regime *regardless* of training setup. The bottleneck
   has nothing to do with sign clamping — the encoder output is bare
   `nn.Linear(fc_dim, latent_dim)` with no BN/ReLU after (`pointnet_ae.py:41,50`).
   The collapse is *learned*. Most likely upstream cause: the 512-D
   `ReLU(BN(fc1(x)))` bottleneck before `fc2` is itself low-rank, and `fc2`
   linearly projects without adding rank.

2. **Joint training collapses PR further from 33 → 18 (≈45% drop).**
   Adding SDF/PC heads makes the encoder *less* expressive, not more. This
   is the structural cause of the 2-pt OCC IoU gap that survives wbce15:
   the encoder loses ~half its participating dimensions, and OCC happens
   to need more dimensions than SDF/PC do (see point 3).

3. **Mono cross-cons partially restores capacity (18 → 21, +16%).**
   Consistent with mono_nodetach reaching seed-baseline OCC IoU + SDF
   improvement: aligning SDF and OCC pulls lets them share the same axes
   instead of competing over a shrinking budget.

## Per-head gradient concentration in PC basis (seed1)

Energy of `∂L_h/∂z` projected into top-50 PCs of Z, and the rank `k` within
those 50 needed to capture 50% of the head's top-energy.

| head | ‖g‖ | E_top50 | k for ½ of top-energy |
|---|---:|---:|---:|
| sdf | 0.0007 | 77.7% | **2** |
| chamfer | 0.0018 | 67.4% | 3 |
| normal_pc | 0.0185 | 59.0% | 4 |
| **occ** | 0.0077 | **44.4%** | **22** |

SDF lives in a 2-D sub-manifold of Z. PC head needs ~3–4 dims. OCC is
genuinely high-dimensional — it needs ~22 directions for half its top-50
energy, and 56% of its gradient lives *outside* the top-50 PCs entirely
(vs ~22% for SDF). OCC is fighting for representation in the tail of the
spectrum while SDF/PC sit on the top eigenvectors.

For `monotonic_pred_prob_nodetach_cross100_wt0.5`:

| head | ‖g‖ | E_top50 | k for ½ of top-energy |
|---|---:|---:|---:|
| sdf | 0.0005 | 61.8% | 4 |
| chamfer | 0.0013 | 51.2% | 4 |
| normal_pc | 0.0183 | 57.9% | 5 |
| occ | 0.0063 | 38.6% | 17 |
| cross_cons | 0.0019 | 39.9% | 15 |
| sdf_occ_mono | 0.0004 | 44.3% | 11 |

Mono+cross broaden SDF's footprint (2 → 4) and narrow OCC's (22 → 17) —
the two heads are overlapping more in latent subspace. Cross-cons and
mono themselves spread across 11–15 dims, consistent with their role as
*re-orientation* losses.

## Why this reframes the 2-pt IoU gap

The prior gradient-norm probe (`notes/gradient_probe_ep999.md`) found OCC
dominates ‖∂L/∂z‖ by ~9× and is near-orthogonal (cosines 0.07–0.17) to
the other heads. That measured *who pulls hardest*. This probe measures
*who needs more capacity*, and the two findings combine:

- OCC pulls hardest **and** needs the most dimensions
- Joint training shrinks the available dimensions
- SDF/PC concentrate on top PCs (they're easy to fit cheaply)
- OCC is pushed into the low-variance tail where the encoder is barely
  expressive — that's where the IoU gap lives

Loss reweighting (wbce15, lower λ_occ) can't fix this because it doesn't
change the *dimensional* allocation. Class rebalancing makes each gradient
step more inside-focused, but the gradient still has to express itself
through the same shrunken subspace.

## Confirmation: frozen-encoder probe (2026-05-12)

`output/ae/test2_freeze_triplet_occ` (loaded `chairs_both_dcgan` ep999 encoder,
froze it, trained ONLY the OCC decoder from scratch for 998 epochs):
trusted eval `iou_mean = 0.5463` (median 0.585) at res=64.

Three reference points for the same encoder family:

| Setup | Encoder | OCC Decoder | val IoU |
|---|---|---|---:|
| `chairs_occ_only_dcgan` ep999 | OCC-only trained | OCC-only trained | **0.5627** |
| `chairs_both_dcgan` ep999 | joint trained | joint trained | 0.5505 |
| `test2_freeze_triplet_occ` ep998 | joint, frozen | trained 998 ep, OCC-only loss | **0.5463** |

Re-training the OCC decoder from scratch on the frozen joint encoder with
no SDF/PC competition does NOT recover the gap — actually loses 0.4 pts vs
joint baseline. The joint latent has a hard IoU ceiling around 0.55, set
by its effective rank, independent of the decoder. This is direct
confirmation of the rank-starvation hypothesis: PR ≈ 18 → IoU ceiling ≈ 0.55.

(Side note: the in-training `val_occ_iou` reported 0.689 for this same
checkpoint — that metric is broken on frozen-encoder / occ-only setups
and over-reports by ~14 points. Not investigated further today.)

## Implications for interventions

Updated ranking by expected payoff vs effort:

1. **Latent variance / decorrelation regularization.** Push PR up directly.
   Options: VICReg-style off-diagonal Cov penalty, BarlowTwins-style
   redundancy reduction, or just `Var(Z_i) ≥ 1` per-coordinate.
   Risk: if the encoder is genuinely happy with low rank, forcing it
   higher will hurt all heads.
2. **Per-head adapters with head-specific bottlenecks.** Give OCC a wider
   adapter (latent → 384 → occ_decoder) so it can re-expand into its
   preferred subspace. Cheap (~30k params), no encoder change.
3. **Widen the upstream bottleneck.** `enc_fc_dim: 512 → 1024` or
   `enc_dims[-1]: 1024 → 2048`. If the source of low rank is the 512-D
   ReLU bottleneck, increasing it should help.
4. **PCGrad / GradNorm.** Orthogonalize gradients across heads. Treats
   symptom (head conflict) rather than cause (dimensional starvation),
   but may still help.
5. **DO NOT increase `latent_dim` 256 → 512.** The encoder uses ≤33 of
   256; adding dimensions adds dead axes.
6. **DO NOT lower `lambda_occ`.** OCC is already losing the dimensional
   battle; reducing its pull would let SDF/PC collapse Z further.

## Sanity tests

The cheapest single-config test of (1):

```yaml
decoder:
  latent_var_loss_weight: 0.01    # variance regularization
  latent_var_target: 1.0
```

Engine patch (~20 lines): compute `(Var(Z) - 1).pow(2).mean()` per batch,
add to total loss. Run for 200 epochs from an ep800 checkpoint, re-probe
PR. If PR ≥ 40 with OCC IoU stable, this is the lever.

## Variance-only failure mode (2026-05-13)

First prototype `chairs_both_dcgan_seed1_latvar` used `latent_var_loss_weight=0.1`,
`target=1.0`, cov off. At ckpt-250:

| metric | seed1 ep250 | latvar ep250 |
|---|---:|---:|
| PR | 19.2 | **1.21** |
| σ₁ | 1.60 | **19.97** |
| ‖μ‖ | 1.81 | **7.08** |
| 90% var in k | 48 | 1 |

The encoder satisfied `std_d ≥ 1` by stretching a single axis to σ_1≈20 instead
of spreading mass. Variance-only VICReg constrains marginals, not correlations
— rank-1 stretch is the cheapest way to satisfy it. Run archived as
`chairs_both_dcgan_seed1_latvar_varonly_failed`.

## var + cov regularization works (2026-05-13)

Re-launched as `chairs_both_dcgan_seed1_latvarcov` with
`latent_var_loss_weight=0.1`, `latent_cov_loss_weight=0.005`,
`latent_var_target=1.0`. Probe at ckpt-100:

| metric | seed1 ep100 (no reg) | latvarcov ep100 |
|---|---:|---:|
| PR | 18.2 | **32.3** |
| σ_1 | 1.52 | 2.44 |
| σ_2 | 1.50 | 2.28 (≈σ_1, no shortcut) |
| σ_10 | 0.72 | 1.82 |
| ‖μ‖ | 2.18 | 3.81 |
| 90% var in k | 43 | 34 |
| occ head: k for 50% top-energy | 10 | 19 |

PR matches the OCC-only ceiling (33). σ_1/σ_2 balanced — no rank-1 stretch.
OCC head now spreads across ~19 dims (vs 10) → exactly the "give OCC the
dimensions it needs" mechanism the rank-starvation hypothesis predicted.

Training equilibrium: `loss_latent_var` plateaus at ~0.34 (not zero, unlike
the failed run) — the cov term prevents the encoder from cheaply satisfying
the variance hinge, forcing a genuine rank-N solution. Val IoU at ep125 is
0.33–0.42 (mid-training noise band); need ep500+ to see if PR≈33 actually
translates to the predicted IoU ≈ 0.56 ceiling.

## Repro

```
python scripts/probe_latent_spectrum.py
```

~30s per run, dataset cached after first run.
