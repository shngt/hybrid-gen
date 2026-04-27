# Gradient Conflict Analysis — Multi-Task Losses

**Date:** 2026-04-24  
**Checkpoint:** `chairs_both_dcgan/checkpoint-500.pth`  
**Script:** `analysis/grad_conflict_diag.py`  
**Setup:** 100 training batches (batch_size=16), all losses active at unit lambda (λ=1.0), bidirectional cross-cons enabled. Results saved to `output/ae/grad_conflict_ep500.json`.

## Task definitions

| Task | Loss components |
|---|---|
| `sdf` | `loss_vol + loss_near + loss_surface` |
| `pc` | `loss_chamfer + loss_normal_pc` |
| `occ` | BCE occupancy loss |
| `cross_cons` | Cross-decoder SDF↔PC consistency (SDF evaluated at PC predicted points) |
| `sdf_occ_cons` | SDF↔Occ deadzone consistency (hinge on voxel sign agreement) |
| `manifold_cross` | Cross-cons applied to synthetic latents (interpolation + noise) |
| `manifold_sdf_occ` | SDF↔Occ deadzone applied to synthetic latents |

Metrics per pair: mean cosine similarity (± std), minimum, and fraction of batches where cos < 0 (actively conflicting).

---

## Encoder gradient cosine similarities (n=100 batches)

Sorted from most to least conflicting.

| Task pair | mean cos | std | min | conflict % |
|---|---|---|---|---|
| `sdf ↔ sdf_occ_cons` | **−0.102** | 0.238 | −0.555 | **64%** |
| `sdf ↔ manifold_sdf_occ` | **−0.078** | 0.176 | −0.538 | **60%** |
| `occ ↔ manifold_sdf_occ` | −0.051 | 0.119 | −0.384 | **68%** |
| `pc ↔ sdf_occ_cons` | −0.037 | 0.141 | −0.311 | 63% |
| `occ ↔ sdf_occ_cons` | −0.023 | 0.119 | −0.409 | 54% |
| `pc ↔ manifold_sdf_occ` | −0.019 | 0.117 | −0.295 | 59% |
| `sdf ↔ manifold_cross` | −0.015 | 0.068 | −0.184 | 52% |
| `sdf ↔ cross_cons` | −0.010 | 0.053 | −0.144 | 47% |
| `occ ↔ manifold_cross` | +0.005 | 0.037 | −0.089 | 47% |
| `occ ↔ cross_cons` | +0.005 | 0.034 | −0.121 | 43% |
| `cross_cons ↔ manifold_sdf_occ` | +0.033 | 0.049 | −0.059 | 28% |
| `pc ↔ manifold_cross` | +0.036 | 0.105 | −0.243 | 40% |
| `pc ↔ cross_cons` | +0.042 | 0.088 | −0.209 | 32% |
| `cross_cons ↔ sdf_occ_cons` | +0.045 | 0.052 | −0.092 | 21% |
| `manifold_cross ↔ manifold_sdf_occ` | +0.048 | 0.055 | −0.087 | 21% |
| `sdf_occ_cons ↔ manifold_cross` | +0.067 | 0.055 | −0.087 | 9% |
| `pc ↔ occ` | +0.215 | 0.061 | +0.059 | 0% |
| `sdf ↔ occ` | +0.259 | 0.069 | +0.057 | 0% |
| `sdf ↔ pc` | **+0.458** | 0.089 | +0.205 | **0%** |
| `sdf_occ_cons ↔ manifold_sdf_occ` | +0.575 | 0.200 | +0.055 | 0% |
| `cross_cons ↔ manifold_cross` | **+0.676** | 0.165 | +0.126 | **0%** |

---

## SDF decoder gradient cosine similarities (n=100 batches)

The SDF decoder is the hotspot: SDF reconstruction, cross-cons, sdf-occ-cons, and both manifold variants all flow gradients through it.

| Task pair | mean cos | std | min | conflict % |
|---|---|---|---|---|
| `sdf ↔ sdf_occ_cons` | **−0.430** | 0.320 | −0.836 | **91%** |
| `sdf ↔ manifold_sdf_occ` | **−0.429** | 0.302 | −0.833 | **91%** |
| `manifold_cross ↔ manifold_sdf_occ` | −0.038 | 0.040 | −0.150 | 85% |
| `cross_cons ↔ manifold_sdf_occ` | −0.034 | 0.037 | −0.154 | 85% |
| `sdf_occ_cons ↔ manifold_cross` | −0.028 | 0.040 | −0.140 | 73% |
| `cross_cons ↔ sdf_occ_cons` | −0.026 | 0.036 | −0.139 | 79% |
| `sdf ↔ cross_cons` | +0.083 | 0.097 | −0.146 | 18% |
| `sdf ↔ manifold_cross` | +0.088 | 0.104 | −0.209 | 21% |
| `cross_cons ↔ manifold_cross` | **+0.749** | 0.098 | +0.451 | **0%** |
| `sdf_occ_cons ↔ manifold_sdf_occ` | **+0.977** | 0.010 | +0.941 | **0%** |

---

## Gradient norms per task (mean over 100 batches)

| Task | encoder norm | SDF dec norm |
|---|---|---|
| `sdf` | **1.696** | **2.904** |
| `occ` | 0.952 | — |
| `pc` | 0.351 | — |
| `cross_cons` | 0.077 | 0.045 |
| `manifold_cross` | 0.065 | 0.042 |
| `manifold_sdf_occ` | 0.030 | 0.043 |
| `sdf_occ_cons` | 0.024 | 0.045 |

SDF reconstruction dominates by 20–70× on the encoder. The consistency losses are small in magnitude but their *direction* conflicts with SDF — and consistent directional bias over thousands of steps accumulates.

---

## Key findings

### 1. SDF and PC reconstruction are naturally synergistic
`sdf ↔ pc` = +0.458 on encoder, 0% conflict. Joint training is genuinely beneficial here — both tasks want the encoder to produce a compatible shared representation. No FAMO needed for this pair.

### 2. Cross-cons (SDF↔PC) is safe
`sdf ↔ cross_cons` = −0.010 on encoder (borderline), +0.083 on SDF decoder (18% conflict). The cross-consistency loss is mostly aligned with SDF reconstruction through the SDF decoder — it improves the SDF by pulling it toward the PC's surface predictions, which is the intended effect. This validates why cross-cons alone improves SDF Chamfer.

### 3. Manifold augmentation replicates base loss directions
`cross_cons ↔ manifold_cross` = +0.749 on SDF decoder (0% conflict).
`sdf_occ_cons ↔ manifold_sdf_occ` = +0.977 on SDF decoder (0% conflict).
Manifold latents produce almost identical gradient directions as their real-data counterparts. Manifold augmentation amplifies the base loss signal but does not introduce new conflict patterns. The implication: if the base consistency is harmful, the manifold version makes it more harmful; if beneficial, more beneficial.

### 4. SDF↔Occ deadzone consistency severely conflicts with SDF reconstruction
`sdf ↔ sdf_occ_cons` = −0.430 on SDF decoder, **91% conflict**. This is the central finding. The deadzone consistency is almost always pulling the SDF decoder in the opposite direction from SDF reconstruction. This mechanistically explains why every run combining SDF↔Occ consistency with SDF reconstruction degrades SDF Chamfer quality.

### 5. Everything conflicts with sdf_occ_cons on the encoder
`pc ↔ sdf_occ_cons` = −0.037, 63% conflict.
`occ ↔ sdf_occ_cons` = −0.023, 54% conflict.
Even the occupancy loss conflicts with the SDF↔Occ consistency — the consistency is not helping the occ decoder either. This is a strong signal that the deadzone loss is not doing what was intended.

---

## Code review: why does sdf ↔ sdf_occ_cons conflict?

The deadzone function (`engine_ae.py:273`) was audited. **No implementation bug was found.** The coordinate conventions, sign conventions, and gradient directions are all correct:

- Voxel coordinates: `torch.linspace(-1, 1, R)` with `ij` indexing — matches `preprocess_shapenet.py` exactly.
- Occupancy convention: `occ=1 → inside → SDF<0` — the target `tanh(sharpness*(0.5 - occ_prob))` is negative for inside voxels and positive for outside, consistent with SDF sign.
- Hinge gradient direction: pushes `sdf_pred` negative for inside voxels, positive for outside — correct.

The conflict is a **fundamental design tension**, not a bug:

**A. `margin_mult=2.0 > cell_mult=1.0` creates continuous gradient in the near-surface zone.**

With the config values `cell_mult=1.0`, `margin_mult=2.0` and `R=64`:
- Dead zone radius: `1.0 × (2/64) = 0.031` — loss is gated off for `|sdf_pred| ≤ 0.031`
- Hinge margin: `2.0 × (2/64) = 0.063` — loss fires whenever `|sdf_pred| < 0.063`

This means in the band `0.031 < |sdf_pred| < 0.063`, the deadzone loss fires and pushes `|sdf_pred|` toward >0.063. But the SDF reconstruction loss supervises `sdf_pred` at near-surface points with GT SDF values that commonly fall in this exact range (inspection of `near_sdf` shows values as small as ±0.005). The two losses directly oppose each other for any near-surface voxel where the GT SDF magnitude is below the margin threshold.

With `margin_mult = cell_mult` (pure sign-hinge), the loss is zero once signs agree and the conflict would be much lower. The choice of `margin_mult=2.0` was made to ensure continuous gradient post-warm-start but creates this systematic near-surface conflict.

**B. Occ decoder imperfection near the surface.**

The 64³ occ grid is binary with one-voxel resolution. Surface voxels straddle the actual mesh boundary — a voxel that is >50% inside is labeled occupied=1, but its center (where the SDF decoder is queried) might have a positive GT SDF. The deadzone should protect against this, but with radius 0.031 (one cell width), any voxel with center-SDF > 0.031 is exposed to the consistency loss even if the occ label is debatable.

**Summary:** The conflict is caused by (a) `margin_mult > cell_mult` pushing |sdf_pred| above the margin even when signs already agree, and (b) 64³ occ grid discretization noise near the boundary not being fully covered by the dead zone. Both effects are design choices, not bugs.

---

## Implications for FAMO

FAMO would be most impactful for reweighting `sdf_occ_cons` and `manifold_sdf_occ` relative to `sdf`. However, given the 91% conflict rate and −0.43 mean cosine, the fundamental problem is that these losses are nearly always opposed. FAMO can reduce the effective weight but cannot change the direction — so even a downweighted deadzone loss will still bias the SDF decoder. The cleaner fix is either:

1. **Remove sdf-occ deadzone consistency** — the gradient conflict analysis confirms it is actively harming SDF quality.
2. **Set `margin_mult = cell_mult`** (pure sign-hinge) to eliminate the continuous near-surface conflict.
3. **Apply sdf-occ consistency to the occ decoder only** (`detach_sdf=True`) — but this still flows through the encoder as noted in CLAUDE.md.

For the cross-cons + manifold-cross combination (low conflict, well-aligned): FAMO adds little value and fixed weights are sufficient.
