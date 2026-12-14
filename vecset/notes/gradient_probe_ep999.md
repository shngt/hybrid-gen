# Per-head encoder-latent gradient probe at ep999 (2026-05-11)

`scripts/probe_head_gradients.py` runs 4 batches × B=8 from val, makes the
encoder output a leaf with `requires_grad`, then computes each head's loss
and `‖∂L_h / ∂latent‖` via autograd. Output is the per-head L2 norm of the
encoder gradient and the pairwise cosines between heads.

## `chairs_both_dcgan_seed1` (joint, no cross-cons)

| head | loss | ‖∂L/∂z‖ | λ·‖∂L/∂z‖ |
|---|---:|---:|---:|
| sdf | 0.0116 | 0.0082 | 0.0082 |
| chamfer | 0.0847 | 0.0185 | 0.0185 |
| normal_pc | 1.4611 | 0.0925 | 0.0093 (λ=0.1) |
| **occ** | **0.0902** | **0.0751** | **0.0751** |

Pairwise cosines:

|  | sdf | chamfer | normal_pc | occ |
|---|---:|---:|---:|---:|
| sdf | — | 0.258 | 0.076 | 0.093 |
| chamfer | 0.258 | — | 0.129 | 0.106 |
| normal_pc | 0.076 | 0.129 | — | 0.091 |
| occ | 0.093 | 0.106 | 0.091 | — |

## `chairs_both_dcgan_monotonic_pred_prob_nodetach_cross100_wt0.5`

| head | loss | ‖∂L/∂z‖ | λ·‖∂L/∂z‖ |
|---|---:|---:|---:|
| sdf | 0.0129 | 0.0076 | 0.0076 |
| chamfer | 0.0859 | 0.0186 | 0.0186 |
| normal_pc | 1.5296 | 0.1092 | 0.0109 (λ=0.1) |
| **occ** | **0.0918** | **0.0608** | **0.0608** |
| cross_cons | 0.0432 | 0.0095 | 0.0048 (λ=0.5) |
| sdf_occ_mono | 0.0011 | 0.0054 | 0.0027 (λ=0.5) |

Pairwise cosines:

|  | sdf | chamfer | normal_pc | occ | cross_cons | sdf_occ_mono |
|---|---:|---:|---:|---:|---:|---:|
| sdf | — | 0.272 | 0.075 | **0.168** | 0.010 | 0.091 |
| chamfer | 0.272 | — | 0.149 | 0.132 | −0.003 | 0.052 |
| normal_pc | 0.075 | 0.149 | — | 0.036 | 0.065 | −0.020 |
| occ | 0.168 | 0.132 | 0.036 | — | −0.004 | 0.000 |
| cross_cons | 0.010 | −0.003 | 0.065 | −0.004 | — | −0.014 |
| sdf_occ_mono | 0.091 | 0.052 | −0.020 | 0.000 | −0.014 | — |

## Interpretation: why joint training plateaus 2 points below occ-only IoU

1. **OCC head dominates the encoder pull by ~9×.** ‖∂L_occ/∂z‖ ≈ 0.075 vs ‖∂L_sdf/∂z‖ ≈ 0.008 in the seed1 baseline; chamfer is ~2× SDF, normal_pc is large in raw but small after λ=0.1 weighting. The encoder is effectively being optimised for OCC with SDF/PC as low-amplitude perturbations.
2. **OCC's gradient is near-orthogonal to all other heads** (cosines 0.09–0.17). The SDF and PC heads pull the encoder in directions OCC doesn't care about. Because the perturbations are *orthogonal*, OCC's loss surface is shifted (not opposed) — equilibrium settles at an OCC sub-optimum where these orthogonal perturbations are absorbed. That sub-optimum is a couple of IoU points worse than the occ-only optimum.
3. **SDF and Chamfer are correlated** (cos 0.26) — they're working in the same broad direction on the encoder. This is consistent with cross-cons being a productive joint-loss design *between SDF and PC*, but it doesn't help with the OCC asymmetry.
4. **Monotonic cross-cons doubles the SDF↔OCC alignment** (0.093 → 0.168) — modest but in the right direction. Likely the mechanism behind why mono_nodetach matches cross-cons λ_n=0.1 on SDF without the contraction failure: it slightly turns the encoder OCC-pull toward the SDF direction, so OCC's dominance becomes partially productive for SDF too.
5. **cross_cons and sdf_occ_mono losses themselves carry small gradient** (effective ‖λ·∂L/∂z‖ ≈ 0.004 and 0.003). They are *structural* losses — they don't directly compete with OCC for encoder bandwidth; they re-orient the existing gradients.

## Implications for the "early saturation" you observed

- OCC's gradient magnitude saturates first (it's largest), then the encoder is pinned in OCC's preferred region. SDF/PC pull is too weak to escape but strong enough to perturb OCC slightly → permanent 2-point IoU gap vs occ-only.
- Possible interventions, ranked by expected impact:
  1. **Lower `lambda_occ` from 1.0 → 0.1–0.3.** Bring OCC's encoder pull into the same order of magnitude as SDF/Chamfer. Risk: OCC IoU drops more.
  2. **Per-head encoder gradient clipping.** Cap each head's contribution to the encoder gradient at a fixed norm before the step; OCC clips first, others pass through.
  3. **Run OCC through a detached encoder copy** (`occ_decoder(latent.detach())` when applying the BCE step). Zero encoder gradient from OCC → OCC IoU drops to whatever the SDF/PC-optimal latent supports. Useful as an *upper-bound on the cost* of joint training to OCC.
  4. **GradNorm-style adaptive λ.** Set λ_occ dynamically so its encoder-grad norm matches SDF's. Cleanest but heaviest.

## Repro

```
python scripts/probe_head_gradients.py
```
4 batches × B=8 → ~30s per run. Runs are hardcoded in the script (`RUNS` list); edit to swap.
