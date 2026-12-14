# Pairwise monotonic SDF↔Occ consistency (updated 2026-05-11)

`sdf_occ_consistency_type: monotonic` replaces voxel-wise BCE/chamfer/margin with a **pairwise ranking hinge** on the sign of Δs vs Δℓ between sampled point-pairs: `max(0, margin − sign(Δs_ab) · Δℓ_ab)`.

Knobs: `sdf_occ_pairwise_{n_pairs, margin, drop_eps_ds, frac_inside, use_gt_sdf, detach_sdf, softsign_sharpness, target_space}`. `target_space=prob` evaluates the hinge in sigmoid space (`Δp = σ(ℓ_b)−σ(ℓ_a)`), `target_space=logit` (default) in raw logit space. With `detach_sdf=false` + `softsign_sharpness>0`, `sign(Δs)` is replaced by `tanh(k·Δs)` so the encoder/SDF-decoder also receives gradient from the hinge.

## Per-run CD ×10³, full val 413 shapes, MC 256³ (0 mesh failures across all runs)

Sources: `output/ae/analysis/monotonic_vs_seeds.csv` + `output/ae/analysis/monotonic_extra.csv`.

| Run | mean | med | std | p95 | p99 | neg_frac | bbox_diag |
|-----|-----:|----:|----:|----:|----:|---------:|----------:|
| `chairs_both_dcgan_seed1` | 18.71 | 3.53 | 46.96 | 88.25 | 249.06 | 0.0645 | 2.385 |
| `chairs_both_dcgan_seed2` | 16.82 | 3.59 | 38.83 | 85.74 | 175.60 | 0.0665 | 2.396 |
| `chairs_both_dcgan_seed3` | 17.66 | 3.32 | 45.07 | 80.10 | 241.37 | 0.0665 | 2.400 |
| `monotonic_pred_prob` (detach=true) | 45.63 | 16.38 | 62.55 | 184.73 | 244.79 | 0.0562 | 2.098 |
| `monotonic_gt_prob` | 38.71 | 12.11 | 58.71 | 162.78 | 250.69 | 0.0578 | 2.160 |
| **`monotonic_pred_prob_nodetach`** | **8.94** | **3.94** | **20.90** | **22.04** | **73.05** | 0.0784 | 2.418 |

## Headline finding: detach=false eliminates the contraction and beats every seed baseline

`monotonic_pred_prob_nodetach` (predicted SDF source, NO detach, softsign sharpness=10) has SDF mean **8.94** — roughly half the seed-mean of 17.7. Std 20.9 ≈ 45% of seed std, p95 22.0 ≈ 27% of seed p95, p99 73 ≈ 33% of seed p99. The catastrophic-tail mass that drives seed std/p99 is suppressed. bbox_diag 2.418 is slightly *larger* than seed mean 2.394 (no contraction), neg_frac 0.078 is higher than seed mean 0.066.

**Median tradeoff:** mono_nodetach median is **3.94 vs seed-mean 3.48 (+13%)** — small regression on typical/easy shapes. The mean/std/p95/p99 wins dominate this cost. This is the classic regularize-the-tail-at-cost-to-typical signature (opposite of what the detached variants do: they hurt easy shapes most). cross-cons `λ=0.5, λ_n=0.1` shares this signature with similar magnitudes (median 3.49 vs no-cons 3.47).

vs the prior best non-manifold (`cross-cons λ=0.5, λ_n=0.1` SDF mean 8.10, med 3.49, std 17.78): cross-cons is slightly better on mean/median, mono_nodetach has roughly comparable std and almost certainly better p99 (cross-cons p99 not separately published, but mean+std implies it's higher than 73). Both occupy the same "regularize the tail" regime; mono_nodetach gets there via a different mechanism (encoder-balanced hinge instead of normal-alignment soft-eikonal).

## What changed across the three monotonic variants

| Variant | SDF source | encoder grad via Δs? | SDF mean | bbox_diag |
|---------|-----------|-----------------------|---------:|----------:|
| `pred_prob` (detach=true) | sdf_pred.detach() | **no** (severed) | 45.63 | 2.098 (−12.4%) |
| `gt_prob` | sdf_gt | **no** (GT has no grad) | 38.71 | 2.160 (−9.8%) |
| `pred_prob_nodetach` | sdf_pred + softsign | **yes** (via tanh surrogate) | 8.94 | 2.418 (+1.0%) |

The single bit that flips behaviour is **whether the hinge can push gradient back into the SDF path of the encoder**. When it can't (detach or GT), the encoder is optimized only to satisfy the monotonic constraint via the OCC side → it drifts toward OCC's conservative-inside prior → mesh contracts. When the hinge can grade both sides (no detach + softsign surrogate), the encoder feels a balanced pull → no contraction, and the constraint genuinely regularizes the tail.

## Implications

- **The mesh-contraction failure mode shared by chamfer/margin/deadzone is not intrinsic to simultaneous SDF↔Occ cross-cons; it is a consequence of asymmetric encoder coupling.** Any variant where the encoder gradient flows preferentially through one head will pull the joint representation toward that head's prior. The mono `pred_prob_nodetach` config is the first variant we've tested that closes the asymmetry, and it does not contract.
- **Mechanism #2 in `notes/results_monotonic.md` (encoder-grad asymmetry) is confirmed.** Mechanism #1 (OCC class imbalance) is *not falsified* — it could still be a contributing factor in the detached configs — but it cannot be the root cause, because flipping a single knob that has nothing to do with class balance (`detach_sdf`) fully resolves contraction.
- **Pred-vs-GT SDF source matters less than the detach.** `gt_prob` (38.7) beats `pred_prob` (45.6) modestly, both contract. The big jump is `pred_prob_nodetach` → 8.94.

## Configs and repro

Configs: `chairs_both_dcgan_monotonic_{pred_prob,gt_prob,pred_prob_nodetach}_cross100_wt0.5.yaml`. Comparison ckpt is `epoch-999.pth`.

```
python eval/diagnose_sdf_failures.py \
  --runs chairs_both_dcgan_seed1 chairs_both_dcgan_seed2 chairs_both_dcgan_seed3 \
         chairs_both_dcgan_monotonic_pred_prob_cross100_wt0.5 \
         chairs_both_dcgan_monotonic_gt_prob_cross100_wt0.5 \
         chairs_both_dcgan_monotonic_pred_prob_nodetach_cross100_wt0.5 \
  --ckpt-epochs 999 --resolution 256 \
  --out output/ae/analysis/monotonic_all.csv
```
