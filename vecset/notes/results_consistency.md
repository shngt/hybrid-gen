# Cross-cons + simultaneous SDF↔Occ consistency results

ShapeNet chairs val, 413 shapes, CD ×10³, ckpt epoch-999 unless noted.

## Variants
- **cross cons** = SDF↔PC only (via `cross_decoder_consistency`).
- **both cons (BCE)** = SDF↔PC + SDF↔Occ using the original BCE SDF-Occ loss (pre-commit `8e8f9ed`).
- **both cons (chamfer)** = SDF↔PC + SDF↔Occ surface-face Chamfer + normal (`sdf_occ_consistency_type: chamfer`).
- **both cons (margin)** = SDF↔PC + SDF↔Occ hinge-on-sign margin (`sdf_occ_consistency_type: margin`).
- **100→500 then 500+** = SDF↔Occ active in [100, 500) only, SDF↔PC active from 500 onwards (`sdf_occ_consistency_end_epoch`).
- All consistency losses activate at epoch 500 unless noted.

## Point cloud decoder (direct)
| Config | Epochs | CD Mean | CD Med | CD Std |
|--------|--------|---------|--------|--------|
| SDF + PC + occ (DCGAN) + cross cons λ=1.0 | 1000 | **2.85** | 2.08 | **2.81** |
| SDF + PC + occ (DCGAN) + cross cons λ=0.5 | 1000 | 2.88 | 2.06 | 2.96 |
| SDF + PC + occ (DCGAN) | 1000 | 2.89 | **2.05** | 2.89 |
| SDF + PC + occ (DCGAN) + both cons (BCE) λ=0.5 | 1000 | 2.95 | 2.14 | 2.96 |
| Crosscons step | 1000 | 2.96 | 2.19 | 3.32 |
| SDF + PC + occ (DCGAN) + both cons (BCE) λ=1.0 | 950 | 2.98 | 2.22 | 3.36 |
| SDF + PC + occ (DCGAN) + 100→500 occ-chamfer then 500+ cross λ=1.0 | 1000 | 3.00 | 2.16 | 3.26 |
| SDF + PC + occ (DCGAN) + both cons (margin) λ=1.0 | 1000 | 3.00 | 2.19 | 3.29 |
| SDF + PC + occ (DCGAN) + both cons (margin, detach_sdf) λ=1.0 | 1000 | 3.01 | 2.17 | 3.43 |
| SDF + PC + occ (DCGAN) + both cons (chamfer) λ=1.0 | 1000 | 3.02 | 2.18 | 3.47 |
| SDF + PC + occ (DCGAN) + both cons (chamfer) λ=0.1 | 1000 | 3.04 | 2.22 | 3.51 |

## SDF decoder (marching cubes 256³)
| Config | Epochs | CD Mean | CD Med | CD Std |
|--------|--------|---------|--------|--------|
| SDF + PC + occ (DCGAN) + cross cons λ=0.5 (λ_n=0.1) | 1000 | **8.10** | 3.49 | **17.78** |
| SDF + PC + occ (DCGAN) + 100→500 occ-chamfer then 500+ cross λ=1.0 | 1000 | 9.24 | 3.46 | 22.55 |
| SDF + PC + occ (DCGAN) + cross cons λ=0.5, λ_n=0 | 1000 | 15.95 | 3.47 | 43.69 |
| Crosscons step | 1000 | 10.11 | 3.70 | 24.10 |
| SDF + PC + occ (DCGAN) + cross cons λ=1.0 | 1000 | 10.47 | 3.77 | 23.57 |
| SDF + PC + occ (DCGAN) + both cons (margin) λ=1.0 | 1000 | 13.06 | 4.00 | 30.59 |
| SDF + PC + occ (DCGAN) + both cons (margin, detach_sdf) λ=1.0 | 1000 | 13.10 | 4.84 | 28.54 |
| SDF + PC + occ (DCGAN) + both cons (BCE) λ=0.5 | 1000 | 14.58 | 3.98 | 31.91 |
| SDF + PC + occ (DCGAN) + both cons (chamfer) λ=1.0 | 1000 | 15.17 | 4.47 | 33.17 |
| SDF + PC + occ (DCGAN) | 1000 | 17.27 | **3.47** | 40.89 |
| SDF + PC + occ (DCGAN) + both cons (BCE) λ=1.0 | 950 | 77.27 | 29.68 | 101.50 |
| SDF + PC + occ (DCGAN) + both cons (chamfer) λ=0.1 | 1000 | 81.88 | 32.03 | 137.12 |

## Key findings
- **Cross cons λ=0.5 with λ_n=0.1 is the best non-manifold SDF (8.10 mean)** — only `manifold_purehinge75_cross100_wt0.5` (7.71, simple-manifold) beats it.
- **Soft-eikonal/normal-cons term carries the cross-cons gain.** Disabling `lambda_normal` (0.1 → 0) on the same run reverts SDF mean from 8.10 → 15.95 (≈ no-cons baseline 17.22) and inflates std from 17.78 → 43.69. Median unchanged (3.47–3.49) — the normal-alignment term suppresses the long tail of outlier SDF failures, not the bare PC↔SDF positional consistency. PC mean and occ IoU are unchanged.
- **Non-overlapping schedule (100→500 occ-chamfer, then 500+ cross) is competitive (9.24)** but no longer best; running SDF↔Occ *before* SDF↔PC avoids the interference seen when both losses act simultaneously.
- **All simultaneous SDF-occ consistency variants cause mesh contraction.** Diagnosed via `eval/diagnose_sdf_failures.py` at res=64: margin, deadzone+margin, deadzone+nomargin all reduce neg_frac from 0.065 (baseline) to ~0.049 and bbox_diag from 2.37 to ~1.97, with 1–4 shapes producing no mesh. The dead zone does not help — the contracting gradient comes from voxels outside it. Chamfer-type cons does not contract (neg_frac/bbox_diag near baseline) but causes surface distortion instead. The non-overlapping schedule avoids contraction entirely.
- Margin SDF↔Occ (13.06) is gentler than overlapping chamfer SDF↔Occ (15.17) but still worse than cross-cons-only.
- **CAVEAT (2026-12-14): the margin λ=1.0 row above (13.06 / 4.00 / 30.59) is the PRE-BUGFIX run.** Those numbers live in
  `chairs_both_dcgan_cons500_occmargin500_wt1.0.prebugfix_backup/eval_mesh_r256_val.json`. The current post-fix directory
  `chairs_both_dcgan_cons500_occmargin500_wt1.0/` reports **76.47 mean / 29.41 med** — a 6× difference, and it is the
  contraction-failure tier, not the gentle tier. Settle which is the number of record before quoting the margin row again.
  (The detach row, 13.10 / 4.84 / 28.54, comes from the non-backup `_occmargindetach500_wt1.0/` directory.)
- `sdf_occ_margin_detach_sdf=true` does **not** isolate SDF quality (13.10 ≈ 13.06 no-detach). Detaching `sdf_pred` stops the gradient through SDF decoder weights but not through the **shared encoder**: the loss depends on `occ_logits = occ_decoder(latent)`, so the encoder still receives an update that changes what the SDF decoder reads downstream. True isolation requires also detaching `latent` before the occ forward.
- Chamfer SDF↔Occ at λ=0.1 (81.88) is **worse** than at λ=1.0 (15.17) — small weight destabilises SDF rather than softening the constraint; 2/413 meshes failed. Do not treat SDF↔Occ chamfer as a "smaller-is-safer" knob.
- λ=1.0 both-cons with legacy BCE SDF-Occ loss (77.27) is an outlier from pre-commit-`8e8f9ed` BCE implementation; not comparable to newer chamfer/margin runs.

Configs: `chairs_both_dcgan`, `chairs_both_dcgan_cons500{,_wt0.5,_xonly,_wt0.5_xonly,_occcons500_wt{1.0,0.1},_occmargin500_wt1.0,_occmargindetach500_wt1.0}`, `chairs_both_dcgan_occcons100to500_then_cons500_wt1.0`.

## Occ-as-SDF runs
`chairs_both_dcgan_occsdfl1` (L1) and `chairs_both_dcgan_occsdfl2` (L2) train the DCGAN occ decoder channel as a second SDF predictor supervised on `sdf_grid_64`, with no cross-cons. Complete to ep999, serve as no-cons baselines. `chairs_both_dcgan_occsdfl1_cons500` / `_occsdfl2_cons500` resume from their ep500 checkpoints and add L2 SDF-SDF consistency (`sdf_occ_consistency_type: l2`) for ep500–999. `chairs_both_dcgan_occcons500_only` resumes from `chairs_both_dcgan/checkpoint-500.pth` and applies chamfer SDF↔Occ consistency only (no cross-cons) — isolates the occ-sdf consistency effect.
