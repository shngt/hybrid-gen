# Legacy chairs-era results (ShapeNet chairs, 03001627)

Moved out of CLAUDE.md to condense it. These are the single-category (chairs) ablations that
preceded the full-ShapeNet PointNet-vs-VecSet / OOD thread. Superseded for the headline story but
kept for record. **Use the DCGAN occ decoder results only** — `chairs_both_dcgan`
(`output/ae/chairs_both_dcgan/`) is canonical; FiLM occ-decoder (`chairs_both_film`) is superseded.

## Consistency variants (definitions)
- "cross cons" = SDF↔PC only (`cross_decoder_consistency`).
- "both cons (BCE)" = SDF↔PC + SDF↔Occ with original BCE SDF-Occ (pre-commit `8e8f9ed`).
- "both cons (chamfer)" = SDF↔PC + SDF↔Occ surface-face Chamfer+normal (`sdf_occ_consistency_type: chamfer`).
- "both cons (margin)" = SDF↔PC + SDF↔Occ hinge-on-sign margin (`sdf_occ_consistency_type: margin`).
- Consistency losses activate at epoch 500 unless noted. "100→500 then 500+" = SDF↔Occ in [100,500), SDF↔PC from 500 (non-overlapping; needs `sdf_occ_consistency_end_epoch`).

## Point cloud decoder (direct), val 413 shapes, CD ×10³
| Config | Epochs | CD Mean | CD Med | CD Std |
|--------|--------|---------|--------|--------|
| SDF+PC+occ (DCGAN) + cross cons λ=1.0 | 1000 | **2.85** | 2.08 | **2.81** |
| SDF+PC+occ (DCGAN) + cross cons λ=0.5 | 1000 | 2.88 | 2.06 | 2.96 |
| SDF+PC+occ (DCGAN) | 1000 | 2.89 | **2.05** | 2.89 |
| SDF+PC+occ (DCGAN) + both cons (BCE) λ=0.5 | 1000 | 2.95 | 2.14 | 2.96 |
| Crosscons step | 1000 | 2.96 | 2.19 | 3.32 |
| SDF+PC+occ (DCGAN) + both cons (BCE) λ=1.0 | 950 | 2.98 | 2.22 | 3.36 |
| SDF+PC+occ (DCGAN) + 100→500 occ-chamfer then 500+ cross λ=1.0 | 1000 | 3.00 | 2.16 | 3.26 |
| SDF+PC+occ (DCGAN) + both cons (margin) λ=1.0 | 1000 | 3.00 | 2.19 | 3.29 |
| SDF+PC+occ (DCGAN) + both cons (margin, detach_sdf) λ=1.0 | 1000 | 3.01 | 2.17 | 3.43 |
| SDF+PC+occ (DCGAN) + both cons (chamfer) λ=1.0 | 1000 | 3.02 | 2.18 | 3.47 |
| SDF+PC+occ (DCGAN) + both cons (chamfer) λ=0.1 | 1000 | 3.04 | 2.22 | 3.51 |

## SDF decoder (marching cubes 256³), val 413 shapes, CD ×10³
| Config | Epochs | CD Mean | CD Med | CD Std |
|--------|--------|---------|--------|--------|
| SDF+PC+occ (DCGAN) + 100→500 occ-chamfer then 500+ cross λ=1.0 | 1000 | **9.24** | 3.46 | **22.55** |
| SDF+PC+occ (DCGAN) + cross cons λ=0.5 | 1000 | 9.29 | 3.50 | 21.81 |
| Crosscons step | 1000 | 10.11 | 3.70 | 24.10 |
| SDF+PC+occ (DCGAN) + cross cons λ=1.0 | 1000 | 10.47 | 3.77 | 23.57 |
| SDF+PC+occ (DCGAN) + both cons (margin) λ=1.0 | 1000 | 13.06 | 4.00 | 30.59 |
| SDF+PC+occ (DCGAN) + both cons (margin, detach_sdf) λ=1.0 | 1000 | 13.10 | 4.84 | 28.54 |
| SDF+PC+occ (DCGAN) + both cons (BCE) λ=0.5 | 1000 | 14.58 | 3.98 | 31.91 |
| SDF+PC+occ (DCGAN) + both cons (chamfer) λ=1.0 | 1000 | 15.17 | 4.47 | 33.17 |
| SDF+PC+occ (DCGAN) | 1000 | 17.27 | **3.47** | 40.89 |
| SDF+PC+occ (DCGAN) + both cons (BCE) λ=1.0 | 950 | 77.27 | 29.68 | 101.50 |
| SDF+PC+occ (DCGAN) + both cons (chamfer) λ=0.1 | 1000 | 81.88 | 32.03 | 137.12 |

Key findings:
- Non-overlapping schedule (100→500 occ-chamfer, then 500+ cross) matches best cross-cons-only SDF (9.24 vs 9.29) with competitive PC (3.00). Running SDF↔Occ before SDF↔PC avoids simultaneous-loss interference.
- All *simultaneous* SDF-occ consistency variants cause mesh contraction (`eval/diagnose_sdf_failures.py`, res 64): neg_frac 0.065→~0.049, bbox_diag 2.37→~1.97, 1–4 shapes no mesh. Dead zone doesn't help (contracting gradient is from voxels outside it). Chamfer-type doesn't contract but distorts surface. Non-overlapping schedule avoids contraction.
- `sdf_occ_margin_detach_sdf=true` does NOT isolate SDF (13.10≈13.06): detaching `sdf_pred` stops grad through SDF weights but not the shared encoder (loss depends on `occ_logits=occ_decoder(latent)`). True isolation needs detaching `latent` too.
- Chamfer SDF↔Occ λ=0.1 (81.88) WORSE than λ=1.0 (15.17) — small weight destabilises; not a "smaller-is-safer" knob.
- λ=1.0 both-cons legacy BCE (77.27) is a pre-`8e8f9ed` outlier; don't compare to chamfer/margin.

Configs: `chairs_both_dcgan`, `chairs_both_dcgan_cons500{,_wt0.5,_xonly,_wt0.5_xonly,_occcons500_wt{1.0,0.1},_occmargin500_wt1.0,_occmargindetach500_wt1.0}`, `chairs_both_dcgan_occcons100to500_then_cons500_wt1.0`.

## Occ-as-SDF runs
`chairs_both_dcgan_occsdfl{1,2}` train the DCGAN occ decoder as a 2nd SDF predictor on `sdf_grid_64` (L1/L2), no cross-cons; ep999 no-cons baselines. `_occsdfl{1,2}_cons500` resume ep500 + add L2 SDF-SDF cons (`sdf_occ_consistency_type: l2`). `chairs_both_dcgan_occcons500_only` resumes `chairs_both_dcgan/checkpoint-500.pth` + chamfer SDF↔Occ only.

## Manifold consistency
`chairs_both_dcgan_manifold`, `_manifold_occdeadzone500_wt1.0` — manifold-interpolation consistency on synthetic latents (`use_manifold_consistency`, `build_manifold_latents` or `flow_manifold_ckpt`). `manifold_sdf_occ_weight` sets manifold-side hinge weight independently.

## Logit-target SDF↔Occ hinge
Deadzone hinge with prob-space target `tanh(s·(0.5−occ_prob))` suffers σ·sech² double saturation killing gradient at confidently-wrong voxels → mesh-contraction root cause. Logit target `clamp(−occ_logit/k,−1,1)` is default for deadzone. `sdf_occ_deadzone_target_space ∈ {prob,logit}` (default logit); `sdf_occ_deadzone_logit_scale` (default 5.0).
Runs: `chairs_both_dcgan_flowmanifold_logithinge100_cross100_wt0.5_resume50` (CD-vs-GT 5.16 @ep999 vs 3.48 baseline; residual = transient collapse ep450–500 on ~14% val, then recovers), `_synthonly`, `_logithinge100_cross100_wt0.5_trainonly`.

## Recent ablations (2026-05-01, val 677 chairs — NOT comparable to 413 table)
| Config | PC CD mn/md | SDF CD mn/md (mc256³) | Mesh fail | Occ IoU mn/md |
|--------|-------------|------------------------|-----------|---------------|
| `chairs_both_dcgan_gteikonal0.1` | 2.92/2.01 | **125.7/24.6** ⚠️ | **16/677** | 0.617/0.667 |
| `chairs_both_dcgan_cross100_wt0.5_lambdanormal0_bs64` | 2.91/2.03 | 26.1/3.59 | 0/677 | 0.617/0.662 |
- λ_eikonal=0.1 ~100× too high: 16/677 no zero-crossing @256³; median CD 24.6 vs ~3.5. Training metrics missed it (`val_pred_neg_frac=0.271`, `val_sdf_sign_err=0.247` looked normal); diagnostic was `train_loss_eikonal=0.42`.
- `lambda_normal_pc=0` and `batch_size=64` both safe. PC/occ heads de-facto unaffected by SDF disasters (don't depend on level set).

## Engine code notes (chairs era)
- `engines/engine_ae.py` dispatches on `decoder.sdf_occ_consistency_type`: chamfer / margin / deadzone / l2 (l2 needs `occ_loss_type: sdf_l1|sdf_l2`). Margin/deadzone via `sdf_occ_margin{,_n_samples,_sharpness,_detach_sdf}`.
- `decoder.sdf_occ_consistency_end_epoch` (exclusive) for non-overlapping schedules.
- `occ_loss_type: sdf_l1|sdf_l2` reinterprets DCGAN occ output as dense SDF on `sdf_grid_64`.
- `forward(active={'sdf','pc','occ'})` skips inactive decoders (`active=None` = prior behaviour).
- Slim DCGAN occ decoder (`occ_decoder_type: dcgan_slim`): low-rank bottleneck FC (`voxel_bottleneck_channels`, default 4) decoupled from conv width (`voxel_base_channels`); ~270k params.
- Val loop consumes `cat(vol,near)` like train; logs `val/loss_vol`, `val/pred_neg_frac` (fraction of val SDF<0 — catches all-positive collapses missed by loss_near/p99/sdf_sign_err/loss_vol).
