# Manifold-shape consistency results

`use_manifold_consistency: true` runs the same cross + SDF↔Occ losses on synthetic latents. Two source modes:
- **Simple manifold** = `build_manifold_latents` (lerp between two batch latents + Gaussian z-noise).
- **Flow manifold** = sampled from a frozen rectified-flow checkpoint (`flow_manifold_ckpt`).

## Full-val ep999 (DCGAN base, λ=0.5, deadzone+logit hinge, cross-cons activated by ep100)

| Config | manifold src | train-cons | manifold-cons | SDF mean | SDF med | PC mean | IoU mean |
|--------|-------------:|------------|---------------|---------:|--------:|--------:|---------:|
| `chairs_both_dcgan_manifold_purehinge75_cross100_wt0.5` | interp+noise | ON | ON  | **7.71** | 4.22 | 3.33 | 0.535 |
| `chairs_both_dcgan_manifold_cross100_wt0.5` (cross only) | interp+noise | ON | ON  | 9.37 | 5.31 | 3.21 | 0.529 |
| `chairs_both_dcgan_manifold_purehinge500_wt0.5` | interp+noise | ON (ep500+) | ON | 9.63 | 4.02 | 3.24 | 0.535 |
| `chairs_both_dcgan_manifold_occdeadzone500_wt1.0` | interp+noise | ON (ep500+) | ON | 9.62 | 4.45 | 3.24 | 0.531 |
| `chairs_both_dcgan_manifold` (cross-only @ ep500) | interp+noise | ON (ep500+) | ON | 9.68 | 4.06 | 2.97 | 0.551 |
| `chairs_both_dcgan_logithinge100_cross100_wt0.5_trainonly` | — (off) | ON | OFF | 9.42 | 3.91 | 3.25 | **0.525** |
| `chairs_both_dcgan_flowmanifold_logithinge100_cross100_wt0.5_synthonly` | flow | OFF | ON | 19.73 | 4.04 | 3.25 | 0.448 |
| `chairs_both_dcgan_flowmanifold_logithinge100_cross100_wt0.5_resume50` | flow | ON | ON | 39.68 | 14.21 | 3.25 | 0.493 |

## Findings
- **Simple-manifold (interp+noise) is markedly better than flow-manifold.** Best simple-manifold simultaneous-cons row (`manifold_purehinge75_cross100_wt0.5`, SDF mean 7.71) beats every flow-manifold full-val number, including `_trainonly` (9.42) and the no-cons baseline (9.24). Stacking simple-manifold + train-shape cons appears mildly *helpful* on SDF mean.
- **Flow-manifold is destabilising on full val.** Flow-`_synthonly` (manifold-only) has SDF mean 19.73 with std 61.87 — long tail. Flow-`_resume50` (train + flow-manifold) has SDF mean 39.68, the worst of the family. The "5.16" CD figure cited in earlier writeups was a 4-shape mini-eval from `notes/sdf_occ_hinge_investigation.md`, **not** a full-val number. Full-val flow-manifold runs do not "recover" by ep999.
- **PC is invariant** across the entire family at ~3.2 — cross-cons doesn't move the PC head once converged.
- Simple-manifold's `_manifold` (cross-cons-only @ ep500) has the best occ IoU (0.551) — the deadzone SDF↔Occ branch costs ~0.02 IoU regardless of source.
- The flow-vs-simple gap is the live mystery: same loss, same active branches, only the *source distribution* of synthetic latents changes. Flow latents are nearer the data manifold than interp+noise latents but push the decoder harder in a region that breaks SDF.

## Logit-target SDF↔Occ hinge investigation
The deadzone hinge with the original prob-space target (`tanh(s·(0.5−occ_prob))`) suffers from σ·sech² double saturation that kills gradient on the OCC decoder at confidently-wrong voxels — diagnosed as the root cause of the mesh-contraction failure mode. Logit-space target (`clamp(-occ_logit/k, -1, 1)`) is now the default for the deadzone variant. See `notes/sdf_occ_hinge_investigation.md` for the full chain.

Caveat on `notes/sdf_occ_hinge_investigation.md`: the "fix_logit recovers to 5.16" claim is from a 4-shape hand-picked subset, not val. Full-val numbers above show no such recovery for flow-manifold variants. The mini-eval is fine as a within-shape trajectory probe but should not be cited as a CD comparison.

### Diagnostic [425, 550] window
(`output/ae/analysis/sdf_failures_logithinge_window.csv`, `output/ae/analysis/sdf_occ_correctness/`)
- SYNTH (flow-manifold only) oscillates with ~50-ep period — bbox_diag swings 2.04↔2.41, 12 skipped meshes at ep 425/475/550. Hinge stats are flat across the oscillation, so the hinge is not the destabiliser.
- TRAIN (train-shape only) has a single sharp transient at ep475 (17 skipped, neg_frac 0.039), then recovers and stays healthy through ep999.
- Logit-target fix is holding: far-band sdf_wrong loss share is 0.0–1.0% across all (run, epoch) — pre-fix this was dominant.
