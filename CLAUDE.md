# VecSetX — Joint SDF + Point Cloud Latent Study

## Goal
Joint SDF + PC decoder training on a shared latent for ShapeNet chairs.
Ablations: decoder combos (SDF/PC/both/+occ), input (xyz vs surfel), consistency loss, architectures (PointNet/DeepSDF, VecSet transformer).

## Environment
```bash
conda activate vecset && cd vecset   # Python 3.11, PyTorch 2.6+cu124, SDPA
pip install -e .                     # editable install (needed once, enables imports from subdirs)
```
**On HPC (Vista, Stampede3, etc.) the `vecset` env does not exist — use `vedit` instead** (Python 3.11, PyTorch 2.6+cu126).

## Data
- Preprocessed `.npz`: `../data/shapenet_npz/03001627/<model_id>.npz`
- Splits: `../data/shapenet_npz/shapenet_{train,val}.csv`
- Fields: `vol_points/sdf`, `near_points/sdf`, `surface_points/normals`, `occ_grid_{64,128}`

## Key files
| File | Role |
|------|------|
| `models/pointnet_ae.py` | PointNet encoder, DeepSDF/PC/Occ decoders |
| `models/autoencoder.py` | VecSet transformer AE, cross-attn + patch PC decoders |
| `engines/engine_ae.py` | Training loop: SDF, Chamfer, occ, consistency losses |
| `utils/shapenet.py` | Dataset loader |
| `utils/model_builder.py` | Model builder, checkpoint loader, encode/decode helpers |
| `configs/base.yaml` | Default hyperparameters |
| `utils/geometry.py` | Shared geometry: SDF grid, marching cubes, Chamfer distance |
| `eval/evaluate_mesh.py` | SDF eval via marching cubes + Chamfer; PC eval direct |
| `eval/diagnose_sdf_failures.py` | Per-shape SDF diagnosis: neg_frac, bbox_diag, CD across runs |
| `models/rectified_flow.py` | Rectified flow for latent generation |
| `train_flow.py` / `sample_flow.py` / `cache_latents.py` | Flow pipeline |

## Training
```bash
python train.py configs/<config>.yaml [key=value overrides]
# e.g. python train.py configs/pointnet_both_surfel.yaml decoder.lambda_pc=2.0
```
Configs: `pointnet_{sdf,pc,both_surfel,both_surfel_crosscons_ramp}.yaml`, `vecset_{both_xattn_pc,patch_{sdf,pc,both}}.yaml`

## Evaluation notes
- **Use DCGAN occ decoder results only** — `chairs_both_film` (FiLM occ decoder) results are superseded and should be ignored in any table or comparison. The canonical "SDF + PC + occ" baseline is `chairs_both_dcgan` (`output/ae/chairs_both_dcgan/`).

## Key results (ShapeNet chairs val, 413 shapes, CD ×10³)

Consistency variants:
- "cross cons" = SDF↔PC only (via `cross_decoder_consistency`).
- "both cons (BCE)" = SDF↔PC + SDF↔Occ using the **original BCE** SDF-Occ loss (old runs, pre-commit `8e8f9ed`).
- "both cons (chamfer)" = SDF↔PC + SDF↔Occ using the **surface-face Chamfer + normal** variant (`sdf_occ_consistency_type: chamfer`, current default).
- "both cons (margin)" = SDF↔PC + SDF↔Occ **hinge-on-sign margin** loss (`sdf_occ_consistency_type: margin`), which samples voxels near the occ boundary and penalizes sign disagreement outside a dead-zone.
- All consistency losses activate at epoch 500 unless noted. "100→500 then 500+" = SDF↔Occ active in [100, 500) only, SDF↔PC active from 500 onwards (non-overlapping schedule; requires `sdf_occ_consistency_end_epoch`).

### Point cloud decoder (direct)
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

### SDF decoder (marching cubes 256³)
| Config | Epochs | CD Mean | CD Med | CD Std |
|--------|--------|---------|--------|--------|
| SDF + PC + occ (DCGAN) + 100→500 occ-chamfer then 500+ cross λ=1.0 | 1000 | **9.24** | 3.46 | **22.55** |
| SDF + PC + occ (DCGAN) + cross cons λ=0.5 | 1000 | 9.29 | 3.50 | 21.81 |
| Crosscons step | 1000 | 10.11 | 3.70 | 24.10 |
| SDF + PC + occ (DCGAN) + cross cons λ=1.0 | 1000 | 10.47 | 3.77 | 23.57 |
| SDF + PC + occ (DCGAN) + both cons (margin) λ=1.0 | 1000 | 13.06 | 4.00 | 30.59 |
| SDF + PC + occ (DCGAN) + both cons (margin, detach_sdf) λ=1.0 | 1000 | 13.10 | 4.84 | 28.54 |
| SDF + PC + occ (DCGAN) + both cons (BCE) λ=0.5 | 1000 | 14.58 | 3.98 | 31.91 |
| SDF + PC + occ (DCGAN) + both cons (chamfer) λ=1.0 | 1000 | 15.17 | 4.47 | 33.17 |
| SDF + PC + occ (DCGAN) | 1000 | 17.27 | **3.47** | 40.89 |
| SDF + PC + occ (DCGAN) + both cons (BCE) λ=1.0 | 950 | 77.27 | 29.68 | 101.50 |
| SDF + PC + occ (DCGAN) + both cons (chamfer) λ=0.1 | 1000 | 81.88 | 32.03 | 137.12 |

Key findings:
- **Non-overlapping schedule (100→500 occ-chamfer, then 500+ cross) matches the best cross-cons-only SDF (9.24 vs 9.29)** and gives competitive PC quality (3.00). Running SDF↔Occ *before* SDF↔PC kicks in avoids the interference we see when both losses act simultaneously.
- **All simultaneous SDF-occ consistency variants cause mesh contraction.** Diagnosed via `eval/diagnose_sdf_failures.py` at res=64: margin, deadzone+margin, and deadzone+nomargin all reduce neg_frac from 0.065 (baseline) to ~0.049 and bbox_diag from 2.37 to ~1.97, with 1–4 shapes producing no mesh. The dead zone does not help — the contracting gradient comes from voxels outside it. Chamfer-type cons does not contract (neg_frac/bbox_diag near baseline) but causes surface distortion instead. The non-overlapping schedule avoids contraction entirely.
- Margin SDF↔Occ (13.06) is gentler than overlapping chamfer SDF↔Occ (15.17) but still worse than cross-cons-only.
- `sdf_occ_margin_detach_sdf=true` does **not** isolate SDF quality (13.10 ≈ 13.06 no-detach). Detaching `sdf_pred` stops the gradient through the SDF decoder weights but not through the **shared encoder**: the loss depends on `occ_logits = occ_decoder(latent)`, so the encoder still receives an update that changes what the SDF decoder reads downstream. True isolation requires also detaching `latent` before the occ forward (or passing a frozen-encoder copy).
- Chamfer SDF↔Occ at λ=0.1 (81.88) is **worse** than at λ=1.0 (15.17) — a small weight appears to destabilise SDF rather than softening the constraint; 2/413 meshes failed to form. Do not treat SDF↔Occ chamfer as a "smaller-is-safer" knob.
- λ=1.0 both-cons with the legacy BCE SDF-Occ loss (77.27) is an outlier from the pre-commit-`8e8f9ed` BCE implementation and should not be compared with newer chamfer/margin runs.

Configs: `chairs_both_dcgan`, `chairs_both_dcgan_cons500{,_wt0.5,_xonly,_wt0.5_xonly,_occcons500_wt{1.0,0.1},_occmargin500_wt1.0,_occmargindetach500_wt1.0}`, `chairs_both_dcgan_occcons100to500_then_cons500_wt1.0`.

### Occ-as-SDF runs (binary occ replaced by dense SDF supervision on the occ decoder)
`chairs_both_dcgan_occsdfl1` (L1) and `chairs_both_dcgan_occsdfl2` (L2) train the DCGAN occ decoder channel as a second SDF predictor supervised on `sdf_grid_64`, with no cross-cons. Complete to ep999, serve as no-cons baselines. `chairs_both_dcgan_occsdfl1_cons500` / `_occsdfl2_cons500` resume from their ep500 checkpoints and add L2 SDF-SDF consistency (`sdf_occ_consistency_type: l2`) for ep500–999. `chairs_both_dcgan_occcons500_only` resumes from `chairs_both_dcgan/checkpoint-500.pth` and applies chamfer SDF↔Occ consistency only (no cross-cons) — isolates the occ-sdf consistency effect.

### Manifold consistency runs (in progress)
`chairs_both_dcgan_manifold` and `chairs_both_dcgan_manifold_occdeadzone500_wt1.0` — manifold-interpolation consistency variant. Both in progress; `_manifold_occdeadzone500_wt1.0` has per-epoch evals at ep500–900, ep999 eval pending.

### Logit-target SDF↔Occ hinge investigation (in progress)
The deadzone hinge with the original prob-space target (`tanh(s·(0.5−occ_prob))`) suffers from σ·sech² double saturation that kills gradient on the OCC decoder at confidently-wrong voxels — diagnosed as the root cause of the mesh-contraction failure mode. Logit-space target (`clamp(-occ_logit/k, -1, 1)`) is now the default for the deadzone variant. See `notes/sdf_occ_hinge_investigation.md` for the full chain (val-metric blind spot, U-shaped collapse trajectory, SDF-vs-OCC GT-correctness on fired voxels, manifold-only ablation design).

Three active runs from this thread:
- `chairs_both_dcgan_flowmanifold_logithinge100_cross100_wt0.5_resume50` — fix_logit, train-shape + flow-manifold cons. Reaches CD-vs-GT 5.16 at ep999 (vs baseline 3.48). Residual gap is a **transient catastrophic collapse** at ep450–500 affecting ~14% of val shapes, then recovers — opposite of overfitting.
- `chairs_both_dcgan_flowmanifold_logithinge100_cross100_wt0.5_synthonly` — train-shape cons OFF, manifold cons only. Tests whether moving consistency to synthetic latents avoids the collapse.
- `chairs_both_dcgan_logithinge100_cross100_wt0.5_trainonly` — control: train-shape cons ON, manifold OFF. Should reproduce fix_logit's collapse if train-shape branch is the destabiliser.

### Recent ablations evaluated 2026-05-01 (val split = 677 chairs, NOT comparable to 413-shape table above)
| Config | PC CD mean / med | SDF CD mean / med (mc 256³) | Mesh fail | Occ IoU mean / med |
|--------|------------------|------------------------------|-----------|--------------------|
| `chairs_both_dcgan_gteikonal0.1` (λ_eikonal=0.1, no cons) | 2.92 / 2.01 | **125.7 / 24.6** ⚠️ | **16/677** | 0.617 / 0.667 |
| `chairs_both_dcgan_cross100_wt0.5_lambdanormal0_bs64` (cross-cons λ=0.5 from ep100, λ_normal_pc=0, bs=64) | 2.91 / 2.03 | 26.1 / 3.59 | 0/677 | 0.617 / 0.662 |

Findings:
- **λ_eikonal=0.1 is ~100× too high.** 16/677 shapes have no zero crossing on a 256³ grid — SDF entirely positive or negative. Of the rest, median CD 24.6 vs healthy ~3.5. Training metrics didn't catch this: `val_pred_neg_frac=0.271`, `val_sdf_sign_err=0.247` looked normal at ep999. Diagnostic is `train_loss_eikonal=0.42` — model couldn't satisfy ‖∇SDF‖≈1 at this capacity, so optimizer pushed the field into eikonal-flavored shapes that lose the zero level set. PC and occ heads unaffected (don't depend on the SDF level set).
- **`lambda_normal_pc=0` and `batch_size=64` are both safe knobs.** Removing PC normal-alignment loss didn't hurt PC (2.91 ≈ baseline cross-cons 2.85–2.96 on the older split); doubling batch size to 64 trains fine.
- **PC and occ decoders are de-facto unaffected by SDF disasters** — both runs are PC≈2.91, IoU≈0.617. Shared encoder is rich enough that downstream heads survive even when SDF is in trouble.

Caveats:
- The new 677-shape val split (all chairs in `shapenet_val.csv`) gives larger CD std numbers than the older 413-shape split used in the main table — don't compare across tables.
- Eval JSON files: `output/ae/<run>/{eval_mesh_r256_val.json, eval_pc_val.json, eval_occ_r64_val.json}`.

## Code notes (2026-05-01)
- `engines/engine_ae.py` dispatches on `decoder.sdf_occ_consistency_type`: `chamfer` (surface-face Chamfer+normal), `margin` (hinge-on-sign), `deadzone` (margin with dead zone near boundary), `l2` (direct L2 between two SDF outputs — requires `occ_loss_type: sdf_l1/sdf_l2`). Margin/deadzone controlled by `sdf_occ_margin{,_n_samples,_sharpness,_detach_sdf}`.
- **Deadzone target space:** `sdf_occ_deadzone_target_space ∈ {prob, logit}` (default `logit`); `sdf_occ_deadzone_logit_scale` (default 5.0) scales the linear region. Logit target avoids the σ·sech² double saturation diagnosed in the prob variant.
- `decoder.sdf_occ_consistency_end_epoch` (exclusive upper bound) supports non-overlapping schedules.
- `occ_loss_type: sdf_l1 | sdf_l2` reinterprets the DCGAN occ decoder output as a dense SDF, supervised on `sdf_grid_64`. Used in `occsdfl1`/`occsdfl2` runs.
- Model `forward()` in both `pointnet_ae.py` and `autoencoder.py` takes an `active` kwarg (set of `{'sdf','pc','occ'}`); inactive decoders are skipped. `active=None` preserves prior behaviour.
- **Manifold-shape consistency** (`use_manifold_consistency: true`): runs the same cross-cons + SDF↔Occ losses on synthetic latents (interp+noise via `build_manifold_latents`, or flow-sampled via `flow_manifold_ckpt`). Gating is now decoupled from train-shape cons — `do_cross`/`do_sdf_occ` key off active-set + epoch window, so train-shape weights can be 0 with manifold-side still on. `manifold_sdf_occ_weight` (defaults to `sdf_occ_consistency_weight`) lets you set the manifold-side hinge weight independently.
- **Slim DCGAN occ decoder** (`occ_decoder_type: dcgan_slim`): adds a low-rank bottleneck FC (`voxel_bottleneck_channels`, default 4) decoupled from the conv-stack width (`voxel_base_channels`). With latent=256, C_bot=4, C=32 the decoder is ~270k params (5× smaller than DCGAN base=64) — used for capacity-ablation runs (`chairs_both_dcgan_slim*`).
- **Val loop now consumes `cat(vol, near)` like train** (`utils/shapenet.py`). Logs `val/loss_vol` and `val/pred_neg_frac`. `pred_neg_frac` (fraction of val SDF queries < 0) is a single robust scalar that catches "all-positive SDF" collapses missed by `loss_near`/`loss_near_p99`/`sdf_sign_err`/`loss_vol` (all of which evaluate at points where `|sdf_gt|` is small or get clamped).

## Monitoring
```bash
tensorboard --logdir output/ae/
```
Scalars: `loss`, `lr`, `loss_vol`, `loss_near`, `loss_eikonal`, `loss_surface`, `loss_chamfer`, `loss_occ`, `loss_consistency`, `val/pred_neg_frac`, `val/loss_vol`.
