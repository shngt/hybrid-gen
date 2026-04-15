# VecSetX — Joint SDF + Point Cloud Latent Study

## Goal
Joint SDF + PC decoder training on a shared latent for ShapeNet chairs.
Ablations: decoder combos (SDF/PC/both/+occ), input (xyz vs surfel), consistency loss, architectures (PointNet/DeepSDF, VecSet transformer).

## Environment
```bash
conda activate vecset && cd vecset   # Python 3.11, PyTorch 2.6+cu124, SDPA
pip install -e .                     # editable install (needed once, enables imports from subdirs)
```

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
- Margin SDF↔Occ (13.06) is gentler than overlapping chamfer SDF↔Occ (15.17) but still worse than cross-cons-only.
- `sdf_occ_margin_detach_sdf=true` does **not** isolate SDF quality (13.10 ≈ 13.06 no-detach). Detaching `sdf_pred` stops the gradient through the SDF decoder weights but not through the **shared encoder**: the loss depends on `occ_logits = occ_decoder(latent)`, so the encoder still receives an update that changes what the SDF decoder reads downstream. True isolation requires also detaching `latent` before the occ forward (or passing a frozen-encoder copy).
- Chamfer SDF↔Occ at λ=0.1 (81.88) is **worse** than at λ=1.0 (15.17) — a small weight appears to destabilise SDF rather than softening the constraint; 2/413 meshes failed to form. Do not treat SDF↔Occ chamfer as a "smaller-is-safer" knob.
- λ=1.0 both-cons with the legacy BCE SDF-Occ loss (77.27) is an outlier from the pre-commit-`8e8f9ed` BCE implementation and should not be compared with newer chamfer/margin runs.

Configs: `chairs_both_dcgan`, `chairs_both_dcgan_cons500{,_wt0.5,_xonly,_wt0.5_xonly,_occcons500_wt{1.0,0.1},_occmargin500_wt1.0,_occmargindetach500_wt1.0}`, `chairs_both_dcgan_occcons100to500_then_cons500_wt1.0`.

## Code notes (2026-04-15)
- `engines/engine_ae.py` now dispatches on `decoder.sdf_occ_consistency_type` (`chamfer` | `margin`). Margin loss is `sdf_occ_margin_consistency` — hinge-on-sign with soft tanh target (sharpness ~20), boundary-biased multinomial voxel sampling. Controlled by `sdf_occ_margin{,_n_samples,_sharpness,_detach_sdf}`.
- `decoder.sdf_occ_consistency_end_epoch` added (exclusive upper bound on the activation window) to support non-overlapping schedules like Exp 3.
- Model `forward()` in both `pointnet_ae.py` and `autoencoder.py` now takes an `active` kwarg (set of `{'sdf','pc','occ'}`); inactive decoders are skipped entirely (no forward, no activations). The engine passes `active` at every call site. Used to build the occ-only baseline without OOM. `active=None` (default) preserves prior behaviour — running all decoders — so `infer.py` and other callers are unaffected.

## Monitoring
```bash
tensorboard --logdir output/ae/
```
Scalars: `loss`, `lr`, `loss_vol`, `loss_near`, `loss_eikonal`, `loss_surface`, `loss_chamfer`, `loss_occ`, `loss_consistency`.
