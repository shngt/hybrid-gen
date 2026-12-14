# VecSetX — Joint SDF + Point Cloud Latent Study

## Goal
Joint SDF + PC decoder training on a shared latent for ShapeNet chairs.
Ablations: decoder combos (SDF/PC/both/+occ), input (xyz vs surfel), consistency loss, architectures (PointNet/DeepSDF, VecSet transformer).

## Environment
```bash
conda activate vecset && cd vecset   # Python 3.11, PyTorch 2.6+cu124, SDPA
pip install -e .                     # editable install (needed once)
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
| `eval/diagnose_sdf_failures.py` | Per-shape SDF diagnosis: neg_frac, bbox_diag, CD across runs |
| `models/rectified_flow.py` | Rectified flow for latent generation |
| `train_flow.py` / `sample_flow.py` / `cache_latents.py` | Flow pipeline |

## Training
```bash
python train.py configs/<config>.yaml [key=value overrides]
# e.g. python train.py configs/pointnet_both_surfel.yaml decoder.lambda_pc=2.0
```
Configs: `pointnet_{sdf,pc,both_surfel,both_surfel_crosscons_ramp}.yaml`, `vecset_{both_xattn_pc,patch_{sdf,pc,both}}.yaml`.

## Monitoring
```bash
tensorboard --logdir output/ae/
```
Scalars: `loss`, `lr`, `loss_vol`, `loss_near`, `loss_eikonal`, `loss_surface`, `loss_chamfer`, `loss_occ`, `loss_consistency`, `val/pred_neg_frac`, `val/loss_vol`.

## Evaluation
- **Use DCGAN occ decoder results only** — `chairs_both_film` (FiLM) results are superseded. Canonical "SDF + PC + occ" baseline is `chairs_both_dcgan` (`output/ae/chairs_both_dcgan/`).

## Top-line results (ShapeNet chairs val, 413 shapes, CD ×10³, MC 256³)
- **Best SDF non-manifold**: cross cons λ=0.5 with λ_n=0.1 → SDF mean **8.10**, med 3.49, std 17.78.
- **Best SDF overall**: `manifold_purehinge75_cross100_wt0.5` (simple-manifold) → SDF mean **7.71**.
- **Best PC**: cross cons λ=1.0 → PC mean **2.85**.
- **No-cons baseline** (`chairs_both_dcgan`): SDF mean 17.27, PC mean 2.89.
- **All simultaneous SDF↔Occ variants (chamfer/margin/deadzone/monotonic) cause mesh contraction** (bbox_diag −10 to −12%).

## Detailed results — see notes
| Topic | File |
|-------|------|
| **Everything, consolidated** (protocol, headline table, all ablations, confounds + retractions) | `vecset/notes/results_consolidated.md` |
| **SDF+PC thread** (active, no-occ: baselines, cross-cons, multi-head, generation, agreement) | `vecset/notes/results_sdf_pc.md` |
| Cross-cons + simultaneous SDF↔Occ (full PC/SDF tables, occ-as-SDF runs) | `vecset/notes/results_consistency.md` |
| Manifold-shape consistency (simple vs flow) + logit-target hinge investigation | `vecset/notes/results_manifold.md` |
| Pairwise monotonic SDF↔Occ (per-shape diagnostic vs seeds) | `vecset/notes/results_monotonic.md` |
| Prob-vs-logit hinge double-saturation root cause | `vecset/notes/sdf_occ_hinge_investigation.md` |
| Gradient conflict analysis | `vecset/notes/gradient_conflict_analysis.md` |

## Code notes
- `engines/engine_ae.py` dispatches on `decoder.sdf_occ_consistency_type`: `chamfer` (surface-face Chamfer+normal), `margin` (hinge-on-sign), `deadzone` (margin with dead zone near boundary), `l2` (direct L2 between two SDF outputs — requires `occ_loss_type: sdf_l1/sdf_l2`), `monotonic` (pairwise ranking hinge on sign(Δs)·Δℓ). Margin/deadzone controlled by `sdf_occ_margin{,_n_samples,_sharpness,_detach_sdf}`. Monotonic controlled by `sdf_occ_pairwise_{n_pairs, margin, drop_eps_ds, frac_inside, use_gt_sdf, detach_sdf, softsign_sharpness, target_space}`; `target_space ∈ {logit (default), prob}` swaps between raw-logit and sigmoid-space inputs.
- **Deadzone target space:** `sdf_occ_deadzone_target_space ∈ {prob, logit}` (default `logit`); `sdf_occ_deadzone_logit_scale` (default 5.0) scales the linear region. Logit target avoids the σ·sech² double saturation diagnosed in the prob variant.
- `decoder.sdf_occ_consistency_end_epoch` (exclusive upper bound) supports non-overlapping schedules.
- `occ_loss_type: sdf_l1 | sdf_l2` reinterprets the DCGAN occ decoder output as a dense SDF, supervised on `sdf_grid_64`. Used in `occsdfl1`/`occsdfl2` runs.
- Model `forward()` in both `pointnet_ae.py` and `autoencoder.py` takes an `active` kwarg (set of `{'sdf','pc','occ'}`); inactive decoders are skipped. `active=None` preserves prior behaviour.
- **Manifold-shape consistency** (`use_manifold_consistency: true`): runs the same cross-cons + SDF↔Occ losses on synthetic latents (interp+noise via `build_manifold_latents`, or flow-sampled via `flow_manifold_ckpt`). Gating decoupled from train-shape cons — `do_cross`/`do_sdf_occ` key off active-set + epoch window, so train-shape weights can be 0 with manifold-side still on. `manifold_sdf_occ_weight` (defaults to `sdf_occ_consistency_weight`) sets the manifold-side hinge weight independently.
- **Slim DCGAN occ decoder** (`occ_decoder_type: dcgan_slim`): low-rank bottleneck FC (`voxel_bottleneck_channels`, default 4) decoupled from conv-stack width (`voxel_base_channels`). With latent=256, C_bot=4, C=32 the decoder is ~270k params (5× smaller than DCGAN base=64) — used in `chairs_both_dcgan_slim*`.
- **Val loop now consumes `cat(vol, near)` like train** (`utils/shapenet.py`). Logs `val/loss_vol` and `val/pred_neg_frac`. `pred_neg_frac` (fraction of val SDF queries < 0) is a single robust scalar that catches "all-positive SDF" collapses missed by `loss_near`/`loss_near_p99`/`sdf_sign_err`/`loss_vol`.
- **Multi-head PC decoder** (`decoder.pc_head_sizes: [n0, n1, ...]`, arXiv 2505.19057): M parallel FC heads on the shared latent, final cloud = concat; null = single-head (old checkpoints load unchanged). Loss = mean over heads of surfel/Chamfer vs full GT (`multihead_pc_loss` in `engine_ae.py`); cross-cons and eval consume the concat. Compare runs via `val/loss_chamfer_concat`, NOT `val/loss_chamfer` (per-head avg). Setup + runs: `vecset/notes/results_multihead_pc.md`.
