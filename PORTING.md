# VecSetX — Porting Guide (2026-04-03)

This document captures the full project state so work can continue on a new machine.

## 1. Environment Setup

```bash
conda activate vecset   # Python 3.11, PyTorch 2.6+cu124
cd VecSetX/vecset       # All commands assume this working directory
```

Dependencies: `torch`, `torchvision`, `numpy`, `trimesh`, `scikit-image`, `omegaconf`, `tensorboard`, `tqdm`

## 2. Data

- **Preprocessed NPZ files**: `../data/shapenet_npz/03001627/<model_id>.npz`
  - Keys: `vol_points`, `vol_sdf`, `near_points`, `near_sdf`, `surface_points`, `surface_normals`, `occ_grid_64`, `occ_grid_128`
  - Occ grids are embedded inside each NPZ file (all 4134 shapes). The standalone `occ_grids/` folder (168 .npy files) is unused leftover — skip it.
  - **Important**: Existing occ grids were computed using a KD-tree approximation (nearest vol_point). To recompute with exact mesh-based SDF, run `--patch_occ` (see §9).
- **CSVs**: `../data/shapenet_npz/shapenet_train.csv`, `shapenet_val.csv`
- **Important**: Update `data.folder` in configs or pass as override to match the new machine's path

## 3. Git State — Uncommitted Changes

The repo has significant uncommitted work. **All code changes are in the working tree, not committed.** Key modified files:

| File | What changed |
|------|-------------|
| `engines/engine_ae.py` | Added `decoder_mode='occ'` support, occupancy loss (BCEWithLogitsLoss), cross-decoder consistency with ramp schedule |
| `models/pointnet_ae.py` | Added `OccupancyDecoder3D` (3D transposed conv), integrated into PointNet AE |
| `evaluate_mesh.py` | **Critical bug fix**: removed double-batching of latent (old code did `latent.unsqueeze(0)` on already-batched `[1,D]`). Now uses `model_builder.py` helpers. Added legacy arch name remapping. |
| `utils/model_builder.py` | New file: unified model builder, checkpoint loader with `voxel_decoder→occ_decoder` key remapping, `strict=False` loading, architecture-agnostic encode/decode helpers |
| `utils/shapenet.py` | Added retry wrapper (3 attempts with 0.5s sleep) around NPZ loading to handle transient NAS I/O errors |
| `train.py` | Added occ grid support (passes `occ_resolution` to dataset) |
| `configs/base.yaml` | Added occ-related defaults (`voxel_resolution`, `voxel_base_channels`, `lambda_occ`) |
| `models/rectified_flow.py` | Minor updates for flow training |
| `train_flow.py`, `sample_flow.py`, `cache_latents.py` | Flow model training/sampling updates |

### Untracked new files (important ones):

| File | Purpose |
|------|---------|
| `configs/pointnet_occ_surfel.yaml` | Occ-only decoder, base_ch=64, surfel input |
| `configs/pointnet_sdf_occ_surfel.yaml` | SDF + occ decoders, base_ch=64 |
| `configs/pointnet_pc_occ_surfel.yaml` | PC + occ decoders, base_ch=64 |
| `configs/pointnet_sdf_pc_occ_surfel.yaml` | All three decoders (SDF+PC+occ) |
| `configs/pointnet_sdf_pc_occ_surfel_crosscons.yaml` | All three + cross-consistency ramp |
| `configs/pointnet_both_surfel_crosscons_ramp.yaml` | SDF+PC surfel with consistency ramp (best model so far) |
| `configs/pointnet_both_surfel_crosscons_unified.yaml` | SDF+PC surfel with consistency from epoch 0 |
| `configs/pointnet_both_surfel_voxel.yaml` | SDF+PC surfel + old voxel decoder (base_ch=256, overfitted) |
| `utils/model_builder.py` | Unified model builder (described above) |
| `analyze_per_shape.py` | Per-shape Chamfer analysis, outputs CSV |
| `analyze_hardness.py` | Geometric feature extraction + correlation analysis |
| `precompute_occ_grids.py` | Script that generated occ_grid_64 and occ_grid_128 in NPZ files |
| `eval_consistency.py` | Cross-decoder consistency evaluation |
| `eval_cross_consistency.py` | Cross-model consistency evaluation |
| `reeval_all.sh` / `reeval_remaining.sh` | Batch re-evaluation scripts |

## 4. Completed Trainings (all converged)

All use PointNet encoder with 256-dim latent unless noted.

| Model | Epochs | Decoder | Surfel | Consistency | Best Ckpt |
|-------|--------|---------|--------|-------------|-----------|
| `pointnet_sdf` | 500 | SDF only | no | no | checkpoint-499.pth |
| `pointnet_sdf_1k` | 500 | SDF only | no | no | checkpoint-499.pth |
| `pointnet_pc` | 500 | PC only | no | no | checkpoint-499.pth |
| `pointnet_pc_1k` | 501 | PC only | no | no | checkpoint-499.pth |
| `pointnet_both` | 1000 | SDF+PC | no | no | checkpoint-999.pth |
| `pointnet_both_surfel_1k_fresh` | IN PROGRESS | SDF+PC | yes | no | — (training from scratch, 1000ep) |
| `pointnet_both_surfel_crosscons_ramp` | 1000 | SDF+PC | yes | ramp (start=300, ramp=700) | checkpoint-999.pth |
| `pointnet_both_surfel_crosscons_unified` | 1000 | SDF+PC | yes | from epoch 0 | checkpoint-999.pth |
| `pointnet_both_surfel_then_crosscons` | 500 | SDF+PC | yes | after pretrain | checkpoint-499.pth |
| `pointnet_both_surfel_then_crosscons_lc1` | 500 | SDF+PC | yes | after pretrain, λ=1 | checkpoint-499.pth |
| `pointnet_both_surfel_voxel` | 1000 | SDF+PC+occ(256ch) | yes | no | checkpoint-999.pth |
| `vecset_both_xattn_pc` | 729 | SDF+PC (VecSet) | no | no | checkpoint-499.pth |
| `vecset_both_xattn_pc_2k` | 324 | SDF+PC (VecSet, 2k pts) | no | no | various |

## 5. Evaluation Results (corrected, r128)

SDF evaluation via marching cubes at 128³, Chamfer L2² × 10³:

| Model | SDF Mean CD | SDF Median CD | PC Mean CD |
|-------|-------------|---------------|------------|
| pointnet_both | 17.60 | 3.59 | 2.90 |
| pointnet_both_surfel_1k | 21.05 | 3.61 | 2.98 |
| pointnet_both_surfel_crosscons_ramp | 13.10 | 4.17 | 2.93 |
| pointnet_both_surfel_crosscons_unified | **11.71** | 3.87 | 2.98 |
| pointnet_both_surfel | 10.90 | 3.75 | — |
| pointnet_both_surfel_then_crosscons | 20.43 | 3.41 | 3.00 |
| pointnet_both_surfel_then_crosscons_lc1 | 93.03 | 38.40 | 3.04 |
| pointnet_both_surfel_voxel | 18.25 | 3.59 | 2.96 |
| pointnet_sdf_1k | 46.11 | 4.69 | — |
| vecset_both_xattn_pc | 55.09 | 44.32 | — |
| pointnet_pc | — | — | 3.16 |
| pointnet_pc_1k | — | — | 3.07 |

**Key insight**: ~28% of shapes have catastrophic SDF failures (CD > 20) due to DeepSDF decoder limitations on thin features/complex topology. Mean CD is dominated by these failures. Median CD is a better quality indicator for non-degenerate shapes.

## 6. In-Progress Trainings

### vecset_both_xattn_pc_noaug — RUNNING (epoch 12 of 500)
- VecSet architecture (50.7M params) retrained without augmentation
- Previous VecSet run (with augment=true) had terrible SDF eval (mean CD=55); hypothesis is augmentation hurts VecSet
- Val chamfer improving well: 0.60 → 0.15 by epoch 11
- **Command to resume if killed**: `python train.py configs/vecset_both_xattn_pc.yaml output_dir=output/ae/vecset_both_xattn_pc_noaug log_dir=output/ae/vecset_both_xattn_pc_noaug data.folder=<DATA_PATH> resume=output/ae/vecset_both_xattn_pc_noaug/checkpoint-10.pth`

### pointnet_occ_surfel — NOT STARTED (needs GPU)
- Occ-only decoder with base_ch=64 (~1.3M occ decoder params, 17M total)
- Previous attempt with base_ch=256 (7M occ params) overfitted badly (train/val ratio 6.6x)
- **Command**: `python train.py configs/pointnet_occ_surfel.yaml`

### pointnet_sdf_occ_surfel — NOT STARTED (needs GPU)
- SDF + occ decoders, base_ch=64
- **Command**: `python train.py configs/pointnet_sdf_occ_surfel.yaml`

### Not yet created / not yet launched:
- `pointnet_pc_occ_surfel` — PC + occ (config exists)
- `pointnet_sdf_pc_occ_surfel` — all three (config exists)
- `pointnet_sdf_pc_occ_surfel_crosscons` — all three + consistency ramp (config exists)
- 128³ occ trainings (data precomputed, no configs yet — just change `voxel_resolution: 128` but will need smaller batch size due to memory)

## 7. Known Issues & Gotchas

1. **evaluate_mesh.py double-batching bug (FIXED)**: Old code had `latent.unsqueeze(0)` on already-batched `[1,D]` tensors. All `eval_mesh_r128_val.json` files now contain corrected numbers. The `per_shape_chamfer.csv` from `analyze_per_shape.py` was always correct.

2. **Legacy arch name**: `pointnet_both` checkpoint saved `model.arch: pointnet_deepsdf_256`, but the model registry only knows `pointnet_deepsdf`. `evaluate_mesh.py` has a remapping for this. The model_builder doesn't need it since configs specify the correct name.

3. **voxel_decoder → occ_decoder rename**: `pointnet_both_surfel_voxel` checkpoint uses old key names. `model_builder.py:load_checkpoint()` handles this remapping automatically. Uses `strict=False`.

4. **NAS transient I/O errors**: `utils/shapenet.py` has a retry wrapper (3 attempts) around NPZ loading. Both occ trainings crashed on EOFError before this fix was added.

5. **Occ decoder capacity**: base_ch=256 (7M params) memorizes 64³ grids and overfits. Use base_ch=64 (~1.3M params). All current occ configs already use 64.

6. **VecSet augmentation**: The original VecSet run used `augment: true` (default in base.yaml) which appears to hurt VecSet performance badly. The noaug retraining sets `augment: false`. The `configs/vecset_both_xattn_pc.yaml` was updated to set `augment: false`.

7. **Data path**: Configs hardcode `data.folder: /mnt/LIVELAB_NAS/...`. Override with `data.folder=<new_path>` when running on a different machine.

## 8. Evaluation Commands

```bash
# SDF evaluation (marching cubes)
python evaluate_mesh.py output/ae/<model>/config.yaml \
    data.folder=<DATA_PATH> \
    resume=output/ae/<model>/checkpoint-999.pth \
    --resolution 128 --n_points 8192 --split val

# Per-shape analysis
python analyze_per_shape.py   # outputs per_shape_chamfer.csv

# Geometric hardness analysis
python analyze_hardness.py    # outputs analysis/ with plots and LaTeX
```

## 9. Data Repatching (recommended before training occ models)

The existing occ grids in the NPZ files were computed with a KD-tree nearest-neighbor approximation. To recompute with exact mesh-based signed distance:

```bash
python preprocess_shapenet.py \
    --shapenet_root /path/to/ShapeNetCore \
    --output_dir /path/to/shapenet_npz \
    --category 03001627 \
    --patch_occ \
    --occ_resolutions 64 128 \
    --num_workers 8
```

This loads each original mesh, makes it watertight, normalizes, queries `pcu.signed_distance_to_mesh` on regular grids, and overwrites the `occ_grid_64`/`occ_grid_128` keys in each NPZ.

## 10. Training Commands (for new machine)

```bash
DATA=/path/to/shapenet_npz

# Occ-only (base_ch=64)
python train.py configs/pointnet_occ_surfel.yaml data.folder=$DATA

# SDF + occ
python train.py configs/pointnet_sdf_occ_surfel.yaml data.folder=$DATA

# PC + occ
python train.py configs/pointnet_pc_occ_surfel.yaml data.folder=$DATA

# All three (SDF + PC + occ)
python train.py configs/pointnet_sdf_pc_occ_surfel.yaml data.folder=$DATA

# All three + cross-consistency ramp
python train.py configs/pointnet_sdf_pc_occ_surfel_crosscons.yaml data.folder=$DATA

# VecSet noaug (resume from checkpoint)
python train.py configs/vecset_both_xattn_pc.yaml \
    output_dir=output/ae/vecset_both_xattn_pc_noaug \
    log_dir=output/ae/vecset_both_xattn_pc_noaug \
    data.folder=$DATA \
    resume=output/ae/vecset_both_xattn_pc_noaug/checkpoint-10.pth
```

## 11. Research Questions Still Open

1. **Does the occ decoder (base_ch=64) add complementary signal?** — The old base_ch=256 overfitted. Need to train and evaluate with reduced capacity.
2. **Does VecSet benefit from joint training?** — The noaug retraining is in progress; previous run with augmentation was inconclusive (terrible SDF eval).
3. **Why do surfel models have more catastrophic failures?** — Surfel (6D input) converges to same val loss but has 76 vs 64 catastrophic shapes. Hypothesis: normals add optimization difficulty for thin/ambiguous geometry.
4. **Can 128³ occ grids help?** — Data is precomputed. Need to train with `voxel_resolution: 128`, likely with batch_size=8-16 due to memory (128³ activations ~256MB/sample at 32ch).
5. **Cross-consistency reduces catastrophic failures** — `crosscons_unified` cuts CD>50 shapes from 55 to 12, but slightly hurts median. Is this a worthwhile tradeoff?

## 12. File Transfer Checklist

To port to the new machine, copy:
- [ ] `VecSetX/vecset/` — entire code directory (includes uncommitted changes)
- [ ] `VecSetX/data/shapenet_npz/` — preprocessed data with occ grids
- [ ] `VecSetX/vecset/output/ae/` — trained model checkpoints and eval results
- [ ] This `PORTING.md` file

Optionally skip large checkpoint directories for models you don't need. The essential ones:
- `pointnet_both/checkpoint-999.pth` (baseline joint model)
- `pointnet_both_surfel_crosscons_ramp/checkpoint-999.pth` (best mean CD)
- `pointnet_both_surfel_crosscons_unified/checkpoint-999.pth` (fewest catastrophic failures)
- `pointnet_sdf_1k/checkpoint-499.pth` (SDF-only baseline)
- `pointnet_pc_1k/checkpoint-499.pth` (PC-only baseline)
- `vecset_both_xattn_pc_noaug/checkpoint-10.pth` (for resuming VecSet)
