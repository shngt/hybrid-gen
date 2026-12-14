# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

VecSet is a 3D shape autoencoder that learns compact latent representations of 3D objects from point clouds. It encodes surface point clouds into a set of latent vectors, then decodes arbitrary query points to SDF (signed distance function) values for mesh reconstruction via marching cubes.

## Commands

**Training:**
```bash
# Single GPU
python main_ae.py --model learnable_vec1024x16_dim1024_depth24_nb --data_path /path/to/data --output_dir ./output/

# Multi-GPU (torchrun)
torchrun --nproc_per_node=8 main_ae.py --model learnable_vec1024x16_dim1024_depth24_nb --data_path /path/to/data --output_dir ./output/
```

**Inference (reconstruct a mesh from a point cloud):**
```bash
python infer.py --model point_vec1024x32_dim1024_depth24_nb \
    --pth output/ae/checkpoint-140.pth \
    --input /path/to/mesh.obj \
    --output /path/to/output.obj \
    --resolution 128
```

## Architecture

The model pipeline has three stages exposed via `encode` / `learn` / `decode` methods on `VecSetAutoEncoder`:

1. **Encode** (`models/autoencoder.py`): A surface point cloud (B×N×3) is embedded with `PointEmbed` (Fourier positional encoding → linear projection), then cross-attended into a set of M latent vectors. Two query types exist: `'point'` (FPS-subsampled point queries) and `'learnable'` (fixed learned embeddings). The output passes through a bottleneck.

2. **Learn** (`models/autoencoder.py`): The bottleneck output is processed by a stack of self-attention transformer layers (depth=24 by default).

3. **Decode**: Query points (SDF query positions) are embedded and cross-attended against the latent set to produce scalar SDF values.

**Bottleneck variants** (`models/bottleneck.py`):
- `Bottleneck`: identity (no compression)
- `KLBottleneck`: VAE-style with KL loss
- `NormalizedBottleneck`: Layer-norm + affine scaling (from LaGeM paper) — used by all `_nb` model variants

**Attention** (`models/utils.py`): Uses `flash_attn_kvpacked_func` from `flash-attn`. Inputs are cast to bfloat16 for the kernel. Cross-attention and self-attention both go through `PreNorm` (pre-LayerNorm wrapper).

## Dataset

`utils/objaverse.py` loads preprocessed `.npz` files from Objaverse. Each file contains:
- `vol_points` / `vol_sdf`: volumetric SDF samples
- `near_points` / `near_sdf`: near-surface SDF samples
- `surface_points`: surface point cloud

Split CSVs (`utils/objaverse_train.csv`, `utils/objaverse_val.csv`) map to `(folder, uid, category)`. Default dataset path is `/ibex/project/c2281/objaverse`.

Training applies random rotation augmentation (full SO(3) via Euler angles) and random axis sign flips.

## Training loss

Defined in `engines/engine_ae.py`. Four components combined as:
```
loss = loss_vol + 10*loss_near + 0.001*loss_eikonal + 1*loss_surface
```
- `loss_vol`: L1 on volumetric SDF predictions (indices `[:1024]`)
- `loss_near`: L1 on near-surface SDF predictions (indices `[1024:2048]`)
- `loss_eikonal`: Eikonal regularization — penalizes `|∇SDF| ≠ 1` via autograd
- `loss_surface`: SDF magnitude at surface points should be zero

Point counts (1024 vol, 1024 near, surface) are hard-coded in `engine_ae.py:84-87`.

## Model variants

Model factory functions in `models/autoencoder.py` follow the naming pattern `{query_type}_vec{M}x{latent_dim}_dim{dim}_depth{depth}_{bottleneck}`:
- `M`: number of latent vectors (always 1024)
- `latent_dim`: bottleneck dimension (16 or 32)
- `dim`: transformer hidden dim (1024)
- `_nb` suffix: uses `NormalizedBottleneck`

Checkpoints are saved every 5 epochs to `output_dir/checkpoint-{epoch}.pth`.
