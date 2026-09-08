# VecSet Autoencoder

A 3D shape autoencoder that encodes surface point clouds into compact latent vector sets and decodes arbitrary query points to reconstruct 3D shapes. Supports three training modes:

- **SDF** — predicts a signed distance function; reconstruct via marching cubes
- **PC** — predicts a displacement field; reconstruct as a point cloud
- **Joint** — trains both decoders together with a consistency loss

---

## Data format

Each `.npz` file contains:

| Key | Description |
|---|---|
| `vol_points` / `vol_sdf` | Volumetric SDF samples |
| `near_points` / `near_sdf` | Near-surface SDF samples |
| `surface_points` | Surface point cloud (used as model input) |
| `vol_closest_pt` / `near_closest_pt` | Closest surface points (required for PC and Joint modes) |

The dataset is discovered with `glob` (recursive `**/*.npz`), sorted alphabetically. The last 10% of files are held out as the validation split.

---

## Model variants

Factory functions in `models/autoencoder.py` follow the pattern:

```
{query_type}_vec{M}x{latent_dim}_dim{dim}_depth{depth}_{bottleneck}_{decoder}
```

| Field | Options |
|---|---|
| `query_type` | `learnable` (fixed learned queries) or `point` (FPS-subsampled) |
| `M` | Number of latent vectors — always `1024` |
| `latent_dim` | Bottleneck dimension — `16` or `32` |
| `dim` | Transformer hidden dim — always `1024` |
| `_nb` suffix | Uses `NormalizedBottleneck` |
| Decoder suffix | *(none)* = SDF only, `_pc` = PC only, `_joint` = SDF + PC |

**SDF models**
```
learnable_vec1024x16_dim1024_depth24_nb
learnable_vec1024x32_dim1024_depth24_nb
point_vec1024x16_dim1024_depth24_nb
point_vec1024x32_dim1024_depth24_nb
```

**PC models**
```
learnable_vec1024x16_dim1024_depth24_nb_pc
learnable_vec1024x32_dim1024_depth24_nb_pc
point_vec1024x16_dim1024_depth24_nb_pc
point_vec1024x32_dim1024_depth24_nb_pc
```

**Joint models**
```
learnable_vec1024x16_dim1024_depth24_nb_joint
learnable_vec1024x32_dim1024_depth24_nb_joint
point_vec1024x16_dim1024_depth24_nb_joint
point_vec1024x32_dim1024_depth24_nb_joint
```

---

## Training

Checkpoints are saved every 5 epochs to `output_dir/checkpoint-{epoch}.pth`.

### SDF mode

Learns to predict signed distance values. Loss: `L1_vol + 10·L1_near + L1_surface`.

```bash
torchrun main_ae.py \
    --model learnable_vec1024x16_dim1024_depth24_nb \
    --mode sdf \
    --data_path /path/to/data/ \
    --output_dir output/sdf \
    --log_dir output/sdf \
    --point_cloud_size 8192 \
    --batch_size 32 \
    --epochs 200 \
    --warmup_epochs 10 \
    --blr 1e-3 \
    --num_workers 24
```

### PC mode

Learns a displacement field: for each query point, predicts its closest surface point as `query + displacement`. Loss: `MSE(query + displacement, closest_surface_point)`. Requires `vol_closest_pt` / `near_closest_pt` in the `.npz` files.

```bash
torchrun main_ae.py \
    --model learnable_vec1024x16_dim1024_depth24_nb_pc \
    --mode pc \
    --data_path /path/to/data/ \
    --output_dir output/pc \
    --log_dir output/pc \
    --point_cloud_size 8192 \
    --batch_size 32 \
    --epochs 200 \
    --warmup_epochs 10 \
    --blr 1e-3 \
    --num_workers 24
```

### Joint mode

Trains both decoders simultaneously with a consistency loss that encourages predicted surface points (from the PC head) to lie on the SDF zero level set. Gradients flow through both decoders with no detach (multitask coupling).

Loss: `L1_vol + 10·L1_near + L1_surface + w_pc·MSE_pc + w_consistency·|SDF(predicted_pts)|`

```bash
torchrun main_ae.py \
    --model learnable_vec1024x16_dim1024_depth24_nb_joint \
    --mode joint \
    --pc_weight 1.0 \
    --consistency_weight 1.0 \
    --data_path /path/to/data/ \
    --output_dir output/joint \
    --log_dir output/joint \
    --point_cloud_size 8192 \
    --batch_size 32 \
    --epochs 200 \
    --warmup_epochs 10 \
    --blr 1e-3 \
    --num_workers 24
```

### Common training flags

| Flag | Default | Description |
|---|---|---|
| `--batch_size` | 64 | Per-GPU batch size |
| `--accum_iter` | 1 | Gradient accumulation steps |
| `--epochs` | 800 | Total training epochs |
| `--warmup_epochs` | 40 | LR warmup epochs |
| `--blr` | 1e-4 | Base LR (scaled by batch size: `lr = blr × batch / 256`) |
| `--eval_freq` | 5 | Validate every N epochs |
| `--point_cloud_size` | 8192 | Input surface point cloud size |
| `--resume` | None | Resume from a checkpoint path |

---

## Inference

### SDF model → mesh

Encodes a mesh's point cloud into a latent, queries a uniform grid, and runs marching cubes to produce a reconstructed mesh.

```bash
python infer.py \
    --model learnable_vec1024x16_dim1024_depth24_nb \
    --pth output/sdf/checkpoint-199.pth \
    --input /path/to/input.obj \
    --output /path/to/output.obj \
    --resolution 128 \
    --pc_size 8192
```

### PC model → point cloud

Encodes a mesh's point cloud into a latent, queries random points from the unit cube, and applies predicted displacements to get the reconstructed surface. Optionally saves a `.ply`.

```bash
python infer_pc.py \
    --model learnable_vec1024x16_dim1024_depth24_nb_pc \
    --pth output/pc/checkpoint-199.pth \
    --input /path/to/input.obj \
    --output /path/to/output.ply \
    --n_queries 100000 \
    --filter_radius 1.1 \
    --pc_size 8192
```

| Flag | Default | Description |
|---|---|---|
| `--n_queries` | 100000 | Random cube points to query |
| `--n_gt` | 100000 | GT surface samples for Chamfer |
| `--filter_radius` | 1.1 | Drop predicted points with L2 norm above this (`0` = off) |

---

## Evaluation

`eval.py` runs a pretrained model over the entire val split and reports Chamfer distance statistics. GT surface points come directly from the `.npz` files (no augmentation).

### SDF model

Marching cubes → sample 50k points from mesh → Chamfer vs 50k GT surface points.

```bash
python eval.py \
    --model learnable_vec1024x16_dim1024_depth24_nb \
    --pth output/sdf/checkpoint-199.pth \
    --mode sdf \
    --data_path /path/to/data/ \
    --resolution 128 \
    --n_samples 50000
```

### PC model

100k random cube queries → `query + displacement` → filter → subsample to 50k → Chamfer vs 50k GT surface points.

```bash
python eval.py \
    --model learnable_vec1024x16_dim1024_depth24_nb_pc \
    --pth output/pc/checkpoint-199.pth \
    --mode pc \
    --data_path /path/to/data/ \
    --n_queries 100000 \
    --filter_radius 1.1 \
    --n_samples 50000
```

### Common eval flags

| Flag | Default | Description |
|---|---|---|
| `--split` | `val` | Evaluate on `train` or `val` split |
| `--n_shapes` | None | Limit to first N shapes (useful for quick checks) |
| `--n_samples` | 50000 | Points sampled from reconstruction and GT for Chamfer |
| `--pc_size` | 8192 | Input surface point cloud size |

**Example output:**
```
Shapes evaluated : 423
Chamfer mean     : 0.003142
Chamfer median   : 0.002817
Chamfer std      : 0.001504
```

---

## Architecture overview

```
Surface PC (B×N×3)
      │
  PointEmbed (Fourier + linear)
      │
  Cross-attention → M latent vectors
      │
  Bottleneck (NormalizedBottleneck: LayerNorm + affine)
      │
  Self-attention stack (depth=24)
      │
  ┌───┴────────────────────┐
  │                        │
SDF Decoder            PC Decoder
(cross-attn → scalar)  (cross-attn → 3D vector)
  │                        │
SDF values             query + displacement
  │                        │
Marching cubes         Surface point cloud
```

Bottleneck variants (`models/bottleneck.py`): `Bottleneck` (identity), `KLBottleneck` (VAE), `NormalizedBottleneck` (LaGeM-style, used by all `_nb` models).

Attention uses `flash_attn_kvpacked_func` (bfloat16). Note: second-order gradients through flash attention are not supported, so eikonal regularization is excluded.
