# VecSetX — Joint SDF + Point Cloud Latent Study

## Goal
Investigate whether jointly training an SDF decoder and a point cloud decoder on
the same shared latent representation produces a richer latent than either decoder
alone. Three ablations on ShapeNet chairs:
- `sdf`  — SDF decoder only (baseline)
- `pc`   — Point cloud (Chamfer) decoder only
- `both` — Both decoders, joint loss, shared encoder/latent

## Environment
```bash
conda activate vecset   # Python 3.11, PyTorch 2.6+cu124, SDPA (not flash-attn)
cd VecSetX/vecset
```

## Data
- **Raw meshes**: `../data/ShapeNetCore/03001627/` (6,778 chair models)
- **Preprocessed .npz**: `../data/shapenet_npz/03001627/<model_id>.npz`
  - `vol_points` (250k×3), `vol_sdf` (250k)
  - `near_points` (250k×3), `near_sdf` (250k)
  - `surface_points` (125k×3)
- **CSVs**: `../data/shapenet_npz/shapenet_train.csv`, `shapenet_val.csv`

### Re-running preprocessing (if needed)
```bash
cd .. && python preprocess_shapenet.py \
    --shapenet_root data/ShapeNetCore \
    --output_dir data/shapenet_npz \
    --category 03001627 --num_workers 8
```

## Architecture
```
surface_points [B, 8192, 3]  (encoder input)
    └─ PointEmbed → cross-attention
         └─ NormalizedBottleneck (1024 latents × 16D)
              └─ 24× Transformer self-attention blocks
                   ├─ SDF Decoder:  cross-attn on query points → SDF values [B, Q]
                   └─ PC Decoder:   global avg pool → FC(1024→2048→8192×3) → [B, 8192, 3]

Training loss:
  sdf  mode: L1_vol + 10×L1_near + 0.001×eikonal + L1_surface
  pc   mode: Chamfer(pred_pc, gt_pc)         [subsampled to 2048 pts/side]
  both mode: sdf_loss + lambda_pc × chamfer_loss
```

## Key files
| File | Role |
|------|------|
| `models/autoencoder.py` | `VecSetAutoEncoder`, `PointCloudDecoder` |
| `models/utils.py` | Attention (SDPA), PointEmbed, FeedForward |
| `models/bottleneck.py` | NormalizedBottleneck, KLBottleneck |
| `engines/engine_ae.py` | Training loop, SDF+Chamfer losses, decoder_mode branching |
| `utils/shapenet.py` | Dataset (returns surface+gt_pc for encoder/Chamfer GT) |
| `utils/config.py` | OmegaConf loader → argparse.Namespace |
| `configs/base.yaml` | All default hyperparameters |
| `configs/chairs_*.yaml` | Per-ablation overrides |
| `train.py` | Unified entry point |

## Training
```bash
conda activate vecset && cd VecSetX/vecset

# SDF only (baseline)
python train.py configs/chairs_sdf.yaml

# PC only
python train.py configs/chairs_pc.yaml

# Both (joint)
python train.py configs/chairs_both.yaml

# Override any config key inline
python train.py configs/chairs_both.yaml lambda_pc=2.0 batch_size=16 epochs=100
```

## Monitoring
```bash
tensorboard --logdir output/ae/
```
Logged scalars: `loss`, `lr`, `loss_vol`, `loss_near`, `loss_eikonal`,
`loss_surface` (sdf/both modes), `loss_chamfer` (pc/both modes).
