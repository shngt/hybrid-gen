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

Two consistency losses: cross-decoder (SDF↔PC) + SDF–Occ, both activate at epoch 500.

### Point cloud decoder (direct)
| Config | Epochs | CD Mean | CD Med | CD Std |
|--------|--------|---------|--------|--------|
| SDF + PC + occ (DCGAN) | 1000 | 2.89 | **2.05** | 2.89 |
| SDF + PC + occ (DCGAN) + both cons λ=0.5 | 950 | 2.94 | 2.14 | 2.99 |
| Crosscons step | 1000 | 2.96 | 2.19 | 3.32 |
| SDF + PC + occ (DCGAN) + both cons λ=1.0 | 950 | 2.98 | 2.22 | 3.36 |

### SDF decoder (marching cubes 256³)
| Config | Epochs | CD Mean | CD Med | CD Std |
|--------|--------|---------|--------|--------|
| Crosscons step | 1000 | **10.11** | 3.70 | 24.10 |
| SDF + PC + occ (DCGAN) + both cons λ=0.5 | 950 | 14.02 | 3.80 | 31.35 |
| SDF + PC + occ (DCGAN) | 1000 | 17.27 | **3.47** | 40.89 |
| SDF + PC + occ (DCGAN) + both cons λ=1.0 | 950 | 77.27 | 29.68 | 101.50 |

Note: λ=1.0 consistency destroys SDF quality; λ=0.5 is a better trade-off.
Configs: `chairs_both_dcgan`, `chairs_both_dcgan_cons500{,_wt0.5}`.

## Monitoring
```bash
tensorboard --logdir output/ae/
```
Scalars: `loss`, `lr`, `loss_vol`, `loss_near`, `loss_eikonal`, `loss_surface`, `loss_chamfer`, `loss_occ`, `loss_consistency`.
