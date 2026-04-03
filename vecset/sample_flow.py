"""Generate 3D shapes by sampling from a trained rectified flow model.

Usage:
    python sample_flow.py \
        --flow_ckpt output/flow/pointnet_both_surfel/checkpoint-1999.pth \
        --ae_config configs/pointnet_both_surfel.yaml \
        --ae_ckpt output/ae/pointnet_both_surfel/checkpoint-499.pth \
        --n_samples 16 --n_steps 100 --output_dir output/generated/pointnet_flow

Generates meshes via: noise → rectified flow → latent → SDF decoder → marching cubes.
Also generates point clouds via the PC decoder if available.
"""

import argparse
import os

import numpy as np
import torch
import mcubes
from omegaconf import OmegaConf

from models.rectified_flow import RectifiedFlow
from utils.config import load_config
import models as model_registry


def create_grid(resolution=128, bound=1.0):
    """Create a uniform 3D grid for marching cubes."""
    coords = torch.linspace(-bound, bound, resolution)
    xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing='ij')
    grid = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
    return grid, resolution


def extract_mesh(sdf_values, resolution, bound=1.0, level=0.0):
    """Run marching cubes on an SDF grid."""
    sdf_grid = sdf_values.reshape(resolution, resolution, resolution).cpu().numpy()
    # mcubes expects inside < 0, so negate if needed (our SDF: inside < 0)
    vertices, triangles = mcubes.marching_cubes(-sdf_grid, level)
    # Rescale vertices from [0, resolution] to [-bound, bound]
    vertices = vertices / resolution * (2 * bound) - bound
    return vertices, triangles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--flow_ckpt', required=True, help='Flow model checkpoint')
    parser.add_argument('--ae_config', required=True, help='Autoencoder config YAML')
    parser.add_argument('--ae_ckpt', required=True, help='Autoencoder checkpoint')
    parser.add_argument('--n_samples', type=int, default=16)
    parser.add_argument('--n_steps', type=int, default=100, help='ODE integration steps')
    parser.add_argument('--resolution', type=int, default=128, help='Marching cubes grid resolution')
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--use_midpoint', action='store_true', help='Use midpoint ODE solver')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    # ── Load flow model ──────────────────────────────────────────────────────
    flow_ckpt = torch.load(args.flow_ckpt, map_location='cpu', weights_only=False)
    flow_cfg = OmegaConf.create(flow_ckpt['cfg'])

    flow_model = RectifiedFlow(
        latent_dim=flow_cfg.model.latent_dim,
        hidden_dim=flow_cfg.flow.hidden_dim,
        n_layers=flow_cfg.flow.n_layers,
        time_dim=flow_cfg.flow.time_dim,
        dropout=0.0,
    ).to(device)
    flow_model.load_state_dict(flow_ckpt['model'])
    flow_model.eval()
    print(f"Loaded flow model from {args.flow_ckpt} (epoch {flow_ckpt['epoch']})")

    # Load whitening stats if they exist
    stats_path = os.path.join(os.path.dirname(args.flow_ckpt), 'latent_stats.pt')
    latent_stats = None
    if os.path.exists(stats_path):
        latent_stats = torch.load(stats_path, map_location=device, weights_only=False)
        # Move tensors to device
        for k, v in latent_stats.items():
            if isinstance(v, torch.Tensor):
                latent_stats[k] = v.to(device)
        print(f"Loaded latent whitening stats (mode: {latent_stats.get('mode', 'zscore')})")

    # ── Load autoencoder ─────────────────────────────────────────────────────
    ae_cfg = load_config(args.ae_config)
    ae_model = model_registry.__dict__[ae_cfg.model.arch](
        pc_size=ae_cfg.model.point_cloud_size,
        num_pc_points=ae_cfg.decoder.num_pc_points,
        use_checkpoint=False,
        use_normals=ae_cfg.model.use_normals,
        latent_dim=ae_cfg.model.latent_dim,
        enc_dims=list(ae_cfg.model.enc_dims),
        enc_fc_dim=ae_cfg.model.enc_fc_dim,
        sdf_hidden_dim=ae_cfg.model.sdf_hidden_dim,
        n_sdf_layers=ae_cfg.model.n_sdf_layers,
        sdf_dropout=ae_cfg.model.sdf_dropout,
        sdf_skip_layer=ae_cfg.model.sdf_skip_layer,
        pc_hidden_dim=ae_cfg.model.pc_hidden_dim,
    )
    ae_ckpt = torch.load(args.ae_ckpt, map_location='cpu', weights_only=False)
    state = ae_ckpt['model']
    if 'encoder.conv1.weight' in state:
        remap = {}
        for k, v in state.items():
            nk = k
            for i, old_i in enumerate(['1', '2', '3']):
                nk = nk.replace(f'encoder.conv{old_i}.', f'encoder.convs.{i}.')
                nk = nk.replace(f'encoder.bn{old_i}.', f'encoder.bns.{i}.')
            nk = nk.replace('encoder.bn4.', 'encoder.bn_fc.')
            remap[nk] = v
        state = remap
    ae_model.load_state_dict(state)
    ae_model.to(device)
    ae_model.eval()
    print(f"Loaded autoencoder from {args.ae_ckpt}")

    # ── Sample latents from flow ─────────────────────────────────────────────
    print(f"Sampling {args.n_samples} latents with {args.n_steps} ODE steps...")
    if args.use_midpoint:
        latents = flow_model.sample_midpoint(args.n_samples, args.n_steps, device)
    else:
        latents = flow_model.sample(args.n_samples, args.n_steps, device)

    # Inverse whitening transform
    if latent_stats is not None:
        mode = latent_stats.get('mode', 'zscore')
        if mode == 'pca':
            # Inverse PCA: unscale, rotate back, add mean
            scale = latent_stats['singular_values'] / float(latent_stats['n_samples'] - 1) ** 0.5
            latents = (latents * scale.clamp(min=1e-8)) @ latent_stats['components'] + latent_stats['mean']
        else:
            # z-score: latents * std + mean
            latents = latents * latent_stats['std'] + latent_stats['mean']

    # ── Decode to meshes ─────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'meshes'), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'pointclouds'), exist_ok=True)

    grid, res = create_grid(args.resolution)
    grid = grid.to(device)

    with torch.no_grad():
        for i in range(args.n_samples):
            torch.cuda.empty_cache()
            latent = latents[i:i+1]  # [1, D]

            # SDF mesh via marching cubes (chunked to avoid OOM)
            chunk_size = 64**3  # ~260k points per chunk
            sdf_chunks = []
            for ci in range(0, grid.shape[0], chunk_size):
                chunk = grid[ci:ci+chunk_size].unsqueeze(0)
                sdf_chunks.append(ae_model.sdf_decoder(latent, chunk).cpu())
            sdf_vals = torch.cat(sdf_chunks, dim=1)
            verts, faces = extract_mesh(sdf_vals[0], res)

            obj_path = os.path.join(args.output_dir, 'meshes', f'sample_{i:04d}.obj')
            mcubes.export_obj(verts, faces, obj_path)

            # Point cloud from PC decoder (if available)
            has_pc = hasattr(ae_model, 'pc_decoder') and ae_model.pc_decoder is not None
            if has_pc:
                pc_pred = ae_model.pc_decoder(latent)  # [1, N, 3 or 6]
                pc_xyz = pc_pred[0, :, :3].cpu().numpy()
                np.save(os.path.join(args.output_dir, 'pointclouds', f'sample_{i:04d}.npy'), pc_xyz)

            print(f"  [{i+1}/{args.n_samples}] mesh: {verts.shape[0]} verts"
                  + (f", pc: {pc_xyz.shape[0]} pts" if has_pc else ""))

    print(f"Done! Outputs in {args.output_dir}/")


if __name__ == '__main__':
    main()
