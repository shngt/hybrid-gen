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
from omegaconf import OmegaConf

from models.rectified_flow import RectifiedFlow
from utils.config import load_config
from utils.misc import ACCEL, ACCEL_TYPE
from utils.model_builder import build_model, load_checkpoint, decode_pc
from utils.geometry import query_sdf_grid, extract_mesh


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

    device = torch.device(ACCEL_TYPE if ACCEL.is_available() else 'cpu')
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
    ae_model = build_model(ae_cfg, device)
    ae_model.eval()
    load_checkpoint(ae_model, args.ae_ckpt)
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

    with torch.no_grad():
        for i in range(args.n_samples):
            ACCEL.empty_cache()
            latent = latents[i:i+1]  # [1, D]

            # SDF mesh via marching cubes
            sdf_vol = query_sdf_grid(ae_model, latent, args.resolution, device)
            mesh = extract_mesh(sdf_vol, args.resolution)

            n_verts = 0
            if mesh is not None and len(mesh.faces) > 0:
                obj_path = os.path.join(args.output_dir, 'meshes', f'sample_{i:04d}.obj')
                mesh.export(obj_path)
                n_verts = len(mesh.vertices)

            # Point cloud from PC decoder (if available)
            has_pc = hasattr(ae_model, 'pc_decoder') and ae_model.pc_decoder is not None
            pc_xyz = None
            if has_pc:
                pc_pred = decode_pc(ae_model, latent)  # [1, N, 3+]
                pc_xyz = pc_pred[0, :, :3].cpu().numpy()
                np.save(os.path.join(args.output_dir, 'pointclouds', f'sample_{i:04d}.npy'), pc_xyz)

            print(f"  [{i+1}/{args.n_samples}] mesh: {n_verts} verts"
                  + (f", pc: {pc_xyz.shape[0]} pts" if pc_xyz is not None else ""))

    print(f"Done! Outputs in {args.output_dir}/")


if __name__ == '__main__':
    main()
