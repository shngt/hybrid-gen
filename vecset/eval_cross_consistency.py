"""Evaluate cross-model consistency between independently trained decoders.

Given two separately trained autoencoders (e.g. SDF-only and PC-only),
encode the same val shapes through each encoder, decode through each
model's decoder, and measure Chamfer distance between the two outputs.

This gives a "virtual consistency" baseline: how well do independently
trained models agree, compared to a joint model?

Usage:
    python eval_cross_consistency.py \
        --sdf_config configs/pointnet_sdf.yaml \
        --sdf_ckpt output/ae/pointnet_sdf/checkpoint-499.pth \
        --pc_config configs/pointnet_pc.yaml \
        --pc_ckpt output/ae/pointnet_pc/checkpoint-499.pth \
        --resolution 128 --n_points 2048 \
        --data_folder /path/to/shapenet_npz
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes
from tqdm import tqdm

from utils.config import load_config
from utils.shapenet import ShapeNet
import models as model_registry


# ── Helpers ──────────────────────────────────────────────────────────────────

def build_grid(resolution, device):
    lin = torch.linspace(-1.0, 1.0, resolution, device=device)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)
    return grid.reshape(-1, 3)


def query_sdf_chunked(sdf_decoder, latent, grid, chunk_size=64**3):
    sdf_chunks = []
    for i in range(0, grid.shape[0], chunk_size):
        chunk = grid[i:i+chunk_size].unsqueeze(0)
        sdf_chunks.append(sdf_decoder(latent, chunk).cpu())
    return torch.cat(sdf_chunks, dim=1)


def extract_mesh(sdf_vol, resolution):
    if sdf_vol.min() >= 0 or sdf_vol.max() <= 0:
        return None
    verts, faces, _, _ = marching_cubes(sdf_vol, level=0.0)
    verts = verts / (resolution - 1) * 2.0 - 1.0
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def remap_old_keys(state):
    if 'encoder.conv1.weight' not in state:
        return state
    remap = {}
    for k, v in state.items():
        nk = k
        for i, old_i in enumerate(['1', '2', '3']):
            nk = nk.replace(f'encoder.conv{old_i}.', f'encoder.convs.{i}.')
            nk = nk.replace(f'encoder.bn{old_i}.', f'encoder.bns.{i}.')
        nk = nk.replace('encoder.bn4.', 'encoder.bn_fc.')
        remap[nk] = v
    return remap


def chamfer_l2sq(pred, gt):
    pred_t = torch.from_numpy(pred).float().unsqueeze(0)
    gt_t = torch.from_numpy(gt).float().unsqueeze(0)
    dist = torch.cdist(pred_t, gt_t)
    cd = (dist.min(2)[0].pow(2).mean() + dist.min(1)[0].pow(2).mean()).item()
    return cd * 1e3


def load_model(config_path, ckpt_path, device):
    cfg = load_config(config_path)
    model_kwargs = dict(
        pc_size=cfg.model.point_cloud_size,
        num_pc_points=cfg.decoder.num_pc_points,
        use_checkpoint=False,
        use_normals=cfg.model.use_normals,
        latent_dim=cfg.model.latent_dim,
        enc_dims=list(cfg.model.enc_dims),
        enc_fc_dim=cfg.model.enc_fc_dim,
        sdf_hidden_dim=cfg.model.sdf_hidden_dim,
        n_sdf_layers=cfg.model.n_sdf_layers,
        sdf_dropout=cfg.model.sdf_dropout,
        sdf_skip_layer=cfg.model.sdf_skip_layer,
        pc_hidden_dim=cfg.model.pc_hidden_dim,
    )
    if 'xattn_pc' in cfg.model.arch:
        model_kwargs['pc_decoder_layers'] = getattr(cfg.decoder, 'pc_decoder_layers', 4)
    model = model_registry.__dict__[cfg.model.arch](**model_kwargs)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = remap_old_keys(ckpt['model'])
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, cfg


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sdf_config', required=True, help='Config for SDF model')
    parser.add_argument('--sdf_ckpt', required=True, help='Checkpoint for SDF model')
    parser.add_argument('--pc_config', required=True, help='Config for PC model')
    parser.add_argument('--pc_ckpt', required=True, help='Checkpoint for PC model')
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--n_points', type=int, default=2048)
    parser.add_argument('--data_folder', default=None)
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    # ── Load both models ─────────────────────────────────────────────────
    sdf_model, sdf_cfg = load_model(args.sdf_config, args.sdf_ckpt, device)
    print(f"SDF model: {args.sdf_ckpt}")

    pc_model, pc_cfg = load_model(args.pc_config, args.pc_ckpt, device)
    print(f"PC model:  {args.pc_ckpt}")

    has_sdf = hasattr(sdf_model, 'sdf_decoder') and sdf_model.sdf_decoder is not None
    has_pc = hasattr(pc_model, 'pc_decoder') and pc_model.pc_decoder is not None
    if not has_sdf:
        print("ERROR: SDF model has no sdf_decoder"); sys.exit(1)
    if not has_pc:
        print("ERROR: PC model has no pc_decoder"); sys.exit(1)

    # ── Dataset ──────────────────────────────────────────────────────────
    # Use the SDF model's config for dataset (they should be compatible)
    data_folder = args.data_folder or sdf_cfg.data.folder
    dataset = ShapeNet(
        split='val',
        sdf_sampling=False,
        surface_sampling=True,
        surface_size=sdf_cfg.model.point_cloud_size,
        gt_pc_size=args.n_points,
        dataset_folder=data_folder,
        augment=False,
    )
    print(f"Val set: {len(dataset)} shapes")

    sdf_use_normals = sdf_cfg.model.use_normals
    pc_use_normals = pc_cfg.model.use_normals

    # ── Evaluate ─────────────────────────────────────────────────────────
    grid = build_grid(args.resolution, device)
    cd_vals = []
    n_skipped = 0

    with torch.no_grad():
        for i in tqdm(range(len(dataset)), desc='Cross-model consistency'):
            torch.cuda.empty_cache()
            batch = dataset[i]
            surface = batch[2].unsqueeze(0).to(device)       # [1, S, 3]
            surface_normals = batch[4].unsqueeze(0).to(device)  # [1, S, 3]

            # Encode through SDF model's encoder → SDF decoder → mesh
            sdf_enc = torch.cat([surface, surface_normals], dim=-1) if sdf_use_normals else surface
            sdf_latent = sdf_model.encoder(sdf_enc)

            sdf_vals = query_sdf_chunked(sdf_model.sdf_decoder, sdf_latent, grid)
            sdf_vol = sdf_vals[0].reshape(
                args.resolution, args.resolution, args.resolution).numpy()

            mesh = extract_mesh(sdf_vol, args.resolution)
            if mesh is None or len(mesh.faces) == 0:
                n_skipped += 1
                continue
            mesh_pts, _ = trimesh.sample.sample_surface(mesh, args.n_points)
            mesh_pts = mesh_pts.astype(np.float32)

            # Encode through PC model's encoder → PC decoder → points
            pc_enc = torch.cat([surface, surface_normals], dim=-1) if pc_use_normals else surface
            pc_latent = pc_model.encoder(pc_enc)
            pc_pred = pc_model.pc_decoder(pc_latent)
            pc_xyz = pc_pred[0, :, :3].cpu().numpy()

            cd = chamfer_l2sq(pc_xyz, mesh_pts)
            cd_vals.append(cd)

    # ── Report ───────────────────────────────────────────────────────────
    if not cd_vals:
        print("No valid shapes."); return

    arr = np.array(cd_vals)
    results = {
        'type': 'cross_model_consistency',
        'sdf_ckpt': args.sdf_ckpt,
        'pc_ckpt': args.pc_ckpt,
        'n_evaluated': len(arr),
        'n_skipped': n_skipped,
        'skip_rate': n_skipped / len(dataset),
        'cd_consistency_mean': float(arr.mean()),
        'cd_consistency_median': float(np.median(arr)),
        'cd_consistency_std': float(arr.std()),
        'cd_consistency_p90': float(np.percentile(arr, 90)),
        'cd_consistency_p95': float(np.percentile(arr, 95)),
        'resolution': args.resolution,
        'n_points': args.n_points,
    }

    print("\n" + "=" * 60)
    print(f"  Cross-model consistency (independent SDF + PC)")
    print(f"  SDF: {args.sdf_ckpt}")
    print(f"  PC:  {args.pc_ckpt}")
    print(f"  Evaluated:     {len(arr)} / {len(dataset)}")
    print(f"  Skip rate:     {results['skip_rate']:.2%}")
    print(f"  CD consist μ:  {results['cd_consistency_mean']:.4f}")
    print(f"  CD consist med:{results['cd_consistency_median']:.4f}")
    print(f"  CD consist σ:  {results['cd_consistency_std']:.4f}")
    print(f"  CD consist p90:{results['cd_consistency_p90']:.4f}")
    print(f"  CD consist p95:{results['cd_consistency_p95']:.4f}")
    print("=" * 60)

    out_dir = args.output_dir or 'output/ae'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'eval_cross_model_consistency.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == '__main__':
    main()
