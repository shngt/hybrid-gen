"""Evaluate generative quality of a rectified flow model.

Metrics:
  - COV (Coverage): fraction of GT shapes matched by at least one generated shape
  - MMD (Minimum Matching Distance): avg nearest-generated distance for each GT shape
  - 1-NNA (1-Nearest Neighbor Accuracy): 50% = perfect distributional match

Pipeline:
  1. Generate N latents via rectified flow ODE
  2. Decode each latent → SDF grid → marching cubes → mesh → sample surface points
  3. Load GT val set surface points
  4. Compute pairwise Chamfer distance matrices
  5. Derive COV, MMD, 1-NNA

Usage:
    python eval_generation.py \
        --flow_ckpt output/flow/pointnet_sdf_ep499/checkpoint-999.pth \
        --ae_config configs/pointnet_sdf.yaml \
        --ae_ckpt output/ae/pointnet_sdf/checkpoint-499.pth \
        --n_samples 500 --n_steps 100 --resolution 128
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
from omegaconf import OmegaConf

from models.rectified_flow import RectifiedFlow
from utils.config import load_config
from utils.shapenet import ShapeNet
import models as model_registry


# ── Helpers ──────────────────────────────────────────────────────────────────

def build_grid(resolution, device):
    lin = torch.linspace(-1.0, 1.0, resolution, device=device)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)
    return grid.reshape(-1, 3)


def query_sdf_chunked(sdf_decoder, latent, grid, chunk_size=64**3):
    """Query SDF decoder in chunks to avoid OOM."""
    sdf_chunks = []
    for i in range(0, grid.shape[0], chunk_size):
        chunk = grid[i:i+chunk_size].unsqueeze(0)
        sdf_chunks.append(sdf_decoder(latent, chunk).cpu())
    return torch.cat(sdf_chunks, dim=1)


def extract_mesh(sdf_vol, resolution):
    """Marching cubes on SDF volume, rescale to [-1, 1]."""
    if sdf_vol.min() >= 0 or sdf_vol.max() <= 0:
        return None
    verts, faces, _, _ = marching_cubes(sdf_vol, level=0.0)
    verts = verts / (resolution - 1) * 2.0 - 1.0
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def remap_old_keys(state):
    """Remap old encoder key names (conv1→convs.0 etc.)."""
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


def pairwise_chamfer(A, B, batch_size=32, device='cuda'):
    """Compute pairwise CD matrix between two point cloud sets.

    Args:
        A: [Na, P, 3] numpy array
        B: [Nb, P, 3] numpy array
    Returns:
        cd_matrix: [Na, Nb] numpy array (L2² × 10³)
    """
    Na, Nb = len(A), len(B)
    cd_matrix = np.zeros((Na, Nb), dtype=np.float32)
    B_tensor = torch.from_numpy(B).float().to(device)

    for i in tqdm(range(Na), desc='Pairwise CD', leave=False):
        a = torch.from_numpy(A[i:i+1]).float().to(device)  # [1, P, 3]
        for j in range(0, Nb, batch_size):
            b_batch = B_tensor[j:j+batch_size]  # [B', P, 3]
            B_ = b_batch.shape[0]
            a_exp = a.expand(B_, -1, -1)  # [B', P, 3]
            dist = torch.cdist(a_exp, b_batch)  # [B', P, P]
            cd = dist.min(2)[0].pow(2).mean(1) + dist.min(1)[0].pow(2).mean(1)
            cd_matrix[i, j:j+B_] = (cd * 1e3).cpu().numpy()

    return cd_matrix


def compute_metrics(cd_gen_ref, cd_gen_gen, cd_ref_ref):
    """Compute COV, MMD, 1-NNA from pairwise CD matrices."""
    N_gen, N_ref = cd_gen_ref.shape

    # COV: fraction of ref shapes matched by at least one gen shape
    nn_gen_to_ref = cd_gen_ref.argmin(axis=1)
    cov = len(np.unique(nn_gen_to_ref)) / N_ref

    # MMD: for each ref, distance to nearest gen, then average
    mmd = cd_gen_ref.min(axis=0).mean()

    # 1-NNA
    np.fill_diagonal(cd_gen_gen, np.inf)
    np.fill_diagonal(cd_ref_ref, np.inf)

    nn_gen_in_gen = cd_gen_gen.min(axis=1)
    nn_gen_in_ref = cd_gen_ref.min(axis=1)
    label_gen = (nn_gen_in_gen < nn_gen_in_ref).astype(float)

    nn_ref_in_ref = cd_ref_ref.min(axis=1)
    nn_ref_in_gen = cd_gen_ref.min(axis=0)
    label_ref = (nn_ref_in_ref < nn_ref_in_gen).astype(float)

    nna = (label_gen.sum() + label_ref.sum()) / (N_gen + N_ref)

    return {'COV': float(cov), 'MMD': float(mmd), '1-NNA': float(nna)}


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--flow_ckpt', required=True)
    parser.add_argument('--ae_config', required=True)
    parser.add_argument('--ae_ckpt', required=True)
    parser.add_argument('--n_samples', type=int, default=500)
    parser.add_argument('--n_steps', type=int, default=100)
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--n_points', type=int, default=2048)
    parser.add_argument('--batch_cd', type=int, default=32)
    parser.add_argument('--use_midpoint', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--data_folder', default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    # ── Load flow model ──────────────────────────────────────────────────
    flow_ckpt = torch.load(args.flow_ckpt, map_location='cpu', weights_only=False)
    flow_cfg = OmegaConf.create(flow_ckpt['cfg'])

    flow_model = RectifiedFlow(
        latent_dim=flow_cfg.model.latent_dim,
        hidden_dim=flow_cfg.flow.hidden_dim,
        n_layers=flow_cfg.flow.n_layers,
        time_dim=flow_cfg.flow.time_dim,
        dropout=0.0,
        logit_normal=getattr(flow_cfg.flow, 'logit_normal', False),
    ).to(device)
    flow_model.load_state_dict(flow_ckpt['model'])
    flow_model.eval()
    print(f"Flow model: {args.flow_ckpt} (epoch {flow_ckpt['epoch']})")

    # Load whitening stats if they exist
    stats_path = os.path.join(os.path.dirname(args.flow_ckpt), 'latent_stats.pt')
    latent_stats = None
    if os.path.exists(stats_path):
        latent_stats = torch.load(stats_path, map_location=device, weights_only=False)
        for k, v in latent_stats.items():
            if isinstance(v, torch.Tensor):
                latent_stats[k] = v.to(device)
        print(f"Loaded whitening stats (mode: {latent_stats.get('mode', 'zscore')})")

    # ── Load autoencoder ─────────────────────────────────────────────────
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
    state = remap_old_keys(ae_ckpt['model'])
    ae_model.load_state_dict(state)
    ae_model.to(device)
    ae_model.eval()
    print(f"AE model: {args.ae_ckpt}")

    # ── Generate samples ─────────────────────────────────────────────────
    print(f"Generating {args.n_samples} samples ({args.n_steps} ODE steps, "
          f"res={args.resolution})...")

    with torch.no_grad():
        if args.use_midpoint:
            latents = flow_model.sample_midpoint(args.n_samples, args.n_steps, device)
        else:
            latents = flow_model.sample(args.n_samples, args.n_steps, device)

    # Inverse whitening
    if latent_stats is not None:
        mode = latent_stats.get('mode', 'zscore')
        if mode == 'pca':
            scale = latent_stats['singular_values'] / float(latent_stats['n_samples'] - 1) ** 0.5
            latents = (latents * scale.clamp(min=1e-8)) @ latent_stats['components'] + latent_stats['mean']
        elif mode == 'zscore':
            latents = latents * latent_stats['std'] + latent_stats['mean']

    # Decode to meshes and sample surface points
    grid = build_grid(args.resolution, device)
    gen_points = []
    n_skipped = 0

    with torch.no_grad():
        for i in tqdm(range(args.n_samples), desc='Extracting meshes'):
            torch.cuda.empty_cache()
            latent = latents[i:i+1]

            sdf_vals = query_sdf_chunked(ae_model.sdf_decoder, latent, grid)
            sdf_vol = sdf_vals[0].reshape(
                args.resolution, args.resolution, args.resolution).numpy()

            mesh = extract_mesh(sdf_vol, args.resolution)
            if mesh is None or len(mesh.faces) == 0:
                n_skipped += 1
                continue

            pts, _ = trimesh.sample.sample_surface(mesh, args.n_points)
            gen_points.append(pts.astype(np.float32))

    gen_points = np.stack(gen_points)  # [N_valid, n_points, 3]
    print(f"Generated {len(gen_points)} valid meshes ({n_skipped} skipped)")

    # ── Load GT reference points ─────────────────────────────────────────
    data_folder = args.data_folder or ae_cfg.data.folder
    dataset = ShapeNet(
        split='val',
        sdf_sampling=False,
        surface_sampling=True,
        surface_size=ae_cfg.model.point_cloud_size,
        gt_pc_size=args.n_points,
        dataset_folder=data_folder,
        augment=False,
    )
    print(f"Loading {len(dataset)} GT val shapes...")

    ref_points = []
    for i in range(len(dataset)):
        batch = dataset[i]
        gt_pc = batch[3].numpy()  # [n_points, 3]
        ref_points.append(gt_pc)
    ref_points = np.stack(ref_points)  # [M, n_points, 3]
    print(f"Reference set: {ref_points.shape}")

    # ── Compute pairwise CD matrices ─────────────────────────────────────
    print("Computing gen-ref CD matrix...")
    cd_gen_ref = pairwise_chamfer(gen_points, ref_points,
                                   batch_size=args.batch_cd, device=str(device))

    print("Computing gen-gen CD matrix...")
    cd_gen_gen = pairwise_chamfer(gen_points, gen_points,
                                   batch_size=args.batch_cd, device=str(device))

    print("Computing ref-ref CD matrix...")
    cd_ref_ref = pairwise_chamfer(ref_points, ref_points,
                                   batch_size=args.batch_cd, device=str(device))

    # ── Compute metrics ──────────────────────────────────────────────────
    metrics = compute_metrics(cd_gen_ref, cd_gen_gen, cd_ref_ref)

    results = {
        'n_generated': len(gen_points),
        'n_reference': len(ref_points),
        'n_skipped': n_skipped,
        'n_points': args.n_points,
        'resolution': args.resolution,
        'n_steps': args.n_steps,
        'flow_ckpt': args.flow_ckpt,
        'ae_ckpt': args.ae_ckpt,
        **metrics,
    }

    print("\n" + "=" * 50)
    print(f"  COV:   {metrics['COV']:.4f}  (higher is better, max=1)")
    print(f"  MMD:   {metrics['MMD']:.4f}  (lower is better)")
    print(f"  1-NNA: {metrics['1-NNA']:.4f}  (closer to 0.5 is better)")
    print("=" * 50)

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir, 'eval_gen_metrics.json')
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Saved to {out_path}")

    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
