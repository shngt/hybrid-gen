"""Evaluate cross-decoder consistency on synthetic latent codes.

Measures how well the SDF and point cloud decoders agree when given the
same latent — either sampled from a flow model or encoded from real data.

Metrics:
  - CD_consistency (mean/median): Chamfer distance between PC decoder output
    and surface points sampled from the SDF decoder's marching-cubes mesh
  - skip_rate: fraction of latents where marching cubes fails (no zero crossing)

Two modes:
  --source flow   : sample latents from a trained rectified flow model
  --source encode : encode val set shapes through the AE encoder

Usage (flow):
    python eval_consistency.py \
        --ae_config configs/pointnet_both_surfel_crosscons_unified.yaml \
        --ae_ckpt output/ae/pointnet_both_surfel_crosscons_unified/checkpoint-999.pth \
        --flow_ckpt output/flow/unified_ep999/checkpoint-999.pth \
        --source flow --n_samples 500 --resolution 128

Usage (encode):
    python eval_consistency.py \
        --ae_config configs/pointnet_both_surfel_crosscons_unified.yaml \
        --ae_ckpt output/ae/pointnet_both_surfel_crosscons_unified/checkpoint-999.pth \
        --source encode --resolution 128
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
from utils.model_builder import build_model, load_checkpoint, is_vecset, encode as model_encode, decode_sdf, decode_pc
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


def chamfer_l2sq(pred, gt):
    """Bidirectional Chamfer distance (L2² × 10³) between two point clouds.

    Args:
        pred: [N, 3] numpy array
        gt:   [M, 3] numpy array
    Returns:
        float — CD value
    """
    pred_t = torch.from_numpy(pred).float().unsqueeze(0)
    gt_t = torch.from_numpy(gt).float().unsqueeze(0)
    dist = torch.cdist(pred_t, gt_t)  # [1, N, M]
    cd = (dist.min(2)[0].pow(2).mean() + dist.min(1)[0].pow(2).mean()).item()
    return cd * 1e3


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ae_config', required=True)
    parser.add_argument('--ae_ckpt', required=True)
    parser.add_argument('--flow_ckpt', default=None,
                        help='Flow checkpoint (required if --source flow)')
    parser.add_argument('--source', choices=['flow', 'encode'], default='flow',
                        help='Where latents come from')
    parser.add_argument('--n_samples', type=int, default=500,
                        help='Number of flow samples (ignored for encode)')
    parser.add_argument('--n_steps', type=int, default=100,
                        help='ODE integration steps (flow mode)')
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--n_points', type=int, default=2048,
                        help='Points sampled from SDF mesh for CD')
    parser.add_argument('--use_midpoint', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--data_folder', default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    # ── Load autoencoder ─────────────────────────────────────────────────
    ae_cfg = load_config(args.ae_config)
    ae_model = build_model(ae_cfg, device)
    load_checkpoint(ae_model, args.ae_ckpt)
    ae_model.eval()
    vecset_mode = is_vecset(ae_model)
    print(f"AE model: {args.ae_ckpt} ({'VecSet' if vecset_mode else 'PointNet'})")

    has_pc = hasattr(ae_model, 'pc_decoder') and ae_model.pc_decoder is not None
    if not has_pc:
        print("ERROR: AE has no pc_decoder — consistency eval requires both decoders.")
        sys.exit(1)

    # ── Get latents ──────────────────────────────────────────────────────
    if args.source == 'flow':
        if args.flow_ckpt is None:
            print("ERROR: --flow_ckpt required for --source flow")
            sys.exit(1)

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

        # Load whitening stats
        stats_path = os.path.join(os.path.dirname(args.flow_ckpt), 'latent_stats.pt')
        latent_stats = None
        if os.path.exists(stats_path):
            latent_stats = torch.load(stats_path, map_location=device, weights_only=False)
            for k, v in latent_stats.items():
                if isinstance(v, torch.Tensor):
                    latent_stats[k] = v.to(device)
            print(f"Loaded whitening stats (mode: {latent_stats.get('mode', 'zscore')})")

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

        source_label = f"flow ({args.n_samples} samples, {args.n_steps} steps)"

    else:  # encode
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
        print(f"Encoding {len(dataset)} val shapes...")

        use_normals = ae_cfg.model.use_normals
        latent_list = []
        batch_size = 1 if vecset_mode else 64
        with torch.no_grad():
            loader = torch.utils.data.DataLoader(
                dataset, batch_size=batch_size, shuffle=False, num_workers=4)
            for batch in tqdm(loader, desc='Encoding'):
                surface = batch[2].to(device)
                surface_normals = batch[4].to(device)
                lat = model_encode(ae_model, surface, surface_normals, use_normals)
                latent_list.append(lat)
        latents = latent_list if vecset_mode else torch.cat(latent_list, dim=0)
        n_latents = len(latents) if vecset_mode else latents.shape[0]
        source_label = f"encoded val set ({n_latents} shapes)"

    print(f"Latent source: {source_label}")
    print(f"Evaluating consistency: PC decoder vs SDF mesh ({args.resolution}^3, "
          f"{args.n_points} mesh pts)")

    # ── Evaluate consistency ─────────────────────────────────────────────
    grid = build_grid(args.resolution, device)
    cd_vals = []
    n_skipped = 0
    n_total = n_latents if args.source == 'encode' and vecset_mode else len(latents)

    with torch.no_grad():
        for i in tqdm(range(n_total), desc='Consistency eval'):
            torch.cuda.empty_cache()
            if vecset_mode and args.source == 'encode':
                latent = latents[i]  # already [1, M, D]
            else:
                latent = latents[i:i+1]  # [1, D]

            # PC decoder output
            pc_pred = decode_pc(ae_model, latent)  # [1, N, 3 or 6]
            pc_xyz = pc_pred[0, :, :3].cpu().numpy()

            # SDF decoder → marching cubes → sample surface
            sdf_vals = []
            for j in range(0, grid.shape[0], 64**3):
                chunk = grid[j:j+64**3].unsqueeze(0)
                sdf_vals.append(decode_sdf(ae_model, latent, chunk).cpu())
            sdf_all = torch.cat(sdf_vals, dim=1)
            sdf_vol = sdf_all[0].reshape(
                args.resolution, args.resolution, args.resolution).numpy()

            mesh = extract_mesh(sdf_vol, args.resolution)
            if mesh is None or len(mesh.faces) == 0:
                n_skipped += 1
                continue

            mesh_pts, _ = trimesh.sample.sample_surface(mesh, args.n_points)
            mesh_pts = mesh_pts.astype(np.float32)

            cd = chamfer_l2sq(pc_xyz, mesh_pts)
            cd_vals.append(cd)

    # ── Report ───────────────────────────────────────────────────────────
    if not cd_vals:
        print("No valid shapes to evaluate.")
        return

    arr = np.array(cd_vals)
    results = {
        'source': args.source,
        'n_evaluated': len(arr),
        'n_skipped': n_skipped,
        'skip_rate': n_skipped / n_total,
        'cd_consistency_mean': float(arr.mean()),
        'cd_consistency_median': float(np.median(arr)),
        'cd_consistency_std': float(arr.std()),
        'cd_consistency_p90': float(np.percentile(arr, 90)),
        'cd_consistency_p95': float(np.percentile(arr, 95)),
        'resolution': args.resolution,
        'n_points': args.n_points,
        'ae_ckpt': args.ae_ckpt,
        'flow_ckpt': args.flow_ckpt,
    }

    print("\n" + "=" * 55)
    print(f"  Source:        {source_label}")
    print(f"  Evaluated:     {len(arr)} / {n_total}")
    print(f"  Skip rate:     {results['skip_rate']:.2%}")
    print(f"  CD consist μ:  {results['cd_consistency_mean']:.4f}  (lower = more consistent)")
    print(f"  CD consist med:{results['cd_consistency_median']:.4f}")
    print(f"  CD consist σ:  {results['cd_consistency_std']:.4f}")
    print(f"  CD consist p90:{results['cd_consistency_p90']:.4f}")
    print(f"  CD consist p95:{results['cd_consistency_p95']:.4f}")
    print("=" * 55)

    out_dir = args.output_dir or os.path.dirname(args.ae_ckpt)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'eval_consistency_{args.source}.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {out_path}")

    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
