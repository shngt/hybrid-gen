"""Evaluate cross-model consistency between independently trained decoders.

Given two separately trained autoencoders (e.g. SDF-only and PC-only),
encode the same val shapes through each encoder, decode through each
model's decoder, and measure Chamfer distance between the two outputs.

This gives a "virtual consistency" baseline: how well do independently
trained models agree, compared to a joint model?

Usage:
    python eval/eval_cross_consistency.py \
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
from pathlib import Path

import numpy as np
import torch
import trimesh
from tqdm import tqdm

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode, decode_sdf, decode_pc
from utils.geometry import query_sdf_grid, extract_mesh, sample_mesh_points, chamfer_l2sq
import models as model_registry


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
    parser.add_argument('--val_csv', default=None, help='Explicit val split CSV')
    parser.add_argument('--max_shapes', type=int, default=None, help='Cap shapes for speed')
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    # ── Load both models ─────────────────────────────────────────────────
    sdf_cfg = load_config(args.sdf_config)
    sdf_model = build_model(sdf_cfg, device)
    load_checkpoint(sdf_model, args.sdf_ckpt)
    sdf_model.eval()
    print(f"SDF model: {args.sdf_ckpt}")

    pc_cfg = load_config(args.pc_config)
    pc_model = build_model(pc_cfg, device)
    load_checkpoint(pc_model, args.pc_ckpt)
    pc_model.eval()
    print(f"PC model:  {args.pc_ckpt}")

    has_sdf = hasattr(sdf_model, 'sdf_decoder') and sdf_model.sdf_decoder is not None
    has_pc = hasattr(pc_model, 'pc_decoder') and pc_model.pc_decoder is not None
    if not has_sdf:
        print("ERROR: SDF model has no sdf_decoder"); sys.exit(1)
    if not has_pc:
        print("ERROR: PC model has no pc_decoder"); sys.exit(1)

    # ── Dataset ──────────────────────────────────────────────────────────
    data_folder = args.data_folder or sdf_cfg.data.folder
    dataset = ShapeNet(
        split='val',
        sdf_sampling=False,
        surface_sampling=True,
        surface_size=sdf_cfg.model.point_cloud_size,
        gt_pc_size=args.n_points,
        dataset_folder=data_folder,
        csv_path=args.val_csv,
        augment=False,
    )
    n_eval = min(len(dataset), args.max_shapes) if args.max_shapes else len(dataset)
    print(f"Val set: {len(dataset)} shapes; evaluating {n_eval}")

    sdf_use_normals = sdf_cfg.model.use_normals
    pc_use_normals = pc_cfg.model.use_normals

    # ── Evaluate ─────────────────────────────────────────────────────────
    cd_vals = []
    n_skipped = 0

    with torch.no_grad():
        for i in tqdm(range(n_eval), desc='Cross-model consistency'):
            torch.cuda.empty_cache()
            batch = dataset[i]
            surface = batch[2].unsqueeze(0).to(device)       # [1, S, 3]
            surface_normals = batch[4].unsqueeze(0).to(device)  # [1, S, 3]

            # Encode through SDF model's encoder → SDF decoder → mesh
            sdf_latent = model_encode(sdf_model, surface, surface_normals, sdf_use_normals)
            sdf_vol = query_sdf_grid(sdf_model, sdf_latent, args.resolution, device)

            mesh = extract_mesh(sdf_vol, args.resolution)
            if mesh is None or len(mesh.faces) == 0:
                n_skipped += 1
                continue
            mesh_pts = sample_mesh_points(mesh, args.n_points)

            # Encode through PC model's encoder → PC decoder → points
            pc_latent = model_encode(pc_model, surface, surface_normals, pc_use_normals)
            pc_pred = decode_pc(pc_model, pc_latent)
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
        'skip_rate': n_skipped / n_eval,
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
