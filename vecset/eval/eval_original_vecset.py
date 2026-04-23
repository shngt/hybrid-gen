"""Evaluate original VecSetX author checkpoint on our val split.

Apples-to-apples comparison: same 413 val shapes, same Chamfer metric,
same marching-cubes pipeline as our evaluate_mesh.py.

Usage:
    python eval/eval_original_vecset.py \
        --ckpt /scratch/09034/sp53252/VecSetX/vecset/optuna_best/checkpoint-110.pth \
        --their_data /scratch/09034/sp53252/VecSetX/chair_data \
        --our_val_csv /scratch/09030/shngt/3d_joint_rep/data/shapenet_npz/shapenet_val.csv \
        --resolution 256 --n_points 8192
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# Add parent to path so we can import our geometry utils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.geometry import extract_mesh, sample_mesh_points, chamfer_l2sq


def load_original_model(ckpt_path, device):
    """Load original VecSetX model from checkpoint."""
    # Import their autoencoder module
    sys.path.insert(0, str(Path('/scratch/09034/sp53252/VecSetX/vecset')))
    from models import autoencoder

    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    args = ckpt['args']
    model_name = args.model  # e.g. 'learnable_vec1024x16_dim1024_depth24_nb'
    pc_size = args.point_cloud_size

    print(f"Model: {model_name}, pc_size={pc_size}, epoch={ckpt['epoch']}")

    model = autoencoder.__dict__[model_name](pc_size=pc_size)
    model.load_state_dict(ckpt['model'], strict=True)
    model.to(device)
    model.eval()
    return model, pc_size


def query_sdf_grid_original(model, surface_pc, resolution, device, chunk=100_000):
    """Query the original model's SDF on a dense grid.

    The original model's forward() takes (surface, queries) and returns {'o': sdf}.
    """
    # Build grid [-1, 1]^3
    lin = torch.linspace(-1.0, 1.0, resolution, device=device)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)
    grid_pts = grid.reshape(-1, 3)

    # Encode once
    with torch.no_grad():
        bottleneck = model.encode(surface_pc)
        x = model.learn(bottleneck['x'])

    # Decode in chunks
    sdf_vals = []
    with torch.no_grad():
        for i in range(0, grid_pts.shape[0], chunk):
            q = grid_pts[i:i+chunk].unsqueeze(0)
            o = model.decode(x, q).squeeze(-1).squeeze(0)
            sdf_vals.append(o)
    sdf = torch.cat(sdf_vals).reshape(resolution, resolution, resolution)
    return sdf.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', required=True, help='Path to original VecSetX checkpoint')
    parser.add_argument('--their_data', required=True, help='Path to chair_data dir with .obj.npz files')
    parser.add_argument('--our_val_csv', required=True, help='Path to our shapenet_val.csv')
    parser.add_argument('--resolution', type=int, default=256)
    parser.add_argument('--n_points', type=int, default=8192)
    parser.add_argument('--max_shapes', type=int, default=None)
    parser.add_argument('--output', type=str, default=None, help='Output JSON path')
    cli = parser.parse_args()

    device = torch.device('cuda')

    # Load model
    model, pc_size = load_original_model(cli.ckpt, device)

    # Load our val model IDs
    with open(cli.our_val_csv) as f:
        val_ids = [row[1] for row in csv.reader(f)]
    print(f"Val set: {len(val_ids)} shapes")

    # Evaluate
    chamfer_vals = []
    skipped = 0
    n_eval = min(len(val_ids), cli.max_shapes) if cli.max_shapes else len(val_ids)

    for i, model_id in enumerate(tqdm(val_ids[:n_eval])):
        npz_path = Path(cli.their_data) / f"{model_id}.obj.npz"
        if not npz_path.exists():
            print(f"  skip {model_id}: not found")
            skipped += 1
            continue

        with np.load(npz_path) as d:
            surface_all = d['surface_points']  # [125000, 3]

        rng = np.random.default_rng(seed=42)

        # Encoder input: pc_size points
        enc_idx = rng.choice(surface_all.shape[0], pc_size, replace=False)
        surface_enc = torch.from_numpy(surface_all[enc_idx]).float().unsqueeze(0).to(device)

        # GT points for Chamfer: n_points from same surface
        gt_idx = rng.choice(surface_all.shape[0], cli.n_points, replace=False)
        gt_pc = surface_all[gt_idx]

        # SDF grid → marching cubes → Chamfer
        with torch.no_grad():
            sdf_vol = query_sdf_grid_original(model, surface_enc, cli.resolution, device)

        mesh = extract_mesh(sdf_vol, cli.resolution)
        if mesh is None or len(mesh.faces) == 0:
            skipped += 1
            continue

        pred_pts = sample_mesh_points(mesh, cli.n_points)
        cd = chamfer_l2sq(pred_pts, gt_pc)
        chamfer_vals.append(cd)

    # Report
    arr = np.array(chamfer_vals)
    results = {
        'source': 'original_vecset_checkpoint',
        'checkpoint': cli.ckpt,
        'n_shapes': len(arr),
        'n_skipped': skipped,
        'chamfer_mean': float(arr.mean()),
        'chamfer_median': float(np.median(arr)),
        'chamfer_std': float(arr.std()),
        'resolution': cli.resolution,
        'n_points': cli.n_points,
    }
    print(json.dumps(results, indent=2))

    out_path = cli.output or f'output/ae/eval_original_vecset_r{cli.resolution}.json'
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == '__main__':
    main()
