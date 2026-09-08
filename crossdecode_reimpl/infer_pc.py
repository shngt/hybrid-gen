# Evaluate a PC-only VecSet model.
# Encodes a mesh into a latent, queries a cube of random points through the
# displacement decoder (predicted_point = query + displacement), then reports
# Chamfer distance between the reconstructed point cloud and the GT surface.

import argparse
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import trimesh
from scipy.spatial import cKDTree

from models import autoencoder

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='learnable_vec1024x16_dim1024_depth24_nb_pc', type=str)
parser.add_argument('--pth',   type=str, required=True)
parser.add_argument('--input', type=str, required=True)
parser.add_argument('--output', type=str, default=None,
                    help='If given, save the reconstructed point cloud as a PLY file')
parser.add_argument('--n_queries',  type=int, default=100000,
                    help='Number of random cube points to query')
parser.add_argument('--n_gt',       type=int, default=100000,
                    help='Number of GT surface samples for Chamfer')
parser.add_argument('--pc_size',    type=int, default=8192,
                    help='Input surface point cloud size')
parser.add_argument('--filter_radius', type=float, default=1.1,
                    help='Drop predicted points whose L2 norm exceeds this (0 = no filter)')
parser.add_argument('--device', default='cuda')
parser.add_argument('--seed',   type=int, default=0)
args = parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Chamfer distance (mean of one-sided nearest-neighbour distances)."""
    tree_a = cKDTree(a)
    tree_b = cKDTree(b)
    d_ab, _ = tree_b.query(a, k=1)
    d_ba, _ = tree_a.query(b, k=1)
    return float((d_ab.mean() + d_ba.mean()) / 2.0)


def normalize_mesh(mesh: trimesh.Trimesh):
    verts = mesh.vertices.astype(np.float32)
    shifts = (verts.max(axis=0) + verts.min(axis=0)) / 2.0
    verts -= shifts
    scale = 1.0 / np.linalg.norm(verts, axis=1).max()
    verts *= scale
    return verts, scale, shifts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True

    device = torch.device(args.device)

    # ---- Load model --------------------------------------------------------
    model = autoencoder.__dict__[args.model](pc_size=args.pc_size)
    ckpt  = torch.load(args.pth, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'], strict=True)
    model.eval().to(device)

    # ---- Load and normalise mesh -------------------------------------------
    mesh: trimesh.Trimesh = trimesh.load(args.input, force='mesh')  # type: ignore[assignment]
    verts, scale, shifts = normalize_mesh(mesh)

    # Input surface: random subset of vertices
    idx = np.random.default_rng(args.seed).choice(verts.shape[0], args.pc_size, replace=False)
    surface = torch.from_numpy(verts[idx])[None].to(device)   # [1, pc_size, 3]

    # GT surface for Chamfer: sample uniformly from the mesh faces
    gt_pts = trimesh.sample.sample_surface(mesh, args.n_gt)[0]
    gt_pts = gt_pts.astype(np.float32)
    gt_pts -= shifts
    gt_pts *= scale

    # ---- Build random query points from the unit cube ----------------------
    queries_np = np.random.uniform(-1, 1, size=(args.n_queries, 3)).astype(np.float32)
    queries = torch.from_numpy(queries_np)[None].to(device)    # [1, n_queries, 3]

    # ---- Inference ---------------------------------------------------------
    with torch.no_grad():
        out = model(surface, queries, decoder_names=['pc'])
        displacement = out['outputs']['pc'][0].cpu().numpy()   # [n_queries, 3]

    predicted = queries_np + displacement                       # [n_queries, 3]

    # ---- Optional outlier filter -------------------------------------------
    if args.filter_radius > 0:
        norms = np.linalg.norm(predicted, axis=1)
        mask  = norms <= args.filter_radius
        predicted = predicted[mask]
        print(f"Kept {mask.sum()} / {args.n_queries} predicted points "
              f"(filter_radius={args.filter_radius})")
    else:
        print(f"Predicted points: {len(predicted)}")

    # ---- Chamfer distance --------------------------------------------------
    cd = chamfer(predicted, gt_pts)
    print(f"Chamfer distance: {cd:.6f}")

    # ---- Optional save -----------------------------------------------------
    if args.output:
        pc_mesh = trimesh.PointCloud(predicted)
        pc_mesh.export(args.output)
        print(f"Saved reconstructed point cloud to {args.output}")


if __name__ == '__main__':
    main()
