"""Compare marching-cubes meshes from two models side by side.

For N randomly selected val shapes:
  - Extracts MC meshes at a given resolution
  - Renders a comparison PNG with columns: GT | Model A | Model B

Usage:
    python viz/visualize_crosscons.py \
        --data_folder /path/to/shapenet_npz \
        --model_a_config configs/pointnet_both.yaml \
        --model_a_ckpt output/ae/pointnet_both/checkpoint-499.pth \
        --model_b_config configs/pointnet_both_crosscons_bidir.yaml \
        --model_b_ckpt output/ae/pointnet_both_crosscons_bidir/checkpoint-499.pth
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
from tqdm import tqdm

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode
from utils.geometry import query_sdf_grid, extract_mesh, sample_mesh_points


def scatter3d(ax, pts, color, alpha=0.3, s=0.3):
    ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1],
               c=color, s=s, alpha=alpha, rasterized=True)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect([1, 1, 1])


def mesh_to_pts(mesh, n=4096):
    if mesh is None or len(mesh.faces) == 0:
        return None
    return sample_mesh_points(mesh, n)


# ── Rendering ────────────────────────────────────────────────────────────────

VIEWS = [
    (30,  45),
    (20, 135),
    (60,  90),
]


def render_comparison(gt_pts, mesh_a, mesh_b, out_png, shape_id,
                      label_a='Model A', label_b='Model B'):
    """3 viewpoints x 3 columns (GT / Model A / Model B)."""
    pts_a = mesh_to_pts(mesh_a)
    pts_b = mesh_to_pts(mesh_b)

    n_rows, n_cols = len(VIEWS), 3
    fig = plt.figure(figsize=(n_cols * 3, n_rows * 3))
    fig.suptitle(f'Shape {shape_id}', fontsize=10, y=1.01)

    col_titles = ['GT surface', label_a, label_b]
    col_data   = [gt_pts,       pts_a,   pts_b]
    col_colors = ['#2196F3',    '#F44336', '#4CAF50']

    for row, (elev, azim) in enumerate(VIEWS):
        for col, (pts, color, title) in enumerate(zip(col_data, col_colors, col_titles)):
            ax = fig.add_subplot(n_rows, n_cols, row * n_cols + col + 1,
                                 projection='3d')
            if row == 0:
                ax.set_title(title, fontsize=8, pad=4)
            if pts is None:
                ax.text(0, 0, 0, 'no mesh', ha='center', fontsize=8)
            else:
                scatter3d(ax, pts, color)
            ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()
    fig.savefig(out_png, dpi=120, bbox_inches='tight')
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Compare meshes from two models side by side.')
    parser.add_argument('--data_folder', required=True, help='Path to shapenet_npz')
    parser.add_argument('--model_a_config', default='configs/pointnet_both.yaml')
    parser.add_argument('--model_a_ckpt', default='output/ae/pointnet_both/checkpoint-499.pth')
    parser.add_argument('--model_b_config', default='configs/pointnet_both_crosscons_bidir.yaml')
    parser.add_argument('--model_b_ckpt', default='output/ae/pointnet_both_crosscons_bidir/checkpoint-499.pth')
    parser.add_argument('--model_a_label', default='model_a')
    parser.add_argument('--model_b_label', default='model_b')
    parser.add_argument('--out_dir', type=Path, default=Path('output/comparison_crosscons'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_shapes', type=int, default=8)
    parser.add_argument('--resolution', type=int, default=128)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    resolution = args.resolution
    label_a, label_b = args.model_a_label, args.model_b_label

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('Loading models...')
    cfg_a = load_config(args.model_a_config)
    model_a = build_model(cfg_a, device)
    load_checkpoint(model_a, args.model_a_ckpt)
    model_a.eval()

    cfg_b = load_config(args.model_b_config)
    model_b = build_model(cfg_b, device)
    load_checkpoint(model_b, args.model_b_ckpt)
    model_b.eval()

    use_normals_a = cfg_a.model.use_normals
    use_normals_b = cfg_b.model.use_normals
    print(f'  {label_a}  use_normals={use_normals_a}')
    print(f'  {label_b}  use_normals={use_normals_b}')

    dataset = ShapeNet(
        split='val',
        sdf_sampling=False,
        surface_sampling=True, surface_size=8192,
        gt_pc_size=4096,
        dataset_folder=args.data_folder,
        augment=False,
    )

    rng     = np.random.default_rng(args.seed)
    indices = rng.choice(len(dataset), size=min(args.n_shapes, len(dataset)), replace=False)
    indices = sorted(indices)

    print(f'Rendering {len(indices)} shapes at {resolution}^3 ...')

    for rank, idx in enumerate(tqdm(indices)):
        batch = dataset[idx]
        surface         = batch[2].unsqueeze(0).to(device)
        gt_pts          = batch[3].numpy()
        surface_normals = batch[4].unsqueeze(0).to(device)
        shape_id        = Path(batch[7]).stem

        shape_dir = out_dir / f'shape_{rank:03d}_{shape_id}'
        shape_dir.mkdir(exist_ok=True)

        with torch.no_grad():
            lat_a = model_encode(model_a, surface, surface_normals, use_normals_a)
            lat_b = model_encode(model_b, surface, surface_normals, use_normals_b)

        mesh_a = extract_mesh(query_sdf_grid(model_a, lat_a, resolution, device), resolution)
        mesh_b = extract_mesh(query_sdf_grid(model_b, lat_b, resolution, device), resolution)

        if mesh_a is not None:
            mesh_a.export(str(shape_dir / f'{label_a}.ply'))
        if mesh_b is not None:
            mesh_b.export(str(shape_dir / f'{label_b}.ply'))

        gt_cloud = trimesh.PointCloud(gt_pts)
        gt_cloud.export(str(shape_dir / 'gt.ply'))

        render_comparison(gt_pts, mesh_a, mesh_b,
                          str(shape_dir / 'comparison.png'), shape_id,
                          label_a=label_a, label_b=label_b)

    # ── Summary grid ─────────────────────────────────────────────────────────
    summary_shapes = min(8, len(indices))
    n_cols = 3
    n_rows = summary_shapes
    fig = plt.figure(figsize=(n_cols * 3, n_rows * 3))
    fig.suptitle(f'GT  |  {label_a}  |  {label_b}   (MC {resolution}^3)',
                 fontsize=11)

    for rank in range(summary_shapes):
        idx   = indices[rank]
        batch = dataset[idx]
        surface         = batch[2].unsqueeze(0).to(device)
        gt_pts          = batch[3].numpy()
        surface_normals = batch[4].unsqueeze(0).to(device)
        shape_id        = Path(batch[7]).stem

        with torch.no_grad():
            lat_a = model_encode(model_a, surface, surface_normals, use_normals_a)
            lat_b = model_encode(model_b, surface, surface_normals, use_normals_b)

        mesh_a = extract_mesh(query_sdf_grid(model_a, lat_a, resolution, device), resolution)
        mesh_b = extract_mesh(query_sdf_grid(model_b, lat_b, resolution, device), resolution)
        pts_a  = mesh_to_pts(mesh_a)
        pts_b  = mesh_to_pts(mesh_b)

        elev, azim = 25, 60
        for col, (pts, color) in enumerate([(gt_pts, '#2196F3'),
                                             (pts_a,  '#F44336'),
                                             (pts_b,  '#4CAF50')]):
            ax = fig.add_subplot(n_rows, n_cols, rank * n_cols + col + 1,
                                 projection='3d')
            if rank == 0:
                ax.set_title(['GT', label_a, label_b][col], fontsize=9)
            if col == 0:
                ax.set_ylabel(shape_id[:12], fontsize=6, labelpad=-10)
            if pts is None:
                ax.text(0, 0, 0, 'no mesh', ha='center', fontsize=7)
            else:
                scatter3d(ax, pts, color)
            ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()
    summary_path = out_dir / 'summary.png'
    fig.savefig(str(summary_path), dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'\nDone. Individual PNGs + PLYs in: {out_dir}/')
    print(f'Summary grid: {summary_path}')


if __name__ == '__main__':
    main()
