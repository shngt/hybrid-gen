"""Save side-by-side mesh comparisons: SDF-only vs Both decoders.

For each selected val shape:
  - Extracts marching-cubes mesh from pointnet_sdf (ep499) and pointnet_both (ep499)
  - Saves .ply meshes
  - Renders a side-by-side PNG (3 viewpoints × 2 models + GT point cloud)

Output layout:
  output/comparison/
    shape_000/  sdf.ply  both.ply  comparison.png
    shape_001/  ...
    ...

Usage:
    python visualize_comparison.py [--n_shapes 12] [--resolution 128] [--seed 0]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import models as model_registry
from utils.config import load_config
from utils.shapenet import ShapeNet


# ── Helpers (shared with evaluate_mesh.py) ────────────────────────────────────

def build_grid(resolution, device):
    lin = torch.linspace(-1.0, 1.0, resolution, device=device)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)
    return grid.reshape(-1, 3)


def query_sdf_grid(model, latent, resolution, device, chunk=100_000):
    grid_pts = build_grid(resolution, device)
    sdf_vals = []
    with torch.no_grad():
        for i in range(0, grid_pts.shape[0], chunk):
            q   = grid_pts[i:i+chunk].unsqueeze(0)
            lat = latent.unsqueeze(0)
            sdf_vals.append(model.sdf_decoder(lat, q).squeeze(0))
    sdf = torch.cat(sdf_vals).reshape(resolution, resolution, resolution)
    return sdf.cpu().numpy()


def extract_mesh(sdf_vol, resolution):
    if sdf_vol.min() >= 0 or sdf_vol.max() <= 0:
        return None
    verts, faces, _, _ = marching_cubes(sdf_vol, level=0.0)
    verts = verts / (resolution - 1) * 2.0 - 1.0
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def load_model(config_path, resume, device):
    cfg = load_config(config_path)
    model = model_registry.__dict__[cfg.model.arch](
        pc_size=cfg.model.point_cloud_size,
        num_pc_points=cfg.decoder.num_pc_points,
        use_checkpoint=cfg.model.use_checkpoint,
        use_normals=cfg.model.use_normals,
        latent_dim=cfg.model.latent_dim,
        enc_dims=list(cfg.model.enc_dims),
        enc_fc_dim=cfg.model.enc_fc_dim,
        sdf_hidden_dim=cfg.model.sdf_hidden_dim,
        n_sdf_layers=cfg.model.n_sdf_layers,
        sdf_dropout=cfg.model.sdf_dropout,
        sdf_skip_layer=cfg.model.sdf_skip_layer,
        pc_hidden_dim=cfg.model.pc_hidden_dim,
    ).to(device)
    model.eval()
    ckpt  = torch.load(resume, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    model.load_state_dict(state, strict=True)
    return model


# ── Rendering ─────────────────────────────────────────────────────────────────

VIEWS = [
    (30,  45),   # front-ish
    (20, 135),   # side
    (60,  90),   # top-ish
]


def scatter3d(ax, pts, color, alpha=0.3, s=0.3):
    ax.scatter(pts[:, 0], pts[:, 2], pts[:, 1],
               c=color, s=s, alpha=alpha, rasterized=True)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect([1, 1, 1])


def mesh_to_pts(mesh, n=4096):
    if mesh is None or len(mesh.faces) == 0:
        return None
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    return pts.astype(np.float32)


def render_comparison(gt_pts, sdf_mesh, both_mesh, out_png, shape_id):
    """3 viewpoints × 3 columns (GT / SDF / Both)."""
    sdf_pts  = mesh_to_pts(sdf_mesh)
    both_pts = mesh_to_pts(both_mesh)

    n_rows, n_cols = len(VIEWS), 3
    fig = plt.figure(figsize=(n_cols * 3, n_rows * 3))
    fig.suptitle(f'Shape {shape_id}', fontsize=10, y=1.01)

    col_titles = ['GT surface', 'SDF-only (ep499)', 'Both (ep499)']
    col_data   = [gt_pts,       sdf_pts,             both_pts]
    col_colors = ['#2196F3',    '#F44336',            '#4CAF50']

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


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_shapes',   type=int,   default=12)
    parser.add_argument('--resolution', type=int,   default=128)
    parser.add_argument('--seed',       type=int,   default=42)
    parser.add_argument('--data_folder', default='../data/shapenet_npz')
    parser.add_argument('--sdf_ckpt',   default='output/ae/pointnet_sdf/checkpoint-499.pth')
    parser.add_argument('--both_ckpt',  default='output/ae/pointnet_both/checkpoint-499.pth')
    parser.add_argument('--out_dir',    default='output/comparison')
    args = parser.parse_args()

    device  = torch.device('cuda')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Loading models...')
    model_sdf  = load_model('configs/pointnet_sdf.yaml',  args.sdf_ckpt,  device)
    model_both = load_model('configs/pointnet_both.yaml', args.both_ckpt, device)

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

    print(f'Rendering {len(indices)} shapes at {args.resolution}³...')

    for rank, idx in enumerate(tqdm(indices)):
        batch    = dataset[idx]
        surface  = batch[2].unsqueeze(0).to(device)   # [1, N, 3]
        gt_pts   = batch[3].numpy()                    # [4096, 3]
        shape_id = Path(batch[6]).stem

        shape_dir = out_dir / f'shape_{rank:03d}_{shape_id}'
        shape_dir.mkdir(exist_ok=True)

        with torch.no_grad():
            lat_sdf  = model_sdf.encoder(surface)
            lat_both = model_both.encoder(surface)

        # SDF-only mesh
        sdf_vol  = query_sdf_grid(model_sdf,  lat_sdf[0],  args.resolution, device)
        sdf_mesh = extract_mesh(sdf_vol, args.resolution)

        # Both mesh
        both_vol  = query_sdf_grid(model_both, lat_both[0], args.resolution, device)
        both_mesh = extract_mesh(both_vol, args.resolution)

        # Save meshes
        if sdf_mesh is not None:
            sdf_mesh.export(str(shape_dir / 'sdf.ply'))
        if both_mesh is not None:
            both_mesh.export(str(shape_dir / 'both.ply'))

        # Save GT surface points as ply for convenience
        gt_cloud = trimesh.PointCloud(gt_pts)
        gt_cloud.export(str(shape_dir / 'gt.ply'))

        # Render PNG
        render_comparison(gt_pts, sdf_mesh, both_mesh,
                          str(shape_dir / 'comparison.png'), shape_id)

    # Also save a single summary grid (first 6 shapes)
    summary_shapes = min(6, len(indices))
    n_cols = 3
    n_rows = summary_shapes
    fig = plt.figure(figsize=(n_cols * 3, n_rows * 3))
    fig.suptitle('GT  |  SDF-only  |  Both   (ep 499, MC 128³)', fontsize=11)

    for rank in range(summary_shapes):
        idx      = indices[rank]
        batch    = dataset[idx]
        surface  = batch[2].unsqueeze(0).to(device)
        gt_pts   = batch[3].numpy()
        shape_id = Path(batch[6]).stem

        with torch.no_grad():
            lat_sdf  = model_sdf.encoder(surface)
            lat_both = model_both.encoder(surface)

        sdf_vol   = query_sdf_grid(model_sdf,  lat_sdf[0],  args.resolution, device)
        both_vol  = query_sdf_grid(model_both, lat_both[0], args.resolution, device)
        sdf_mesh  = extract_mesh(sdf_vol,  args.resolution)
        both_mesh = extract_mesh(both_vol, args.resolution)
        sdf_pts   = mesh_to_pts(sdf_mesh)
        both_pts  = mesh_to_pts(both_mesh)

        elev, azim = 25, 60
        for col, (pts, color) in enumerate([(gt_pts,   '#2196F3'),
                                             (sdf_pts,  '#F44336'),
                                             (both_pts, '#4CAF50')]):
            ax = fig.add_subplot(n_rows, n_cols, rank * n_cols + col + 1,
                                 projection='3d')
            if rank == 0:
                ax.set_title(['GT', 'SDF-only', 'Both'][col], fontsize=9)
            ax.set_ylabel(shape_id[:12], fontsize=6, labelpad=-10) if col == 0 else None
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
