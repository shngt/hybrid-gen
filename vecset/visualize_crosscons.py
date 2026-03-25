"""Compare marching-cubes meshes: pointnet_both vs pointnet_both_crosscons_bidir.

For 8 randomly selected val shapes (seed=42):
  - Extracts MC meshes at resolution 128
  - Renders a comparison PNG with columns: GT | pointnet_both | crosscons_bidir

Output:
  output/comparison_crosscons/
    shape_000/  both.ply  crosscons.ply  comparison.png
    ...
    summary.png

Usage:
    python visualize_crosscons.py
"""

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


# ── Helpers ──────────────────────────────────────────────────────────────────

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


def _remap_encoder_keys(state):
    """Remap old-style encoder keys (conv1/bn1/bn4) to new-style (convs.0/bns.0/bn_fc)."""
    mapping = {}
    for i, old_idx in enumerate([1, 2, 3]):
        mapping[f'encoder.conv{old_idx}'] = f'encoder.convs.{i}'
        mapping[f'encoder.bn{old_idx}']   = f'encoder.bns.{i}'
    mapping['encoder.bn4'] = 'encoder.bn_fc'

    new_state = {}
    for k, v in state.items():
        new_k = k
        for old_prefix, new_prefix in mapping.items():
            if k.startswith(old_prefix + '.'):
                new_k = new_prefix + k[len(old_prefix):]
                break
            elif k == old_prefix:
                new_k = new_prefix
                break
        # Drop num_batches_tracked keys (not present in new BN when not needed)
        if 'num_batches_tracked' in new_k:
            continue
        new_state[new_k] = v
    return new_state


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
    # Remap old-style encoder keys if needed
    if any(k.startswith('encoder.conv1') for k in state):
        state = _remap_encoder_keys(state)
    model.load_state_dict(state, strict=False)
    return model, cfg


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


# ── Rendering ────────────────────────────────────────────────────────────────

VIEWS = [
    (30,  45),
    (20, 135),
    (60,  90),
]


def render_comparison(gt_pts, both_mesh, crosscons_mesh, out_png, shape_id):
    """3 viewpoints x 3 columns (GT / pointnet_both / crosscons_bidir)."""
    both_pts      = mesh_to_pts(both_mesh)
    crosscons_pts = mesh_to_pts(crosscons_mesh)

    n_rows, n_cols = len(VIEWS), 3
    fig = plt.figure(figsize=(n_cols * 3, n_rows * 3))
    fig.suptitle(f'Shape {shape_id}', fontsize=10, y=1.01)

    col_titles = ['GT surface', 'pointnet_both (ep499)', 'crosscons_bidir (ep499)']
    col_data   = [gt_pts,       both_pts,                 crosscons_pts]
    col_colors = ['#2196F3',    '#F44336',                '#4CAF50']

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
    seed       = 42
    n_shapes   = 8
    resolution = 128
    data_folder = '/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz'
    both_config     = 'configs/pointnet_both.yaml'
    both_ckpt       = 'output/ae/pointnet_both/checkpoint-499.pth'
    crosscons_config = 'configs/pointnet_both_crosscons_bidir.yaml'
    crosscons_ckpt   = 'output/ae/pointnet_both_crosscons_bidir/checkpoint-499.pth'
    out_dir = Path('output/comparison_crosscons')
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda')

    print('Loading models...')
    model_both, cfg_both           = load_model(both_config, both_ckpt, device)
    model_crosscons, cfg_crosscons = load_model(crosscons_config, crosscons_ckpt, device)

    use_normals_both      = cfg_both.model.use_normals       # False
    use_normals_crosscons = cfg_crosscons.model.use_normals   # True
    print(f'  pointnet_both      use_normals={use_normals_both}')
    print(f'  crosscons_bidir    use_normals={use_normals_crosscons}')

    dataset = ShapeNet(
        split='val',
        sdf_sampling=False,
        surface_sampling=True, surface_size=8192,
        gt_pc_size=4096,
        dataset_folder=data_folder,
        augment=False,
    )

    rng     = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=min(n_shapes, len(dataset)), replace=False)
    indices = sorted(indices)

    print(f'Rendering {len(indices)} shapes at {resolution}^3 ...')

    for rank, idx in enumerate(tqdm(indices)):
        # Dataset returns: (points, sdf, surface, gt_pc, surface_normals, gt_normals, label, path)
        batch = dataset[idx]
        surface         = batch[2]              # [N, 3]
        gt_pts          = batch[3].numpy()      # [4096, 3]
        surface_normals = batch[4]              # [N, 3]
        shape_id        = Path(batch[7]).stem

        shape_dir = out_dir / f'shape_{rank:03d}_{shape_id}'
        shape_dir.mkdir(exist_ok=True)

        # Encoder input for pointnet_both: surface only (3D)
        enc_input_both = surface.unsqueeze(0).to(device)        # [1, N, 3]

        # Encoder input for crosscons_bidir: surface + normals (6D)
        enc_input_crosscons = torch.cat([surface, surface_normals], dim=-1)  # [N, 6]
        enc_input_crosscons = enc_input_crosscons.unsqueeze(0).to(device)    # [1, N, 6]

        with torch.no_grad():
            lat_both      = model_both.encoder(enc_input_both)
            lat_crosscons = model_crosscons.encoder(enc_input_crosscons)

        # pointnet_both mesh
        both_vol  = query_sdf_grid(model_both, lat_both[0], resolution, device)
        both_mesh = extract_mesh(both_vol, resolution)

        # crosscons_bidir mesh
        crosscons_vol  = query_sdf_grid(model_crosscons, lat_crosscons[0], resolution, device)
        crosscons_mesh = extract_mesh(crosscons_vol, resolution)

        # Save meshes
        if both_mesh is not None:
            both_mesh.export(str(shape_dir / 'both.ply'))
        if crosscons_mesh is not None:
            crosscons_mesh.export(str(shape_dir / 'crosscons.ply'))

        # Save GT
        gt_cloud = trimesh.PointCloud(gt_pts)
        gt_cloud.export(str(shape_dir / 'gt.ply'))

        # Render per-shape PNG
        render_comparison(gt_pts, both_mesh, crosscons_mesh,
                          str(shape_dir / 'comparison.png'), shape_id)

    # ── Summary grid ─────────────────────────────────────────────────────────
    summary_shapes = min(8, len(indices))
    n_cols = 3
    n_rows = summary_shapes
    fig = plt.figure(figsize=(n_cols * 3, n_rows * 3))
    fig.suptitle('GT  |  pointnet_both  |  crosscons_bidir   (ep499, MC 128^3)',
                 fontsize=11)

    for rank in range(summary_shapes):
        idx   = indices[rank]
        batch = dataset[idx]
        surface         = batch[2]
        gt_pts          = batch[3].numpy()
        surface_normals = batch[4]
        shape_id        = Path(batch[7]).stem

        enc_input_both = surface.unsqueeze(0).to(device)
        enc_input_crosscons = torch.cat([surface, surface_normals], dim=-1).unsqueeze(0).to(device)

        with torch.no_grad():
            lat_both      = model_both.encoder(enc_input_both)
            lat_crosscons = model_crosscons.encoder(enc_input_crosscons)

        both_vol       = query_sdf_grid(model_both, lat_both[0], resolution, device)
        crosscons_vol  = query_sdf_grid(model_crosscons, lat_crosscons[0], resolution, device)
        both_mesh      = extract_mesh(both_vol, resolution)
        crosscons_mesh = extract_mesh(crosscons_vol, resolution)
        both_pts       = mesh_to_pts(both_mesh)
        crosscons_pts  = mesh_to_pts(crosscons_mesh)

        elev, azim = 25, 60
        for col, (pts, color) in enumerate([(gt_pts,        '#2196F3'),
                                             (both_pts,      '#F44336'),
                                             (crosscons_pts, '#4CAF50')]):
            ax = fig.add_subplot(n_rows, n_cols, rank * n_cols + col + 1,
                                 projection='3d')
            if rank == 0:
                ax.set_title(['GT', 'pointnet_both', 'crosscons_bidir'][col],
                             fontsize=9)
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
