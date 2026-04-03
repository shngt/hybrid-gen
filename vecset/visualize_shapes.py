"""Visualize specific shapes where joint training helps (or hurts).

Loads per-shape CSV, finds interesting cases, renders GT + single + joint
reconstructions as side-by-side 3D point cloud images.

Usage:
    python visualize_shapes.py [--top_k 8] [--model joint_crosscons_ramp] [--resolution 128]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_mesh import query_sdf_grid, extract_mesh, sample_mesh_points, chamfer
from utils.config import load_config
from utils.model_builder import build_model, load_checkpoint, encode as model_encode

BASE_DIR = Path(__file__).parent / 'output' / 'ae'
CSV_PATH = BASE_DIR / 'per_shape_chamfer.csv'
VIS_DIR = BASE_DIR / 'analysis' / 'shape_vis'

MODELS = {
    'pc_only':                   {'dir': 'pointnet_pc_1k',                          'sdf': False, 'pc': True},
    'sdf_only':                  {'dir': 'pointnet_sdf_1k',                         'sdf': True,  'pc': False},
    'joint_surfel':              {'dir': 'pointnet_both_surfel_1k',                 'sdf': True,  'pc': True},
    'joint_crosscons_ramp':      {'dir': 'pointnet_both_surfel_crosscons_ramp',     'sdf': True,  'pc': True},
    'joint_crosscons_unified':   {'dir': 'pointnet_both_surfel_crosscons_unified',  'sdf': True,  'pc': True},
    'joint_voxel':               {'dir': 'pointnet_both_surfel_voxel',              'sdf': True,  'pc': True},
    'joint_nosurfel':            {'dir': 'pointnet_both',                           'sdf': True,  'pc': True},
}


def load_model_for_eval(model_name, device):
    """Load a model ready for inference."""
    info = MODELS[model_name]
    output_dir = BASE_DIR / info['dir']
    config_path = output_dir / 'config.yaml'
    ckpt_path = output_dir / 'checkpoint-999.pth'

    cfg = load_config(str(config_path))
    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')

    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, str(ckpt_path))
    return model, cfg


def load_shape_data(npz_path, seed=42):
    """Load GT surface points and encoder input for a shape."""
    rng = np.random.default_rng(seed)
    with np.load(npz_path) as d:
        surface = d['surface_points']
        surface_normals = d['surface_normals']
    gt_ind = rng.choice(surface.shape[0], 8192, replace=False)
    gt_pc = surface[gt_ind].astype(np.float32)
    enc_ind = rng.choice(surface.shape[0], 8192, replace=False)
    enc_surface = surface[enc_ind].astype(np.float32)
    enc_normals = surface_normals[enc_ind].astype(np.float32)
    return gt_pc, enc_surface, enc_normals


def reconstruct_shape(model, cfg, enc_surface, enc_normals, device,
                      do_sdf=True, do_pc=True, resolution=128, n_points=8192):
    """Get reconstructions from a model for one shape."""
    surface_t = torch.from_numpy(enc_surface).unsqueeze(0).to(device)
    normals_t = torch.from_numpy(enc_normals).unsqueeze(0).to(device)
    use_normals = cfg.model.use_normals

    with torch.no_grad():
        latent = model_encode(model, surface_t, normals_t, use_normals)

    result = {}
    if do_pc and hasattr(model, 'pc_decoder') and model.pc_decoder is not None:
        pc_out = model.pc_decoder(latent).squeeze(0).detach().cpu().numpy()
        result['pc'] = pc_out[:, :3]

    if do_sdf:
        sdf_vol = query_sdf_grid(model, latent, resolution, device)
        mesh = extract_mesh(sdf_vol, resolution)
        if mesh is not None and len(mesh.faces) > 0:
            result['sdf_mesh'] = mesh
            result['sdf_pts'] = sample_mesh_points(mesh, n_points)
        else:
            result['sdf_mesh'] = None
            result['sdf_pts'] = None

    return result


# Canonical views: (elevation, azimuth) pairs
VIEWS = [
    (20, 135),   # 3/4 front
    (20, 225),   # 3/4 back
    (0, 0),      # front
]
VIEW_LABELS = ['3/4 front', '3/4 back', 'front']


def _project_2d(pts, elev_deg, azim_deg):
    """Project 3D points to 2D using the same rotation as matplotlib's view_init.

    Returns (N, 2) array in a right-handed screen frame.
    """
    elev = np.radians(elev_deg)
    azim = np.radians(azim_deg)
    # Rotation: azimuth around Z, then elevation tilt
    ce, se = np.cos(elev), np.sin(elev)
    ca, sa = np.cos(azim), np.sin(azim)
    # Camera axes (right, up) in world coords
    right = np.array([-sa, ca, 0.0])
    up = np.array([-se * ca, -se * sa, ce])
    x = pts @ right
    y = pts @ up
    return np.stack([x, y], axis=-1)


def render_pointcloud_2d(ax, pts, color='steelblue', elev=20, azim=135,
                         point_size=0.4, alpha=0.6):
    """Render a point cloud as a 2D scatter with depth-based shading."""
    if pts is None:
        ax.text(0.5, 0.5, 'FAILED', ha='center', va='center',
                transform=ax.transAxes, fontsize=14, color='red')
        ax.set_aspect('equal')
        ax.axis('off')
        return

    if len(pts) > 4096:
        idx = np.random.default_rng(0).choice(len(pts), 4096, replace=False)
        pts = pts[idx]

    proj = _project_2d(pts, elev, azim)

    # Depth for shading (along the "into screen" axis)
    azim_r, elev_r = np.radians(azim), np.radians(elev)
    forward = np.array([np.cos(elev_r) * np.cos(azim_r),
                        np.cos(elev_r) * np.sin(azim_r),
                        np.sin(elev_r)])
    depth = pts @ forward
    # Normalize depth to [0.3, 1.0] for alpha modulation
    d_min, d_max = depth.min(), depth.max()
    if d_max - d_min > 1e-8:
        depth_norm = 0.3 + 0.7 * (depth - d_min) / (d_max - d_min)
    else:
        depth_norm = np.full_like(depth, 0.65)

    # Sort back-to-front so near points draw on top
    order = np.argsort(-depth)
    proj = proj[order]
    depth_norm = depth_norm[order]

    import matplotlib.colors as mcolors
    base_rgb = np.array(mcolors.to_rgb(color))
    colors = depth_norm[:, None] * base_rgb[None, :]

    ax.scatter(proj[:, 0], proj[:, 1], s=point_size, c=colors, alpha=alpha,
               edgecolors='none', rasterized=True)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal')
    ax.axis('off')


def make_comparison_grid(shapes_info, single_model_name, joint_model_name,
                         decoder_type, device, resolution=128, tag=''):
    """Render a grid with multi-view 2D projections.

    Layout: rows = shapes, column groups = [GT, single, joint],
            each group has len(VIEWS) sub-columns for different viewpoints.

    shapes_info: list of (npz_path, single_cd, joint_cd, delta)
    """
    n_shapes = len(shapes_info)
    n_views = len(VIEWS)
    n_cols = 3 * n_views  # GT views + single views + joint views

    single_model, single_cfg = load_model_for_eval(single_model_name, device)
    joint_model, joint_cfg = load_model_for_eval(joint_model_name, device)

    fig, axes = plt.subplots(n_shapes, n_cols,
                             figsize=(2.2 * n_cols, 2.5 * n_shapes),
                             squeeze=False)

    # Column group headers
    group_labels = ['Ground Truth', single_model_name, joint_model_name]
    group_colors = ['forestgreen', 'steelblue', 'coral']

    for row, (npz_path, single_cd, joint_cd, delta) in enumerate(shapes_info):
        gt_pc, enc_surface, enc_normals = load_shape_data(npz_path)
        shape_id = Path(npz_path).stem[:12]

        single_info = MODELS[single_model_name]
        joint_info = MODELS[joint_model_name]

        single_recon = reconstruct_shape(
            single_model, single_cfg, enc_surface, enc_normals, device,
            do_sdf=single_info['sdf'] and decoder_type == 'sdf',
            do_pc=single_info['pc'] and decoder_type == 'pc',
            resolution=resolution,
        )
        joint_recon = reconstruct_shape(
            joint_model, joint_cfg, enc_surface, enc_normals, device,
            do_sdf=joint_info['sdf'] and decoder_type == 'sdf',
            do_pc=joint_info['pc'] and decoder_type == 'pc',
            resolution=resolution,
        )

        single_pts = single_recon.get(decoder_type if decoder_type == 'pc' else 'sdf_pts')
        joint_pts = joint_recon.get(decoder_type if decoder_type == 'pc' else 'sdf_pts')

        all_pts = [gt_pc, single_pts, joint_pts]

        for group_idx, (pts, color) in enumerate(zip(all_pts, group_colors)):
            for v, (elev, azim) in enumerate(VIEWS):
                col = group_idx * n_views + v
                ax = axes[row, col]
                render_pointcloud_2d(ax, pts, color=color, elev=elev, azim=azim)

                # Column headers on first row
                if row == 0:
                    if v == n_views // 2:
                        header = group_labels[group_idx]
                        if group_idx == 1:
                            header += f'\nCD={single_cd:.2f}'
                        elif group_idx == 2:
                            header += f'\nCD={joint_cd:.2f}'
                        ax.set_title(header, fontsize=8, fontweight='bold', color=color)
                    else:
                        if group_idx == 1 and v == 0:
                            ax.set_title(f'CD={single_cd:.2f}', fontsize=7, color='gray')
                        elif group_idx == 2 and v == 0:
                            ax.set_title(f'CD={joint_cd:.2f}', fontsize=7, color='gray')
                else:
                    # Show CD on leftmost view of each model group
                    if v == 0 and group_idx == 1:
                        ax.set_title(f'CD={single_cd:.2f}', fontsize=7, color='gray')
                    elif v == 0 and group_idx == 2:
                        ax.set_title(f'CD={joint_cd:.2f}', fontsize=7, color='gray')

        # Row label on the left
        improve_pct = delta / single_cd * 100 if single_cd > 0 else 0
        delta_color = 'green' if delta > 0 else 'red'
        axes[row, 0].set_ylabel(f'{shape_id}\nΔ={delta:+.1f} ({improve_pct:+.0f}%)',
                                fontsize=7, color=delta_color, rotation=0,
                                labelpad=60, va='center')

    # Visual separators between groups (add vertical lines)
    for group_idx in range(1, 3):
        col = group_idx * n_views
        for row in range(n_shapes):
            ax = axes[row, col]
            # Draw a line on the left edge
            ax.axvline(x=-1.15, color='lightgray', linewidth=2,
                       clip_on=False, zorder=-1)

    fig.suptitle(f'{decoder_type.upper()} Decoder: {single_model_name} → {joint_model_name} '
                 f'({tag})', fontsize=12, y=1.01)
    fig.tight_layout(w_pad=0.3, h_pad=0.8)

    del single_model, joint_model
    torch.cuda.empty_cache()
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--top_k', type=int, default=8, help='Number of shapes per category')
    parser.add_argument('--joint_model', default='joint_crosscons_ramp',
                        help='Joint model to compare against single')
    parser.add_argument('--resolution', type=int, default=128)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    # Load per-shape data
    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=['chamfer_distance'])
    df['col'] = df['model_name'] + '/' + df['decoder_type']
    wide = df.pivot(index='shape_path', columns='col', values='chamfer_distance')

    jm = args.joint_model
    k = args.top_k

    # ── 1. Print shape-level improvement tables ──────────────────────────────
    for decoder_type, single_model in [('sdf', 'sdf_only'), ('pc', 'pc_only')]:
        single_col = f'{single_model}/{decoder_type}'
        joint_col = f'{jm}/{decoder_type}'
        if single_col not in wide.columns or joint_col not in wide.columns:
            continue

        sub = wide[[single_col, joint_col]].dropna()
        sub['delta'] = sub[single_col] - sub[joint_col]
        sub['pct'] = sub['delta'] / sub[single_col] * 100

        # Sort by improvement
        top_improved = sub.nlargest(k * 2, 'delta')  # extra for table
        top_degraded = sub.nsmallest(k, 'delta')

        print(f"\n{'='*90}")
        print(f"{decoder_type.upper()} DECODER: {single_model} → {jm}")
        print(f"{'='*90}")

        print(f"\nTop {len(top_improved)} MOST IMPROVED shapes:")
        print(f"{'Shape ID':>50s} {'Single':>8s} {'Joint':>8s} {'Δ':>8s} {'%':>8s}")
        print("-" * 86)
        for path, row in top_improved.iterrows():
            sid = Path(path).stem
            print(f"{sid:>50s} {row[single_col]:8.2f} {row[joint_col]:8.2f} "
                  f"{row['delta']:+8.2f} {row['pct']:+7.1f}%")

        print(f"\nTop {len(top_degraded)} MOST DEGRADED shapes:")
        print(f"{'Shape ID':>50s} {'Single':>8s} {'Joint':>8s} {'Δ':>8s} {'%':>8s}")
        print("-" * 86)
        for path, row in top_degraded.iterrows():
            sid = Path(path).stem
            print(f"{sid:>50s} {row[single_col]:8.2f} {row[joint_col]:8.2f} "
                  f"{row['delta']:+8.2f} {row['pct']:+7.1f}%")

        # Overall stats
        n_improved = (sub['delta'] > 0).sum()
        print(f"\nOverall: {n_improved}/{len(sub)} shapes improved ({n_improved/len(sub)*100:.1f}%), "
              f"mean Δ = {sub['delta'].mean():.3f}, median Δ = {sub['delta'].median():.3f}")

    # ── 2. Render comparison grids ───────────────────────────────────────────
    for decoder_type, single_model in [('sdf', 'sdf_only'), ('pc', 'pc_only')]:
        single_col = f'{single_model}/{decoder_type}'
        joint_col = f'{jm}/{decoder_type}'
        if single_col not in wide.columns or joint_col not in wide.columns:
            continue

        sub = wide[[single_col, joint_col]].dropna()
        sub['delta'] = sub[single_col] - sub[joint_col]

        # Top improved
        top = sub.nlargest(k, 'delta')
        shapes_info = [(path, row[single_col], row[joint_col], row['delta'])
                       for path, row in top.iterrows()]
        print(f"\nRendering {decoder_type.upper()} most improved shapes...")
        fig = make_comparison_grid(shapes_info, single_model, jm, decoder_type,
                                   device, args.resolution, tag='most improved')
        fig.savefig(VIS_DIR / f'{decoder_type}_most_improved.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved {decoder_type}_most_improved.png")

        # Top degraded (if any)
        bot = sub.nsmallest(k, 'delta')
        bot = bot[bot['delta'] < 0]  # only actual degradations
        if len(bot) > 0:
            shapes_info = [(path, row[single_col], row[joint_col], row['delta'])
                           for path, row in bot.iterrows()]
            print(f"Rendering {decoder_type.upper()} most degraded shapes...")
            fig = make_comparison_grid(shapes_info, single_model, jm, decoder_type,
                                       device, args.resolution, tag='most degraded')
            fig.savefig(VIS_DIR / f'{decoder_type}_most_degraded.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f"  Saved {decoder_type}_most_degraded.png")

        # Shapes where SDF-only completely fails but joint succeeds
        if decoder_type == 'sdf':
            rescue = sub[(sub[single_col] > 50) & (sub[joint_col] < 10)]
            rescue = rescue.sort_values(single_col, ascending=False).head(k)
            if len(rescue) > 0:
                shapes_info = [(path, row[single_col], row[joint_col], row['delta'])
                               for path, row in rescue.iterrows()]
                print(f"Rendering SDF 'rescued' shapes (single>50, joint<10)...")
                fig = make_comparison_grid(shapes_info, single_model, jm, decoder_type,
                                           device, args.resolution, tag='rescued from failure')
                fig.savefig(VIS_DIR / f'sdf_rescued.png', dpi=150, bbox_inches='tight')
                plt.close(fig)
                print(f"  Saved sdf_rescued.png")

    print(f"\nAll visualizations saved to {VIS_DIR}/")


if __name__ == '__main__':
    main()
