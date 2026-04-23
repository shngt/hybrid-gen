"""Visualize a single loaded data sample from the ShapeNet dataset.

Shows all fields produced by ShapeNet.__getitem__:
  - Surface encoder input (with normals as quiver)
  - GT point cloud
  - SDF query points (coloured by value, sized by |SDF|)
  - Occ grid (middle slices in XY / XZ / YZ, plus voxel occupancy scatter)

Usage
-----
    conda activate vecset && cd vecset
    python viz/visualize_data.py --npz /path/to/shape.npz [--augment] [--out fig.png]

    # Use a random val-split shape:
    python viz/visualize_data.py --split val [--shape_idx 0] [--augment] [--out fig.png]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3d projection

# Allow running from the vecset/ directory directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.shapenet import ShapeNet


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _scatter3(ax, pts, c, cmap, vmin, vmax, s=2, alpha=0.6, title=''):
    sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                    c=c, cmap=cmap, vmin=vmin, vmax=vmax,
                    s=s, alpha=alpha)
    ax.set_title(title, fontsize=8)
    ax.set_xlabel('x', fontsize=6); ax.set_ylabel('y', fontsize=6); ax.set_zlabel('z', fontsize=6)
    ax.tick_params(labelsize=5)
    ax.set_box_aspect([1, 1, 1])
    return sc


def _equal_axis(ax, pts):
    """Set equal axis limits based on point extent."""
    lo, hi = pts.min(0), pts.max(0)
    centre = (lo + hi) / 2
    half = (hi - lo).max() / 2 * 1.1
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)


def _occ_slices(ax_xy, ax_xz, ax_yz, occ_grid):
    """Plot three mid-plane slices of an occ grid (R,R,R)."""
    R = occ_grid.shape[0]
    m = R // 2
    kw = dict(origin='lower', extent=[-1, 1, -1, 1], cmap='RdBu_r', vmin=0, vmax=1)
    ax_xy.imshow(occ_grid[:, :, m].T, **kw)
    ax_xy.set_title(f'Occ XY z={m}', fontsize=8)
    ax_xz.imshow(occ_grid[:, m, :].T, **kw)
    ax_xz.set_title(f'Occ XZ y={m}', fontsize=8)
    ax_yz.imshow(occ_grid[m, :, :].T, **kw)
    ax_yz.set_title(f'Occ YZ x={m}', fontsize=8)
    for ax in (ax_xy, ax_xz, ax_yz):
        ax.set_xlabel('axis-0', fontsize=6); ax.set_ylabel('axis-1', fontsize=6)
        ax.tick_params(labelsize=5)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def visualize(sample, save_path=None, shape_id=''):
    points, sdf, surface, gt_pc, surface_normals, gt_normals, label, npz_path, occ_grid_t, *_ = sample

    pts_np   = points.numpy()           # [N, 3]
    sdf_np   = sdf.numpy()              # [N]
    surf_np  = surface.numpy()          # [M, 3]
    snorm_np = surface_normals.numpy()  # [M, 3]
    gt_np    = gt_pc.numpy()            # [K, 3]
    has_occ  = occ_grid_t.numel() > 0
    occ_np   = occ_grid_t.numpy() if has_occ else None  # [R,R,R] binary/float

    # ---- layout -------------------------------------------------------
    n_rows = 3 if has_occ else 2
    fig = plt.figure(figsize=(18, 6 * n_rows))
    title = f"Shape: {Path(str(npz_path)).stem}  label={label}"
    if shape_id:
        title = f"[{shape_id}]  " + title
    fig.suptitle(title, fontsize=9)

    # Row 1: surface encoder input, GT PC, SDF interior/exterior
    ax1 = fig.add_subplot(n_rows, 4, 1, projection='3d')
    ax2 = fig.add_subplot(n_rows, 4, 2, projection='3d')
    ax3 = fig.add_subplot(n_rows, 4, 3, projection='3d')
    ax4 = fig.add_subplot(n_rows, 4, 4, projection='3d')

    # Surface encoder input — colour by normal z component
    nz = snorm_np[:, 2]
    sc1 = _scatter3(ax1, surf_np, nz, 'coolwarm', -1, 1, s=2,
                    title=f'Encoder surface ({surf_np.shape[0]} pts)\ncolour=normal_z')
    _equal_axis(ax1, surf_np)
    plt.colorbar(sc1, ax=ax1, shrink=0.5, pad=0.05, label='normal_z')

    # Quiver normals (subsample to 200 for readability)
    step = max(1, len(surf_np) // 200)
    s_sub = surf_np[::step]
    n_sub = snorm_np[::step]
    ax1.quiver(s_sub[:, 0], s_sub[:, 1], s_sub[:, 2],
               n_sub[:, 0], n_sub[:, 1], n_sub[:, 2],
               length=0.04, normalize=True, color='k', alpha=0.3, linewidth=0.4)

    # GT point cloud coloured by GT normal z
    gtnz = gt_normals.numpy()[:, 2]
    sc2 = _scatter3(ax2, gt_np, gtnz, 'coolwarm', -1, 1, s=2,
                    title=f'GT point cloud ({gt_np.shape[0]} pts)\ncolour=normal_z')
    _equal_axis(ax2, gt_np)
    plt.colorbar(sc2, ax=ax2, shrink=0.5, pad=0.05, label='normal_z')

    # SDF query points: interior (sdf<0) red, exterior (sdf>0) blue
    interior = sdf_np < 0
    n_int, n_ext = interior.sum(), (~interior).sum()
    ax3.scatter(pts_np[interior, 0], pts_np[interior, 1], pts_np[interior, 2],
                c='red', s=1, alpha=0.3, label=f'interior ({n_int})')
    ax3.scatter(pts_np[~interior, 0], pts_np[~interior, 1], pts_np[~interior, 2],
                c='steelblue', s=1, alpha=0.3, label=f'exterior ({n_ext})')
    ax3.set_title(f'SDF queries ({len(pts_np)} pts)\nred=interior, blue=exterior', fontsize=8)
    ax3.set_box_aspect([1, 1, 1])
    _equal_axis(ax3, pts_np)
    ax3.legend(fontsize=5, loc='upper right')
    ax3.tick_params(labelsize=5)

    # SDF query points coloured by actual SDF value (clamped)
    clamp = 0.1
    sdf_clamped = np.clip(sdf_np, -clamp, clamp)
    sc4 = _scatter3(ax4, pts_np, sdf_clamped, 'RdBu', -clamp, clamp, s=1,
                    title=f'SDF value (clamped ±{clamp})\nred=inside, blue=outside')
    _equal_axis(ax4, pts_np)
    plt.colorbar(sc4, ax=ax4, shrink=0.5, pad=0.05, label='SDF')

    # Row 2: SDF statistics and occ vs SDF surface alignment
    ax5 = fig.add_subplot(n_rows, 4, 5)
    ax6 = fig.add_subplot(n_rows, 4, 6)
    ax7 = fig.add_subplot(n_rows, 4, 7, projection='3d')
    ax8 = fig.add_subplot(n_rows, 4, 8, projection='3d')

    # SDF histogram
    ax5.hist(sdf_np, bins=60, color='gray', edgecolor='none')
    ax5.axvline(0, color='red', linewidth=1, linestyle='--', label='zero')
    ax5.set_xlabel('SDF value', fontsize=7)
    ax5.set_ylabel('count', fontsize=7)
    ax5.set_title(f'SDF histogram\nmean={sdf_np.mean():.4f}  std={sdf_np.std():.4f}', fontsize=8)
    ax5.tick_params(labelsize=6)
    ax5.legend(fontsize=6)

    # |SDF| histogram (log scale) — helps see if SDF is well-distributed near surface
    ax6.hist(np.abs(sdf_np), bins=60, color='steelblue', edgecolor='none', log=True)
    ax6.axvline(2.0 / 64, color='orange', linewidth=1, linestyle='--',
                label='1 voxel (64³)')
    ax6.set_xlabel('|SDF|', fontsize=7)
    ax6.set_ylabel('count (log)', fontsize=7)
    ax6.set_title('|SDF| histogram (log)\norange=voxel width at 64³', fontsize=8)
    ax6.tick_params(labelsize=6)
    ax6.legend(fontsize=6)

    # Near-zero SDF points (|sdf| < voxel_width) — should sit on the surface
    voxel_w = 2.0 / 64
    near_surf = np.abs(sdf_np) < voxel_w
    ax7.scatter(pts_np[near_surf, 0], pts_np[near_surf, 1], pts_np[near_surf, 2],
                c='orange', s=2, alpha=0.6)
    ax7.set_title(f'Near-surface queries |SDF|<{voxel_w:.3f}\n({near_surf.sum()} pts)', fontsize=8)
    ax7.set_box_aspect([1, 1, 1])
    _equal_axis(ax7, pts_np)
    ax7.tick_params(labelsize=5)

    # Encoder surface vs GT PC overlay
    ax8.scatter(surf_np[:, 0], surf_np[:, 1], surf_np[:, 2],
                c='tomato', s=1, alpha=0.4, label='encoder input')
    ax8.scatter(gt_np[:, 0], gt_np[:, 1], gt_np[:, 2],
                c='steelblue', s=1, alpha=0.2, label='GT PC')
    ax8.set_title('Encoder input vs GT PC\n(should overlap)', fontsize=8)
    ax8.set_box_aspect([1, 1, 1])
    all_pts = np.vstack([surf_np, gt_np])
    _equal_axis(ax8, all_pts)
    ax8.legend(fontsize=5)
    ax8.tick_params(labelsize=5)

    # Row 3 (occ, if available): 3 slices + voxel scatter
    if has_occ:
        ax9  = fig.add_subplot(n_rows, 4, 9)
        ax10 = fig.add_subplot(n_rows, 4, 10)
        ax11 = fig.add_subplot(n_rows, 4, 11)
        ax12 = fig.add_subplot(n_rows, 4, 12, projection='3d')

        _occ_slices(ax9, ax10, ax11, occ_np)

        # Occ voxel scatter: occupied voxels coloured by depth (z index)
        R = occ_np.shape[0]
        xi, yi, zi = np.where(occ_np > 0.5)
        occ_xyz = (np.stack([xi, yi, zi], axis=1).astype(float) / (R - 1)) * 2 - 1
        ax12.scatter(occ_xyz[:, 0], occ_xyz[:, 1], occ_xyz[:, 2],
                     c=occ_xyz[:, 2], cmap='viridis', s=0.5, alpha=0.5)
        ax12.set_title(f'Occupied voxels ({len(occ_xyz)} / {R}³)\ncolour=z', fontsize=8)
        ax12.set_box_aspect([1, 1, 1])
        ax12.tick_params(labelsize=5)

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    else:
        plt.savefig('/tmp/visualize_data.png', dpi=150, bbox_inches='tight')
        print("Saved to /tmp/visualize_data.png")
    plt.close()

    # Print summary stats to stdout
    print(f"\n{'='*60}")
    print(f"Shape: {Path(str(npz_path)).stem}")
    print(f"  surface (encoder): {surf_np.shape}  range [{surf_np.min():.3f}, {surf_np.max():.3f}]")
    print(f"  GT PC:             {gt_np.shape}")
    print(f"  SDF queries:       {pts_np.shape}  interior={interior.sum()}  exterior={(~interior).sum()}")
    print(f"  SDF range:         [{sdf_np.min():.4f}, {sdf_np.max():.4f}]  mean={sdf_np.mean():.4f}")
    print(f"  near-surface pts:  {near_surf.sum()}  (|SDF| < {voxel_w:.4f})")
    if has_occ:
        R = occ_np.shape[0]
        occ_rate = (occ_np > 0.5).mean()
        print(f"  occ grid:          {R}³  occupied={occ_rate*100:.1f}%")
    print(f"  normals unit:      surface mean |n|={np.linalg.norm(snorm_np, axis=1).mean():.4f}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Visualize one ShapeNet data sample')
    parser.add_argument('--npz', type=str, default=None,
                        help='Direct path to a .npz file')
    parser.add_argument('--split', type=str, default='val',
                        choices=['train', 'val'],
                        help='Dataset split (used when --npz not given)')
    parser.add_argument('--shape_idx', type=int, default=0,
                        help='Index in the split CSV')
    parser.add_argument('--data_dir', type=str,
                        default='/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz')
    parser.add_argument('--augment', action='store_true',
                        help='Apply random augmentation (axis perm + flip + rotation)')
    parser.add_argument('--occ_resolution', type=int, default=64,
                        help='Occ grid resolution to load (0 = skip)')
    parser.add_argument('--out', type=str, default=None,
                        help='Output PNG path (default: /tmp/visualize_data.png)')
    args = parser.parse_args()

    if args.npz:
        # Load a specific npz directly by constructing a one-item dataset
        import os
        fake_csv = '/tmp/_viz_single.csv'
        parts = Path(args.npz).stem
        cat_dir = Path(args.npz).parent.name
        with open(fake_csv, 'w') as f:
            f.write(f'{cat_dir},{parts},chair\n')
        ds = ShapeNet(
            split='val',  # val → near-only queries
            csv_path=fake_csv,
            dataset_folder=str(Path(args.npz).parent.parent),
            augment=False,
            occ_resolution=args.occ_resolution,
            surface_size=2048,
            gt_pc_size=8192,
            sdf_size=4096,
        )
        sample = ds[0]
        shape_id = 'direct'
    else:
        ds = ShapeNet(
            split=args.split,
            dataset_folder=args.data_dir,
            augment=args.augment,
            occ_resolution=args.occ_resolution,
            surface_size=2048,
            gt_pc_size=8192,
            sdf_size=4096,
        )
        print(f"Dataset size: {len(ds)}  |  loading index {args.shape_idx}")
        sample = ds[args.shape_idx]
        shape_id = f'{args.split}[{args.shape_idx}]'

    visualize(sample, save_path=args.out, shape_id=shape_id)


if __name__ == '__main__':
    main()
