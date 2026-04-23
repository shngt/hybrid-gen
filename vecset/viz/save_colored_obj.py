"""Save colour-coded OBJ files for a single ShapeNet data sample.

Outputs one OBJ per point-set, coloured by the chosen attribute.
OBJ vertex colours (using the non-standard `v x y z r g b` extension)
are supported by most mesh viewers (MeshLab, three.js, etc.).

Files produced in --out_dir:
  surface_normals.obj   — encoder input, RGB = normal direction (remapped to [0,1])
  gt_pc.obj             — GT point cloud, same normal colouring
  sdf_queries.obj       — SDF query points, red=interior / blue=exterior
  sdf_value.obj         — same points, colour = clamped SDF value (red→blue)
  occ_voxels.obj        — occupied voxel centres (if occ grid loaded)

Usage
-----
    conda activate vecset && cd vecset
    python viz/save_colored_obj.py --shape_idx 3 --out_dir /tmp/shape_vis/

    # Specific npz:
    python viz/save_colored_obj.py \\
        --npz /path/to/shape.npz \\
        --out_dir /tmp/shape_vis/ [--augment]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.shapenet import ShapeNet


# ---------------------------------------------------------------------------
# OBJ writer
# ---------------------------------------------------------------------------

def _cmap_turbo(t):
    """Turbo colormap approximation. t in [0,1] → (r,g,b) in [0,1]."""
    t = np.clip(t, 0.0, 1.0)
    r = (0.1357 + t * (4.5974 - t * (42.3277 - t * (130.5887 - t * (150.5666 - t * 58.1375)))))
    g = (0.0914 + t * (2.1856 + t * (4.8052 - t * (14.0195 + t * (4.2109 - t * 5.3555)))))
    b = (0.1067 + t * (2.6280 + t * (0.2124 + t * (-14.9680 + t * (25.9032 - t * 13.8780)))))
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def _coolwarm(t):
    """Blue (t=0) → white → red (t=1)."""
    t = np.clip(t, 0.0, 1.0)
    r = np.where(t >= 0.5, 1.0, 2.0 * t)
    g = 1.0 - 2.0 * np.abs(t - 0.5)
    b = np.where(t <= 0.5, 1.0, 1.0 - 2.0 * (t - 0.5))
    return np.stack([r, g, b], axis=-1)


def save_obj(path, xyz, rgb, comment=''):
    """Write a point-cloud OBJ with per-vertex colour (v x y z r g b)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    with open(path, 'w') as f:
        if comment:
            f.write(f'# {comment}\n')
        for (x, y, z), (r, g, b) in zip(xyz, rgb):
            f.write(f'v {x:.6f} {y:.6f} {z:.6f} {r:.4f} {g:.4f} {b:.4f}\n')
    print(f"  wrote {len(xyz):>7,} vertices → {path}")


# ---------------------------------------------------------------------------
# Colour recipes
# ---------------------------------------------------------------------------

def normal_to_rgb(normals):
    """Map normal vector to RGB by remapping each component [-1,1] → [0,1]."""
    return (np.asarray(normals, dtype=np.float32) * 0.5 + 0.5)


def sdf_sign_rgb(sdf):
    """Red for interior (sdf<0), steelblue for exterior (sdf>=0)."""
    interior = sdf < 0
    rgb = np.ones((len(sdf), 3), dtype=np.float32)
    rgb[interior]  = [0.85, 0.15, 0.10]   # red
    rgb[~interior] = [0.27, 0.51, 0.71]   # steelblue
    return rgb


def sdf_value_rgb(sdf, clamp=0.1):
    """SDF value mapped to coolwarm: red=inside, blue=outside."""
    t = (np.clip(sdf, -clamp, clamp) / (2 * clamp)) + 0.5  # 0=inside, 1=outside
    return _coolwarm(1.0 - t)                                # flip: red=inside


def depth_rgb(xyz, axis=2):
    """Colour by a spatial axis (default z), using turbo."""
    vals = xyz[:, axis]
    t = (vals - vals.min()) / (vals.max() - vals.min() + 1e-8)
    return _cmap_turbo(t)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def save_all(sample, out_dir, shape_id=''):
    points, sdf, surface, gt_pc, surface_normals, gt_normals, label, npz_path, occ_grid_t, *_ = sample

    pts_np   = points.numpy()
    sdf_np   = sdf.numpy()
    surf_np  = surface.numpy()
    snorm_np = surface_normals.numpy()
    gt_np    = gt_pc.numpy()
    gtnorm_np = gt_normals.numpy()
    has_occ  = occ_grid_t.numel() > 0

    stem     = Path(str(npz_path)).stem
    out_dir  = Path(out_dir) / (shape_id + '_' + stem if shape_id else stem)

    print(f"\nShape: {stem}  label={label}")
    print(f"Output dir: {out_dir}")

    # 1. Encoder surface input — coloured by normal direction
    save_obj(out_dir / 'surface_normals.obj',
             surf_np, normal_to_rgb(snorm_np),
             comment=f'Encoder input surface. RGB = (normal+1)/2. {shape_id}')

    # 2. GT point cloud — coloured by normal direction
    save_obj(out_dir / 'gt_pc_normals.obj',
             gt_np, normal_to_rgb(gtnorm_np),
             comment=f'GT point cloud. RGB = (normal+1)/2. {shape_id}')

    # 3. SDF query points — sign coloured (red=interior, blue=exterior)
    save_obj(out_dir / 'sdf_sign.obj',
             pts_np, sdf_sign_rgb(sdf_np),
             comment=f'SDF queries. red=interior(SDF<0) blue=exterior(SDF>=0). {shape_id}')

    # 4. SDF query points — value coloured
    save_obj(out_dir / 'sdf_value.obj',
             pts_np, sdf_value_rgb(sdf_np),
             comment=f'SDF queries. red=inside(-0.1) white=0 blue=outside(+0.1). {shape_id}')

    # 5. Near-surface queries only (|SDF| < 1 voxel width) — good sanity check
    voxel_w = 2.0 / 64
    near = np.abs(sdf_np) < voxel_w
    if near.sum() > 0:
        save_obj(out_dir / 'near_surface.obj',
                 pts_np[near], depth_rgb(pts_np[near]),
                 comment=f'Near-surface queries |SDF|<{voxel_w:.4f}. colour=depth. {shape_id}')

    # 6. Occ voxel centres — colour by z depth
    if has_occ:
        occ_np = occ_grid_t.numpy()
        R = occ_np.shape[0]
        xi, yi, zi = np.where(occ_np > 0.5)
        occ_xyz = (np.stack([xi, yi, zi], axis=1).astype(np.float32) / (R - 1)) * 2 - 1
        save_obj(out_dir / 'occ_voxels.obj',
                 occ_xyz, depth_rgb(occ_xyz),
                 comment=f'Occupied voxel centres ({R}^3 grid). colour=z depth. {shape_id}')

    # 7. Write a quick README
    with open(out_dir / 'README.txt', 'w') as f:
        f.write(f'Shape: {stem}\n')
        f.write(f'Label: {label}\n')
        f.write(f'Path: {npz_path}\n\n')
        f.write('Files:\n')
        f.write('  surface_normals.obj  — encoder input (2048 pts), colour=normal direction\n')
        f.write('  gt_pc_normals.obj    — GT point cloud (8192 pts), colour=normal direction\n')
        f.write('  sdf_sign.obj         — SDF query pts, red=interior / blue=exterior\n')
        f.write('  sdf_value.obj        — SDF query pts, red=inside(-0.1) → blue=outside(+0.1)\n')
        f.write('  near_surface.obj     — SDF queries within 1 voxel of surface, colour=z\n')
        if has_occ:
            f.write(f'  occ_voxels.obj       — occupied voxel centres ({R}^3), colour=z\n')
        f.write('\nView in MeshLab: File > Import Mesh, then View > Show Vertex Colors\n')
        f.write('Or drag into any three.js viewer that supports v x y z r g b OBJs.\n')


def main():
    parser = argparse.ArgumentParser(description='Save colour-coded OBJs for a ShapeNet sample')
    parser.add_argument('--npz', type=str, default=None,
                        help='Direct path to a .npz file (overrides --split/--shape_idx)')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val'])
    parser.add_argument('--shape_idx', type=int, default=0,
                        help='Index in the split CSV')
    parser.add_argument('--data_dir', type=str,
                        default='/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz')
    parser.add_argument('--augment', action='store_true',
                        help='Apply random augmentation before saving')
    parser.add_argument('--occ_resolution', type=int, default=64)
    parser.add_argument('--out_dir', type=str, default='/tmp/shape_vis',
                        help='Root output directory; a sub-folder per shape is created')
    args = parser.parse_args()

    if args.npz:
        fake_csv = '/tmp/_viz_single.csv'
        cat_dir = Path(args.npz).parent.name
        stem = Path(args.npz).stem
        with open(fake_csv, 'w') as f:
            f.write(f'{cat_dir},{stem},chair\n')
        ds = ShapeNet(
            split='val', csv_path=fake_csv,
            dataset_folder=str(Path(args.npz).parent.parent),
            augment=args.augment, occ_resolution=args.occ_resolution,
            surface_size=2048, gt_pc_size=8192, sdf_size=4096,
        )
        sample = ds[0]
        shape_id = 'direct'
    else:
        ds = ShapeNet(
            split=args.split, dataset_folder=args.data_dir,
            augment=args.augment, occ_resolution=args.occ_resolution,
            surface_size=2048, gt_pc_size=8192, sdf_size=4096,
        )
        print(f"Dataset: {len(ds)} shapes ({args.split}), loading index {args.shape_idx}")
        sample = ds[args.shape_idx]
        shape_id = f'{args.split}{args.shape_idx}'

    save_all(sample, args.out_dir, shape_id=shape_id)
    print('\nDone.')


if __name__ == '__main__':
    main()
