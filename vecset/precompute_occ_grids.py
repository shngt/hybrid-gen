"""Add precomputed dense occupancy grids to existing NPZ files.

For each shape, builds a R³ regular grid in [-1,1]³, finds the nearest
vol_point for each grid cell, and thresholds its SDF value to get binary
occupancy (inside = 1, outside = 0). The grid is stored as a new array
'occ_grid_64' (or 'occ_grid_{R}') inside the existing .npz file.

Usage:
    python precompute_occ_grids.py [--resolution 64] [--workers 8]
"""

import argparse
import csv
import os
from pathlib import Path
from multiprocessing import Pool
from functools import partial

import numpy as np
from scipy.spatial import cKDTree


DATA_ROOT = Path('/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz')


def add_occ_to_npz(npz_path: str, resolution: int) -> str:
    """Add occupancy grid to an existing NPZ file."""
    key = f'occ_grid_{resolution}'

    # Load existing data
    with np.load(npz_path) as d:
        if key in d.files:
            return f'[SKIP] {Path(npz_path).stem}'
        arrays = {k: d[k] for k in d.files}

    vol_pts = arrays['vol_points']
    vol_sdf = arrays['vol_sdf']

    # Build regular grid and find nearest vol_point for each cell
    lin = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
    grid = np.stack(np.meshgrid(lin, lin, lin, indexing='ij'), axis=-1).reshape(-1, 3)

    tree = cKDTree(vol_pts)
    _, idx = tree.query(grid, k=1)
    occ = (vol_sdf[idx] <= 0).astype(np.uint8).reshape(resolution, resolution, resolution)

    # Re-save with the new array added
    arrays[key] = occ
    np.savez(npz_path, **arrays)

    pct = occ.mean() * 100
    return f'{Path(npz_path).stem}: {occ.sum()}/{resolution**3} occupied ({pct:.1f}%)'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resolution', type=int, default=64)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    # Collect all shapes from train + val CSVs
    npz_paths = []
    for split in ('shapenet_train.csv', 'shapenet_val.csv'):
        csv_path = DATA_ROOT / split
        if not csv_path.exists():
            continue
        with open(csv_path) as f:
            for row in csv.reader(f):
                npz_paths.append(str(DATA_ROOT / row[0] / (row[1] + '.npz')))

    print(f'Adding {args.resolution}³ occupancy grids to {len(npz_paths)} NPZ files '
          f'with {args.workers} workers...')

    fn = partial(add_occ_to_npz, resolution=args.resolution)
    with Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(fn, npz_paths)):
            if (i + 1) % 500 == 0 or i == len(npz_paths) - 1:
                print(f'  [{i+1}/{len(npz_paths)}] {result}')

    print('Done.')


if __name__ == '__main__':
    main()
