"""
Preprocess ShapeNet meshes into .npz format for VecSetX training.

For each mesh:
  1. Load with trimesh
  2. Make watertight with point_cloud_utils
  3. Box-normalize to [-0.9, 0.9]^3
  4. Sample surface, volume, and near-surface points
  5. Compute SDF values
  6. Save as .npz

Usage:
    python preprocess_shapenet.py \
        --shapenet_root /path/to/ShapeNetCore.v2 \
        --output_dir /path/to/output \
        --category 03001627 \
        --num_workers 8

CSV files (train.csv / val.csv) are written alongside the .npz files.
The CSV format expected by the dataset loader is:
    category_id, model_id, label
"""

import os
import argparse
import csv
import random
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import trimesh
import point_cloud_utils as pcu
from tqdm import tqdm


CHAIR_CATEGORY = "03001627"

N_SURFACE = 125_000   # surface samples (also used for near-surface base)
N_VOL     = 250_000   # uniform volume samples
N_NEAR    = 250_000   # near-surface samples (2x N_SURFACE, two jitter scales)
OCC_RESOLUTIONS = [64, 128]  # occupancy grid resolutions to precompute


def _compute_occ_and_sdf_grid(vw, fw, resolution):
    """Compute binary occupancy grid and float SDF grid by querying signed distance
    on a regular grid against the watertight mesh.

    Returns:
        occ: [R, R, R] uint8, (sdf <= 0)
        sdf: [R, R, R] float32, signed distance from mesh
    """
    lin = np.linspace(-1.0, 1.0, resolution, dtype=np.float32)
    grid = np.stack(np.meshgrid(lin, lin, lin, indexing='ij'), axis=-1).reshape(-1, 3)
    sdf, _, _ = pcu.signed_distance_to_mesh(grid, vw, fw)
    sdf = sdf.astype(np.float32).reshape(resolution, resolution, resolution)
    occ = (sdf <= 0).astype(np.uint8)
    return occ, sdf


def _compute_occ_grid(vw, fw, resolution):
    """Backward-compat wrapper: return occupancy grid only."""
    occ, _ = _compute_occ_and_sdf_grid(vw, fw, resolution)
    return occ


def process_one(mesh_path: str, save_path: str) -> bool:
    try:
        mesh = trimesh.load(mesh_path, skip_materials=True, process=True, force='mesh')
        v, f = np.array(mesh.vertices, dtype=np.float64), np.array(mesh.faces, dtype=np.int32)

        # Make watertight
        vw, fw = pcu.make_mesh_watertight(v, f, resolution=50_000)

        # Box-normalize to [-0.9, 0.9]^3
        shifts = (vw.max(axis=0) + vw.min(axis=0)) / 2
        vw -= shifts
        scale = (1.0 / np.abs(vw).max()) * 0.99
        vw = (vw * scale).astype(np.float32)

        # Surface points + normals
        fid, bc = pcu.sample_mesh_random(vw, fw, N_SURFACE)
        surface_points  = pcu.interpolate_barycentric_coords(fw, fid, bc, vw)
        vertex_normals  = pcu.estimate_mesh_vertex_normals(vw, fw)
        surface_normals = pcu.interpolate_barycentric_coords(fw, fid, bc, vertex_normals)
        norms = np.linalg.norm(surface_normals, axis=1, keepdims=True)
        surface_normals = (surface_normals / (norms + 1e-8)).astype(np.float32)

        # Volume points (uniform in [-1, 1]^3)
        vol_points = (np.random.rand(N_VOL, 3) * 2 - 1).astype(np.float32)

        # Near-surface points (jittered at two scales)
        near_points = np.concatenate([
            surface_points + np.random.normal(scale=0.005, size=(N_SURFACE, 3)),
            surface_points + np.random.normal(scale=0.05,  size=(N_SURFACE, 3)),
        ]).astype(np.float32)

        # SDF values
        vol_sdf,  _, _ = pcu.signed_distance_to_mesh(vol_points,  vw, fw)
        near_sdf, _, _ = pcu.signed_distance_to_mesh(near_points, vw, fw)

        # Occupancy + SDF grids — query mesh SDF once, keep both binary and float
        grid_arrays = {}
        for res in OCC_RESOLUTIONS:
            occ, sdf_g = _compute_occ_and_sdf_grid(vw, fw, res)
            grid_arrays[f'occ_grid_{res}'] = occ
            grid_arrays[f'sdf_grid_{res}'] = sdf_g

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(save_path,
                 vol_points=vol_points,
                 vol_sdf=vol_sdf.astype(np.float32),
                 near_points=near_points,
                 near_sdf=near_sdf.astype(np.float32),
                 surface_points=surface_points.astype(np.float32),
                 surface_normals=surface_normals,
                 **grid_arrays)
        return True
    except Exception:
        print(f"[WARN] Failed: {mesh_path}")
        traceback.print_exc()
        return False


def patch_occ_one(args_tuple) -> str:
    """Add occupancy and/or SDF grids to an existing NPZ by recomputing from the mesh.

    args_tuple = (npz_path, mesh_path, resolutions, force, want_occ, want_sdf)
    """
    npz_path, mesh_path, resolutions, force, want_occ, want_sdf = args_tuple
    try:
        with np.load(npz_path) as d:
            existing = set(d.files)
            needed = []
            for r in resolutions:
                miss_occ = want_occ and (force or f'occ_grid_{r}' not in existing)
                miss_sdf = want_sdf and (force or f'sdf_grid_{r}' not in existing)
                if miss_occ or miss_sdf:
                    needed.append((r, miss_occ, miss_sdf))
            if not needed:
                return None
            arrays = {k: d[k] for k in d.files}

        mesh = trimesh.load(mesh_path, skip_materials=True, process=True, force='mesh')
        v, f = np.array(mesh.vertices, dtype=np.float64), np.array(mesh.faces, dtype=np.int32)
        vw, fw = pcu.make_mesh_watertight(v, f, resolution=50_000)
        shifts = (vw.max(axis=0) + vw.min(axis=0)) / 2
        vw -= shifts
        scale = (1.0 / np.abs(vw).max()) * 0.9
        vw = (vw * scale).astype(np.float32)

        touched = []
        for res, miss_occ, miss_sdf in needed:
            occ, sdf_g = _compute_occ_and_sdf_grid(vw, fw, res)
            if miss_occ:
                arrays[f'occ_grid_{res}'] = occ
                touched.append(f'occ_{res}')
            if miss_sdf:
                arrays[f'sdf_grid_{res}'] = sdf_g
                touched.append(f'sdf_{res}')

        np.savez(npz_path, **arrays)
        return f'{Path(npz_path).stem}: patched {touched}'
    except Exception:
        print(f"[WARN] Failed patching: {npz_path}")
        traceback.print_exc()
        return None


def find_models(shapenet_root: str, category: str):
    """Return list of (model_id, mesh_path) for the given category."""
    cat_dir = Path(shapenet_root) / category
    models = []
    for model_dir in sorted(cat_dir.iterdir()):
        mesh = model_dir / "models" / "model_normalized.obj"
        if mesh.exists():
            models.append((model_dir.name, str(mesh)))
    return models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapenet_root", required=True, help="Path to ShapeNetCore.v2")
    parser.add_argument("--output_dir", required=True, help="Where to save .npz files")
    parser.add_argument("--category", default=CHAIR_CATEGORY)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patch_occ", action="store_true",
                        help="Only add occ grids to existing NPZ files (requires --shapenet_root)")
    parser.add_argument("--patch_sdf", action="store_true",
                        help="Only add sdf grids to existing NPZ files (requires --shapenet_root)")
    parser.add_argument("--force", action="store_true",
                        help="Recompute grids even if they already exist")
    parser.add_argument("--occ_resolutions", type=int, nargs='+', default=OCC_RESOLUTIONS,
                        help=f"Grid resolutions for occ/sdf patching (default: {OCC_RESOLUTIONS})")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    models = find_models(args.shapenet_root, args.category)
    print(f"Found {len(models)} models for category {args.category}")

    if args.patch_occ or args.patch_sdf:
        want_occ = bool(args.patch_occ)
        want_sdf = bool(args.patch_sdf)
        out_root = Path(args.output_dir) / args.category
        tasks = []
        for mid, mesh_path in models:
            npz_path = str(out_root / mid) + '.npz'
            if os.path.exists(npz_path):
                tasks.append((npz_path, mesh_path, args.occ_resolutions,
                              args.force, want_occ, want_sdf))
        kinds = [k for k, ok in [('occ', want_occ), ('sdf', want_sdf)] if ok]
        print(f"Patching {len(tasks)} NPZ files with {'+'.join(kinds)} grids at "
              f"resolutions {args.occ_resolutions}")
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            patched = 0
            desc = f"Patching {'+'.join(kinds)}"
            for result in tqdm(ex.map(patch_occ_one, tasks), total=len(tasks), desc=desc):
                if result:
                    patched += 1
        print(f"Patched {patched}/{len(tasks)} files")
        return

    out_root = Path(args.output_dir) / args.category
    out_root.mkdir(parents=True, exist_ok=True)

    # Process meshes in parallel
    tasks = [(mid, mesh_path, str(out_root / mid)) for mid, mesh_path in models]
    success = []

    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {ex.submit(process_one, t[1], t[2]): t[0] for t in tasks}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Preprocessing"):
            mid = futures[fut]
            if fut.result():
                success.append(mid)

    print(f"Successfully processed {len(success)}/{len(models)} models")

    # Shuffle and split
    random.shuffle(success)
    n_val = max(1, int(len(success) * args.val_fraction))
    val_ids = set(success[:n_val])
    train_ids = success[n_val:]

    def write_csv(path, ids, category):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            for mid in ids:
                w.writerow([category, mid, category])

    csv_dir = Path(args.output_dir)
    write_csv(csv_dir / f"shapenet_train_{args.category}.csv", train_ids, args.category)
    write_csv(csv_dir / f"shapenet_val_{args.category}.csv",   val_ids,   args.category)

    print(f"Train: {len(train_ids)}  Val: {len(val_ids)}")
    print(f"CSVs written to {csv_dir}/shapenet_train.csv and shapenet_val.csv")
    print(f"\nTo train, modify main_ae.py to use dataset_folder='{args.output_dir}'")
    print(f"and point the CSV reader at shapenet_train.csv / shapenet_val.csv")


if __name__ == "__main__":
    main()
