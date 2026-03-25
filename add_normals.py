"""Patch existing .npz files to add surface_normals.

For each .npz:
  1. Load existing surface_points
  2. Re-load + watertight the original mesh (same pipeline as preprocessing)
  3. Find closest point on watertight mesh for each surface point
  4. Interpolate vertex normals using barycentric coords
  5. Re-save the .npz with surface_normals added (all other arrays unchanged)

Usage:
    python add_normals.py \
        --shapenet_root /path/to/ShapeNetCore \
        --npz_dir /path/to/shapenet_npz \
        --category 03001627 \
        --num_workers 8
"""

import os
import argparse
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import trimesh
import point_cloud_utils as pcu
from tqdm import tqdm


def patch_one(mesh_path: str, npz_path: str) -> bool:
    try:
        # Skip if already patched
        with np.load(npz_path) as d:
            if 'surface_normals' in d:
                return True
            surface_points = d['surface_points'].astype(np.float64)
            # Load all other arrays to re-save unchanged
            arrays = {k: d[k] for k in d.files}

        # Re-build the watertight mesh (same pipeline as preprocess_shapenet.py)
        mesh = trimesh.load(mesh_path, skip_materials=True, process=True, force='mesh')
        v = np.array(mesh.vertices, dtype=np.float64)
        f = np.array(mesh.faces,    dtype=np.int32)

        vw, fw = pcu.make_mesh_watertight(v, f, resolution=50_000)

        # Same normalisation
        shifts = (vw.max(axis=0) + vw.min(axis=0)) / 2
        vw -= shifts
        scale = (1.0 / np.abs(vw).max()) * 0.9
        vw = (vw * scale).astype(np.float32)

        # Find closest point on watertight mesh for each surface point
        _, fid, bc = pcu.signed_distance_to_mesh(
            surface_points.astype(np.float32), vw, fw)

        # Interpolate vertex normals
        vertex_normals = pcu.estimate_mesh_vertex_normals(vw, fw)
        surface_normals = pcu.interpolate_barycentric_coords(fw, fid, bc, vertex_normals)

        # Normalise
        norms = np.linalg.norm(surface_normals, axis=1, keepdims=True)
        surface_normals = (surface_normals / (norms + 1e-8)).astype(np.float32)

        arrays['surface_normals'] = surface_normals
        np.savez(npz_path, **arrays)
        return True

    except Exception:
        print(f"[WARN] Failed: {npz_path}")
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapenet_root", required=True)
    parser.add_argument("--npz_dir",       required=True)
    parser.add_argument("--category",      default="03001627")
    parser.add_argument("--num_workers",   type=int, default=8)
    args = parser.parse_args()

    npz_root  = Path(args.npz_dir)  / args.category
    mesh_root = Path(args.shapenet_root) / args.category

    tasks = []
    for npz_file in sorted(npz_root.glob("*.npz")):
        model_id  = npz_file.stem
        mesh_path = mesh_root / model_id / "models" / "model_normalized.obj"
        if mesh_path.exists():
            tasks.append((str(mesh_path), str(npz_file)))
        else:
            print(f"[WARN] mesh not found: {mesh_path}")

    print(f"Patching {len(tasks)} .npz files with surface_normals ...")

    n_ok = 0
    with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
        futures = {ex.submit(patch_one, t[0], t[1]): t[1] for t in tasks}
        for fut in tqdm(as_completed(futures), total=len(futures)):
            if fut.result():
                n_ok += 1

    print(f"Done. {n_ok}/{len(tasks)} files patched.")


if __name__ == "__main__":
    main()
