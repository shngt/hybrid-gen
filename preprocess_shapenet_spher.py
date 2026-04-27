"""Preprocess ShapeNet meshes with sphere normalization (sdf_gen recipe).

Mirrors https://github.com/1zb/sdf_gen — specifically `preprocess/unit_sphere.py` —
and adds only the extra outputs required by our dataset loader (surface_normals).

Core recipe (identical to sdf_gen/preprocess/unit_sphere.py):
  1. trimesh.load(..., process=True, force='mesh')
  2. pcu.make_mesh_watertight(v, f, resolution=50_000, seed=0)
  3. Sphere normalize:
        shifts = (vw.max + vw.min) / 2
        vw -= shifts
        scale = 1 / max(||vw||_2)
        vw *= scale
  4. Surface sampling via interpolate_barycentric_coords
  5. Volume points sampled uniformly inside ball of radius sqrt(3):
        g = randn(N, 3); g /= ||g|| * sqrt(3); g *= rand^(1/3)
  6. Near-surface = surface + N(0, 0.005) ∪ N(0, 0.05)
  7. SDF via pcu.signed_distance_to_mesh

Extra (required by utils/shapenet.py but not in sdf_gen):
  - surface_normals: interpolated from pcu.estimate_mesh_vertex_normals

N_vol / N_near match sdf_gen exactly. Occ / SDF grids are NOT computed (not
consumed by current vecset_full_* configs; adding them would double the runtime).

Usage — single category:
    python preprocess_shapenet_spher.py --categories 03001627

Usage — all categories except chairs:
    python preprocess_shapenet_spher.py --exclude 03001627

Usage — everything (rebuild combined CSV from whatever is already done):
    python preprocess_shapenet_spher.py

Thread env vars (OMP_NUM_THREADS=1 etc.) are set inside the script to prevent
pcu/trimesh OpenMP×fork crashes when using many workers.
"""

import os

# Pin native-lib threads before any imports that load OpenMP/TBB.
# Prevents pcu/trimesh OpenMP×fork crashes with many workers.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "TBB_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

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


# Exactly match sdf_gen/preprocess/unit_sphere.py
N_VOL  = 250_000
N_NEAR = 125_000


def process_one(mesh_path: str, save_path: str, seed: int = 0) -> bool:
    try:
        if os.path.exists(save_path):
            return True

        # ---- Load ---------------------------------------------------------
        mesh = trimesh.load(mesh_path, skip_materials=True, process=True, force='mesh')
        v = np.asarray(mesh.vertices, dtype=np.float64)
        f = np.asarray(mesh.faces, dtype=np.int32)

        # ---- Watertight (sdf_gen exact) -----------------------------------
        vw, fw = pcu.make_mesh_watertight(v, f, 50_000, seed=seed)

        # ---- Sphere normalize (sdf_gen exact) -----------------------------
        shifts = (vw.max(axis=0) + vw.min(axis=0)) / 2
        vw = vw - shifts
        distances = np.linalg.norm(vw, axis=1)
        scale = 1 / np.max(distances)
        vw = vw * scale

        # ---- Surface sampling (sdf_gen exact) -----------------------------
        fid, bc = pcu.sample_mesh_random(vw, fw, N_NEAR)
        surface_points = pcu.interpolate_barycentric_coords(fw, fid, bc, vw)

        # Extra: interpolate per-vertex normals for surface_points
        vert_normals    = pcu.estimate_mesh_vertex_normals(vw, fw)
        surface_normals = pcu.interpolate_barycentric_coords(fw, fid, bc, vert_normals)
        nrm = np.linalg.norm(surface_normals, axis=1, keepdims=True)
        surface_normals = (surface_normals / (nrm + 1e-8)).astype(np.float32)

        # ---- Volume points in ball of radius sqrt(3) (sdf_gen exact) ------
        vol_points = np.random.randn(N_VOL, 3)
        vol_points = vol_points / np.linalg.norm(vol_points, axis=1)[:, None] * np.sqrt(3)
        vol_points = vol_points * np.power(np.random.rand(N_VOL), 1. / 3)[:, None]

        vol_sdf, _, _ = pcu.signed_distance_to_mesh(vol_points, vw, fw)

        # ---- Near-surface (sdf_gen exact) ---------------------------------
        near_points = np.concatenate([
            surface_points + np.random.normal(scale=0.005, size=(N_NEAR, 3)),
            surface_points + np.random.normal(scale=0.05,  size=(N_NEAR, 3)),
        ])
        near_sdf, _, _ = pcu.signed_distance_to_mesh(near_points, vw, fw)

        # ---- Save ---------------------------------------------------------
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(save_path,
                 shifts=shifts.astype(np.float32),
                 scale=np.float32(scale),
                 vol_points=vol_points.astype(np.float32),
                 vol_sdf=vol_sdf.astype(np.float32),
                 near_points=near_points.astype(np.float32),
                 near_sdf=near_sdf.astype(np.float32),
                 surface_points=surface_points.astype(np.float32),
                 surface_normals=surface_normals)
        return True
    except Exception:
        print(f"[WARN] Failed: {mesh_path}")
        traceback.print_exc()
        return False


def find_models(shapenet_root: str, category: str):
    cat_dir = Path(shapenet_root) / category
    models = []
    for model_dir in sorted(cat_dir.iterdir()):
        mesh = model_dir / "models" / "model_normalized.obj"
        if mesh.exists():
            models.append((model_dir.name, str(mesh)))
    return models


def process_category(cat, shapenet_root, output_dir, num_workers, max_passes):
    models = find_models(shapenet_root, cat)
    cat_out = Path(output_dir) / cat
    cat_out.mkdir(parents=True, exist_ok=True)
    print(f"\n[{cat}] {len(models)} models in ShapeNet")

    for attempt in range(1, max_passes + 1):
        remaining = [(mid, mp, str(cat_out / mid) + ".npz")
                     for mid, mp in models
                     if not os.path.exists(str(cat_out / mid) + ".npz")]
        if not remaining:
            break
        print(f"  [{cat}] pass {attempt}: {len(remaining)} remaining")
        done = 0
        try:
            with ProcessPoolExecutor(max_workers=num_workers) as ex:
                futures = {ex.submit(process_one, t[1], t[2]): t[0] for t in remaining}
                for fut in tqdm(as_completed(futures), total=len(futures),
                                desc=f"{cat} pass {attempt}", leave=False):
                    try:
                        if fut.result():
                            done += 1
                    except Exception:
                        pass
        except Exception as e:
            print(f"  [{cat}] pool died: {e}")
        if done == 0:
            print(f"  [{cat}] no forward progress — moving on")
            break

    ok = sum(1 for mid, _ in models if os.path.exists(str(cat_out / mid) + ".npz"))
    print(f"  [{cat}] done {ok}/{len(models)}")


def build_csvs(output_dir, val_fraction, seed):
    """Write per-category and combined train/val CSVs from whatever NPZs exist."""
    csv_dir = Path(output_dir)
    rng = random.Random(seed)
    all_train, all_val = [], []

    for cat_dir in sorted(csv_dir.iterdir()):
        if not cat_dir.is_dir() or not cat_dir.name.isdigit():
            continue
        cat = cat_dir.name
        ids = sorted(p.stem for p in cat_dir.glob("*.npz"))
        if not ids:
            continue
        rng.shuffle(ids)
        n_val = max(1, int(len(ids) * val_fraction))
        val_ids = ids[:n_val]
        train_ids = ids[n_val:]

        with open(csv_dir / f"shapenet_train_{cat}.csv", "w", newline="") as f:
            w = csv.writer(f)
            for m in train_ids:
                w.writerow([cat, m, cat])
        with open(csv_dir / f"shapenet_val_{cat}.csv", "w", newline="") as f:
            w = csv.writer(f)
            for m in val_ids:
                w.writerow([cat, m, cat])

        all_train.extend((cat, m) for m in train_ids)
        all_val.extend((cat, m) for m in val_ids)
        print(f"  {cat}: train={len(train_ids)} val={len(val_ids)}")

    rng.shuffle(all_train)
    rng.shuffle(all_val)
    with open(csv_dir / "shapenet_train.csv", "w", newline="") as f:
        w = csv.writer(f)
        for c, m in all_train:
            w.writerow([c, m, c])
    with open(csv_dir / "shapenet_val.csv", "w", newline="") as f:
        w = csv.writer(f)
        for c, m in all_val:
            w.writerow([c, m, c])

    print(f"\nCombined CSVs: train={len(all_train)} val={len(all_val)}")
    print(f"Path: {csv_dir}/shapenet_{{train,val}}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapenet_root",
                    default="/scratch/09030/shngt/3d_joint_rep/data/ShapeNetCore")
    ap.add_argument("--output_dir",
                    default="/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz_spher")
    ap.add_argument("--categories", default=None,
                    help="comma-separated category IDs to process; default = all")
    ap.add_argument("--exclude",    default=None,
                    help="comma-separated category IDs to skip (ignored if --categories given)")
    ap.add_argument("--num_workers",  type=int,   default=64)
    ap.add_argument("--val_fraction", type=float, default=0.1)
    ap.add_argument("--max_passes",   type=int,   default=15)
    ap.add_argument("--seed",         type=int,   default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    root = Path(args.shapenet_root)
    if args.categories:
        cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    else:
        skip = set(args.exclude.split(",")) if args.exclude else set()
        cats = sorted(d.name for d in root.iterdir()
                      if d.is_dir() and d.name.isdigit() and d.name not in skip)

    print(f"Processing {len(cats)} categories: {cats}")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    for cat in cats:
        process_category(cat, args.shapenet_root, args.output_dir,
                         args.num_workers, args.max_passes)

    print("\nBuilding CSVs...")
    build_csvs(args.output_dir, args.val_fraction, args.seed)


if __name__ == "__main__":
    main()
