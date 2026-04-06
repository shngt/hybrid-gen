"""Per-shape Chamfer analysis + SDF field quality check.

Evaluates a model on N val shapes, prints Chamfer statistics,
identifies worst shapes, and probes SDF field quality.

Usage:
    python analysis/analyze_eval.py configs/pointnet_both_crosscons_bidir.yaml \
        data.folder=/path/to/shapenet_npz \
        resume=output/ae/pointnet_both_crosscons_bidir/checkpoint-499.pth \
        [--n_shapes 50] [--resolution 128]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode
from utils.geometry import query_sdf_grid, extract_mesh, sample_mesh_points, chamfer_l2sq


def main():
    parser = argparse.ArgumentParser(description='Per-shape Chamfer analysis + SDF field quality check.')
    parser.add_argument('config', help='Config YAML path')
    parser.add_argument('overrides', nargs='*', help='dot-notation overrides (e.g. data.folder=/path resume=/ckpt)')
    parser.add_argument('--n_shapes', type=int, default=50)
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--n_points', type=int, default=8192)
    parser.add_argument('--sdf_probe_shapes', type=int, default=5)
    args = parser.parse_args()

    N_SHAPES = args.n_shapes
    RESOLUTION = args.resolution
    N_POINTS = args.n_points
    SDF_PROBE_SHAPES = args.sdf_probe_shapes

    cfg = load_config(args.config, args.overrides)
    device = torch.device(cfg.device)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, cfg.resume)
    print(f"Loaded checkpoint: {cfg.resume}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = ShapeNet(
        split='val',
        sdf_sampling=False,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=N_POINTS,
        dataset_folder=cfg.data.folder,
        augment=False,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=4, drop_last=False)

    use_normals = cfg.model.use_normals
    decoder_mode = cfg.decoder.mode
    print(f"Evaluating first {N_SHAPES} val shapes | "
          f"decoder_mode={decoder_mode} | use_normals={use_normals} | "
          f"resolution={RESOLUTION}")

    # ── Per-shape evaluation ──────────────────────────────────────────────────
    per_shape = []  # list of (cd, path, sdf_stats_or_None)
    skipped = 0

    for i, batch in enumerate(tqdm(loader, total=N_SHAPES, desc="Evaluating")):
        if i >= N_SHAPES:
            break

        surface = batch[2].to(device)
        gt_pc   = batch[3].numpy()[0]
        surface_normals = batch[4].to(device)
        shape_path = batch[7][0]

        with torch.no_grad():
            latent = model_encode(model, surface, surface_normals, use_normals)

        # -- SDF grid --
        sdf_vol = query_sdf_grid(model, latent, RESOLUTION, device)

        # SDF field quality probe (for first few shapes)
        sdf_stats = None
        if i < SDF_PROBE_SHAPES:
            sdf_min = float(sdf_vol.min())
            sdf_max = float(sdf_vol.max())
            sign = np.sign(sdf_vol)
            sign_change_x = np.abs(np.diff(sign, axis=0)) > 0
            sign_change_y = np.abs(np.diff(sign, axis=1)) > 0
            sign_change_z = np.abs(np.diff(sign, axis=2)) > 0
            n_sign_change = int(sign_change_x.sum() + sign_change_y.sum() + sign_change_z.sum())
            total_pairs = (sign_change_x.size + sign_change_y.size + sign_change_z.size)
            frac_sign_change = n_sign_change / total_pairs
            sdf_stats = {
                'sdf_min': sdf_min,
                'sdf_max': sdf_max,
                'frac_sign_change': frac_sign_change,
                'n_sign_change_pairs': n_sign_change,
                'total_voxel_pairs': total_pairs,
            }

        # -- Extract mesh & Chamfer --
        mesh = extract_mesh(sdf_vol, RESOLUTION)
        if mesh is None or len(mesh.faces) == 0:
            skipped += 1
            per_shape.append((float('inf'), shape_path, sdf_stats))
            continue

        pred_pts = sample_mesh_points(mesh, N_POINTS)
        cd = chamfer_l2sq(pred_pts, gt_pc)
        per_shape.append((cd, shape_path, sdf_stats))

    # ── Statistics ────────────────────────────────────────────────────────────
    valid = [(cd, p, s) for cd, p, s in per_shape if cd != float('inf')]
    cd_vals = np.array([cd for cd, _, _ in valid])

    print("\n" + "=" * 70)
    print(f"CHAMFER DISTANCE STATISTICS  (n={len(cd_vals)}, skipped={skipped})")
    print("=" * 70)
    print(f"  Mean:           {cd_vals.mean():.4f}")
    print(f"  Median:         {np.median(cd_vals):.4f}")
    print(f"  Std:            {cd_vals.std():.4f}")
    print(f"  25th pctile:    {np.percentile(cd_vals, 25):.4f}")
    print(f"  75th pctile:    {np.percentile(cd_vals, 75):.4f}")
    print(f"  90th pctile:    {np.percentile(cd_vals, 90):.4f}")
    print(f"  95th pctile:    {np.percentile(cd_vals, 95):.4f}")
    print(f"  Max:            {cd_vals.max():.4f}")
    print(f"  Min:            {cd_vals.min():.4f}")

    # ── Worst 5 shapes ────────────────────────────────────────────────────────
    sorted_shapes = sorted(per_shape, key=lambda x: -x[0])
    print(f"\nWORST 5 SHAPES BY CHAMFER DISTANCE:")
    print("-" * 70)
    for rank, (cd, path, _) in enumerate(sorted_shapes[:5], 1):
        cd_str = f"{cd:.4f}" if cd != float('inf') else "inf (no mesh)"
        print(f"  {rank}. CD={cd_str}  {path}")

    # ── SDF field quality ─────────────────────────────────────────────────────
    print(f"\nSDF FIELD QUALITY (first {SDF_PROBE_SHAPES} shapes):")
    print("-" * 70)
    for i, (cd, path, stats) in enumerate(per_shape[:SDF_PROBE_SHAPES]):
        if stats is None:
            continue
        cd_str = f"{cd:.4f}" if cd != float('inf') else "inf"
        basename = Path(path).stem
        print(f"  Shape {i} ({basename}):")
        print(f"    CD={cd_str}  SDF min={stats['sdf_min']:.4f}  "
              f"SDF max={stats['sdf_max']:.4f}")
        print(f"    Sign-change fraction: {stats['frac_sign_change']:.4f}  "
              f"({stats['n_sign_change_pairs']} / {stats['total_voxel_pairs']} pairs)")

    print("\nDone.")


if __name__ == '__main__':
    main()
