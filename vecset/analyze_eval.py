"""Per-shape Chamfer analysis + SDF field quality check.

Loads crosscons_bidir model, evaluates first 50 val shapes,
prints detailed statistics and identifies worst shapes.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import models as model_registry
from utils.config import load_config
from utils.shapenet import ShapeNet

# Re-use helpers from evaluate_mesh.py
from evaluate_mesh import (
    build_grid, query_sdf_grid, extract_mesh,
    sample_mesh_points, chamfer,
)

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_PATH = 'configs/pointnet_both_crosscons_bidir.yaml'
OVERRIDES = [
    'data.folder=/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz',
    'resume=output/ae/pointnet_both_crosscons_bidir/checkpoint-499.pth',
]
N_SHAPES = 50
RESOLUTION = 128        # lower than default 256 for speed
N_POINTS = 8192
SDF_PROBE_SHAPES = 5    # number of shapes for SDF field quality check


def main():
    cfg = load_config(CONFIG_PATH, OVERRIDES)
    device = torch.device(cfg.device)

    # ── Model ─────────────────────────────────────────────────────────────────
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

    ckpt = torch.load(cfg.resume, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    model.load_state_dict(state, strict=True)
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

        # batch: (points, sdf, surface, gt_pc, surface_normals, gt_normals, label, path)
        surface = batch[2].to(device)            # [1, pc_size, 3]
        gt_pc   = batch[3].numpy()[0]            # [n_points, 3]
        surface_normals = batch[4].to(device)    # [1, pc_size, 3]
        shape_path = batch[7][0]                 # string

        with torch.no_grad():
            surface_enc = (torch.cat([surface, surface_normals], dim=-1)
                           if use_normals else surface)
            latent = model.encoder(surface_enc)  # [1, latent_dim]

        # -- SDF grid --
        sdf_vol = query_sdf_grid(model, latent[0], RESOLUTION, device)

        # SDF field quality probe (for first few shapes)
        sdf_stats = None
        if i < SDF_PROBE_SHAPES:
            sdf_min = float(sdf_vol.min())
            sdf_max = float(sdf_vol.max())
            total_voxels = sdf_vol.size
            # Sign changes: count voxels where at least one neighbor has opposite sign
            sign = np.sign(sdf_vol)
            sign_change_x = np.abs(np.diff(sign, axis=0)) > 0
            sign_change_y = np.abs(np.diff(sign, axis=1)) > 0
            sign_change_z = np.abs(np.diff(sign, axis=2)) > 0
            n_sign_change = int(sign_change_x.sum() + sign_change_y.sum() + sign_change_z.sum())
            # Total possible neighbor pairs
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
        cd = chamfer(pred_pts, gt_pc)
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
