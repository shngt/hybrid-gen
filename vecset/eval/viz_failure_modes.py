"""Visualize the SDF↔Occ-hinge failure mode on REAL data.

The bug doesn't show up as occ flipping deep in space (supervision cleans
that up). It shows up as **mesh contraction**: with the prob-target hinge,
gradient on `occ_logit` saturates at confidently-classified voxels, so
hinge pressure lands almost entirely on the SDF decoder, pulling its
zero-level set inward over training. Diagnosed previously via neg_frac
(0.065 → 0.049) and bbox_diag (2.37 → 1.97) on the buggy run.

This script makes that bug visible per shape:

  • runs marching cubes on each ckpt's SDF grid at high res (default 128³)
  • saves the meshes as OBJs in a per-shape directory
  • saves a colored PLY of the predicted-SDF grid where each voxel is
    colored by sign-error against sdf_gt:
        red    = predicted outside, gt inside (contraction — the bug)
        blue   = predicted inside,  gt outside (false positive)
        ignored = signs agree
  • overlays the GT marching-cubes mesh as `gt.obj` for direct A/B

Open in MeshLab/Blender and compare {baseline, buggy_prob, fix_logit}/
mesh.obj side by side. The buggy_prob mesh will be visibly smaller and
will be enveloped by red voxels along the surface (the contracted band).

Usage:
    python -m eval.viz_failure_modes \\
        --runs baseline=output/ae/chairs_both_dcgan/checkpoint-999.pth \\
        --runs buggy_prob=output/ae/chairs_both_dcgan_cons500_occdeadzone100_wt1.0/checkpoint-999.pth \\
        --runs fix_logit=output/ae/chairs_both_dcgan_flowmanifold_logithinge100_cross100_wt0.5_resume50/checkpoint-900.pth \\
        --n-shapes 4 --resolution 128 --out viz/failure_modes
"""

import argparse
import os

import numpy as np
import torch
import trimesh
from omegaconf import OmegaConf

from utils.config import load_config
from utils.geometry import (build_grid, query_sdf_grid, extract_mesh,
                            sample_mesh_points, chamfer_l2sq)
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode
import models as _model_registry  # noqa: F401


def _interp_grid(grid, pts):
    """Trilinear-interpolate a (R,R,R) grid spanning [-1,1]^3 at Nx3 points.

    Used to read the GT SDF grid at predicted-mesh vertex locations.
    """
    R = grid.shape[0]
    # map x in [-1,1] to grid index in [0, R-1]
    u = (pts + 1.0) * 0.5 * (R - 1)
    u = np.clip(u, 0.0, R - 1 - 1e-6)
    i0 = np.floor(u).astype(np.int64)
    i1 = i0 + 1
    f  = (u - i0).astype(np.float32)
    g000 = grid[i0[:,0], i0[:,1], i0[:,2]]
    g100 = grid[i1[:,0], i0[:,1], i0[:,2]]
    g010 = grid[i0[:,0], i1[:,1], i0[:,2]]
    g110 = grid[i1[:,0], i1[:,1], i0[:,2]]
    g001 = grid[i0[:,0], i0[:,1], i1[:,2]]
    g101 = grid[i1[:,0], i0[:,1], i1[:,2]]
    g011 = grid[i0[:,0], i1[:,1], i1[:,2]]
    g111 = grid[i1[:,0], i1[:,1], i1[:,2]]
    fx, fy, fz = f[:,0], f[:,1], f[:,2]
    g00 = g000*(1-fx) + g100*fx
    g10 = g010*(1-fx) + g110*fx
    g01 = g001*(1-fx) + g101*fx
    g11 = g011*(1-fx) + g111*fx
    g0  = g00*(1-fy) + g10*fy
    g1  = g01*(1-fy) + g11*fy
    return (g0*(1-fz) + g1*fz).astype(np.float32)


def _diverging_rgb(d, scale=0.05):
    """Map signed distance d to RGB.

    d > 0  ⇒  red    (outside GT, excess material)
    d < 0  ⇒  blue   (inside  GT, missed by GT but pred says yes)
    |d| → 0 ⇒ white  (on the GT surface)
    saturation scale = `scale` (anything beyond is fully saturated).
    """
    t = np.clip(d / scale, -1.0, 1.0)
    r = np.where(t > 0, 255, 255 + 255 * t)         # white→red as t↑
    b = np.where(t < 0, 255, 255 - 255 * t)         # white→blue as t↓
    g = 255 - 255 * np.abs(t)                       # white at 0, fades
    return np.stack([r, g, b], axis=-1)


def _save_mesh_ply(path, vertices, faces, vertex_colors_rgb):
    """Write a colored triangle mesh as ASCII PLY."""
    v = vertices.astype(np.float32)
    rgb = np.clip(vertex_colors_rgb, 0, 255).astype(np.uint8)
    n_v, n_f = v.shape[0], faces.shape[0]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n_v}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(f"element face {n_f}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for i in range(n_v):
            f.write(f"{v[i,0]} {v[i,1]} {v[i,2]} "
                    f"{rgb[i,0]} {rgb[i,1]} {rgb[i,2]}\n")
        for i in range(n_f):
            f.write(f"3 {faces[i,0]} {faces[i,1]} {faces[i,2]}\n")


def _save_ply(path, xyz, rgb):
    xyz = xyz.astype(np.float32)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    n = xyz.shape[0]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            f.write(f"{xyz[i,0]} {xyz[i,1]} {xyz[i,2]} "
                    f"{rgb[i,0]} {rgb[i,1]} {rgb[i,2]}\n")


def _voxel_centers(R, device):
    c = torch.linspace(-1.0, 1.0, R, device=device)
    xx, yy, zz = torch.meshgrid(c, c, c, indexing="ij")
    return torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="append", required=True,
                    help="tag=ckpt_path; pass once per run")
    ap.add_argument("--n-shapes", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=128,
                    help="marching-cubes grid resolution")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="viz/failure_modes")
    ap.add_argument("--cd-samples", type=int, default=16384,
                    help="point samples per mesh for Chamfer distance")
    ap.add_argument("--color-scale", type=float, default=0.05,
                    help="signed-distance scale for vertex coloring; "
                         "|d|>=scale fully saturated. 0.05 ≈ 2.5 voxel widths.")
    args = ap.parse_args()

    runs = {}
    for s in args.runs:
        tag, path = s.split("=", 1)
        runs[tag] = path
    print(f"[viz] runs:")
    for t, p in runs.items():
        print(f"   {t:<14s}  {p}")

    device = torch.device(args.device)

    # Use first run's config for dataset
    first_run_dir = os.path.dirname(next(iter(runs.values())))
    cfg = load_config(os.path.join(first_run_dir, "config.yaml"), None)
    OmegaConf.update(cfg, "data.augment", False)
    R_gt = getattr(cfg.decoder, "voxel_resolution", 64) or 64
    use_normals = cfg.model.use_normals

    val_csv = getattr(cfg.data, "val_csv", None) or os.path.join(
        cfg.data.folder, "shapenet_val.csv")
    ds = ShapeNet(
        split="val",
        sdf_sampling=True, sdf_size=cfg.decoder.sdf_size,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cfg.decoder.gt_pc_size,
        dataset_folder=cfg.data.folder,
        csv_path=val_csv,
        augment=False,
        occ_resolution=R_gt,
        categories=getattr(cfg.data, "categories", None),
    )
    print(f"[viz] val set: {len(ds)} shapes; mc_res={args.resolution}; "
          f"sdf_gt grid={R_gt}³")

    # Build models once each
    models = {}
    for tag, ckpt in runs.items():
        run_dir = os.path.dirname(ckpt)
        cfg_t = load_config(os.path.join(run_dir, "config.yaml"), None)
        m = build_model(cfg_t, device=device)
        load_checkpoint(m, ckpt)
        m.eval()
        models[tag] = m
        print(f"[viz] loaded {tag}")

    out_root = args.out
    os.makedirs(out_root, exist_ok=True)

    # voxel grid (low-res, matches sdf_gt) for sign-error PLY
    cell_lr = 2.0 / R_gt
    centers_lr = _voxel_centers(R_gt, device).cpu().numpy()

    summary_rows = []

    for si in range(min(args.n_shapes, len(ds))):
        (points, labels, surface, gt_pc, surface_normals, gt_normals,
         _, npz_path, _, sdf_gt_grid, *_) = ds[si]

        shape_id = os.path.splitext(os.path.basename(str(npz_path)))[0]
        shape_dir = os.path.join(out_root, f"shape{si:02d}_{shape_id}")
        os.makedirs(shape_dir, exist_ok=True)

        # Surface input as a white PLY
        surf_xyz = surface.numpy()
        _save_ply(os.path.join(shape_dir, "surface.ply"),
                  surf_xyz, np.full_like(surf_xyz, 255))

        # GT marching-cubes mesh (from sdf_grid_64). Hint: skimage convention
        # places level=0 between sign change. sdf_grid is in same units as
        # sdf_pred (no need to rescale).
        sg_np = sdf_gt_grid.numpy().astype(np.float32) if sdf_gt_grid.numel() else None
        gt_mesh = None
        gt_pts  = None
        if sg_np is not None and sg_np.min() < 0 < sg_np.max():
            gt_mesh = extract_mesh(sg_np, R_gt, keep_largest=False)
            if gt_mesh is not None:
                gt_mesh.export(os.path.join(shape_dir, "gt.obj"))
                gt_pts = sample_mesh_points(gt_mesh, args.cd_samples)

        s_in = surface.unsqueeze(0).to(device)
        n_in = surface_normals.unsqueeze(0).to(device)

        for tag, m in models.items():
            with torch.no_grad():
                latent = encode(m, s_in, n_in, use_normals=use_normals)
            sdf_vol = query_sdf_grid(m, latent, args.resolution, device)
            mesh = extract_mesh(sdf_vol, args.resolution, keep_largest=False)

            # Mesh stats: bbox-diag, neg_frac on a coarse grid for the table
            sdf_lr = query_sdf_grid(m, latent, R_gt, device)
            neg_frac = float((sdf_lr < 0).mean())
            cd = -1.0
            mean_excess = mean_miss = -1.0
            if mesh is not None and len(mesh.vertices):
                bb = mesh.bounding_box.extents
                bbox_diag = float(np.linalg.norm(bb))
                mesh.export(os.path.join(shape_dir, f"{tag}.obj"))

                # Chamfer pred ↔ GT (×10³)
                if gt_pts is not None:
                    pred_pts = sample_mesh_points(mesh, args.cd_samples)
                    cd = chamfer_l2sq(pred_pts, gt_pts)

                # Per-vertex signed distance via the GT SDF grid (we have
                # it directly — no need for trimesh proximity / rtree).
                # >0 = vertex is OUTSIDE GT (excess); <0 = INSIDE GT (pred
                # surface dipped into the solid). Color red/blue.
                if sg_np is not None:
                    sd = _interp_grid(sg_np, mesh.vertices)
                    rgb = _diverging_rgb(sd, scale=args.color_scale)
                    _save_mesh_ply(os.path.join(shape_dir, f"{tag}_vs_gt.ply"),
                                   mesh.vertices, mesh.faces, rgb)
                    mean_excess = float(sd[sd > 0].mean()) if (sd > 0).any() else 0.0
                    mean_miss   = float((-sd[sd < 0]).mean()) if (sd < 0).any() else 0.0
            else:
                bbox_diag = 0.0
                print(f"[viz] shape{si:02d} {tag}: empty mesh")

            # Sign-error ply on the GT grid
            if sg_np is not None:
                sg_flat = sg_np.reshape(-1)
                sp_flat = sdf_lr.reshape(-1)
                gt_in   = sg_flat < 0
                pr_in   = sp_flat < 0
                wrong   = (gt_in != pr_in)

                # red = contraction: gt_inside but pr_outside
                contract = gt_in & ~pr_in
                # blue = false positive: gt_outside but pr_inside
                false_pos = ~gt_in & pr_in

                xyz = []; rgb = []
                for mask, color in [(contract, [220, 30, 30]),
                                    (false_pos, [30, 60, 220])]:
                    if mask.any():
                        xyz.append(centers_lr[mask])
                        rgb.append(np.tile(np.array(color), (int(mask.sum()), 1)))
                if xyz:
                    xyz = np.concatenate(xyz, 0)
                    rgb = np.concatenate(rgb, 0)
                    _save_ply(os.path.join(shape_dir, f"{tag}_signerr.ply"),
                              xyz, rgb)

                n_contract  = int(contract.sum())
                n_false_pos = int(false_pos.sum())
            else:
                n_contract = n_false_pos = -1

            summary_rows.append((si, tag, neg_frac, bbox_diag,
                                 n_contract, n_false_pos, cd,
                                 mean_excess, mean_miss))
            print(f"[viz] shape{si:02d} {tag:<12s}  "
                  f"CD×10³={cd:>6.2f}  "
                  f"bbox_diag={bbox_diag:.3f}  neg_frac={neg_frac:.4f}  "
                  f"⟨excess⟩={mean_excess:.4f}  ⟨miss⟩={mean_miss:.4f}")

    # ── summary ────────────────────────────────────────────
    print()
    print("=== Per-shape mesh stats vs GT mesh ===")
    print(f"{'shape':<6s}  {'tag':<14s}  {'CD×10³':>7s}  {'bbox':>6s}  "
          f"{'neg_frac':>9s}  {'⟨excess⟩':>9s}  {'⟨miss⟩':>9s}")
    for r in summary_rows:
        si, tag, nf, bd, c, fp, cd, ex, ms = r
        print(f"shp{si:02d}   {tag:<14s}  {cd:>7.2f}  {bd:>6.2f}  "
              f"{nf:>9.4f}  {ex:>9.4f}  {ms:>9.4f}")

    print()
    print("=== Aggregate (mean across shapes) per tag ===")
    tags = list(dict.fromkeys(r[1] for r in summary_rows))
    print(f"{'tag':<14s}  {'CD×10³':>7s}  {'bbox':>6s}  {'neg_frac':>9s}  "
          f"{'⟨excess⟩':>9s}  {'⟨miss⟩':>9s}")
    for tag in tags:
        rows = [r for r in summary_rows if r[1] == tag and r[6] >= 0]
        if not rows: print(f"{tag:<14s}  (all empty meshes)"); continue
        cd  = np.mean([r[6] for r in rows])
        bd  = np.mean([r[3] for r in rows])
        nf  = np.mean([r[2] for r in rows])
        ex  = np.mean([r[7] for r in rows])
        ms  = np.mean([r[8] for r in rows])
        print(f"{tag:<14s}  {cd:>7.2f}  {bd:>6.2f}  {nf:>9.4f}  "
              f"{ex:>9.4f}  {ms:>9.4f}")

    print()
    print(f"Outputs in {out_root}/shape*/.  "
          "Open {tag}_vs_gt.ply files in MeshLab — vertices are colored by "
          "signed distance to the GT mesh: red = excess material outside GT, "
          "blue = mesh dipping into GT solid. Near-surface artifacts show as "
          "speckled red/blue on the predicted surface.")


if __name__ == "__main__":
    main()
