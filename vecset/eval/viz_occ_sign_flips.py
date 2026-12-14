"""Visualize voxels where the occ decoder's sign disagrees with sdf_gt.

The prob-target hinge has σ·sech² double-saturation: at confidently-wrong
voxels deep inside/outside the volume, both σ' and (1-target²) collapse to
~0, so gradient on occ_logit vanishes. The decoder happily keeps the wrong
sign even far from the surface where there is no ambiguity. The logit-space
fix gives constant gradient inside the band, so deep wrongness should clear.

Saves PLYs per (shape × ckpt):
  surface.ply         — input surface (white)
  occ_wrong.ply       — voxels with sign(occ_prob - 0.5) != sign(-sdf_gt).
                        Color = jet(|sdf_gt|) so deep-far flips stand out.
                        Saturation in alpha-channel ≈ |occ_logit| (confidence).

If the fix works: occ_wrong.ply should be sparse and concentrated near
the surface for the logit ckpt, but include large bright clusters far from
the surface for the prob ckpt.

Usage:
    python -m eval.viz_occ_sign_flips \\
        --prob-run output/ae/chairs_both_dcgan_flowmanifold_purehinge100_cross100_wt0.5 \\
        --logit-run output/ae/chairs_both_dcgan_flowmanifold_logithinge100_cross100_wt0.5_resume50 \\
        --n-shapes 4 --out viz/sign_flips
"""

import argparse
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint
import models as _model_registry  # noqa: F401


def _latest_ckpt(run_dir):
    epochs = []
    for fn in os.listdir(run_dir):
        if fn.startswith("checkpoint-") and fn.endswith(".pth"):
            tag = fn[len("checkpoint-"):-len(".pth")]
            if tag.isdigit():
                epochs.append(int(tag))
    if not epochs:
        raise FileNotFoundError(f"no checkpoint-N.pth in {run_dir}")
    return max(epochs)


def _voxel_centers(R, device):
    c = torch.linspace(-1.0, 1.0, R, device=device)
    xx, yy, zz = torch.meshgrid(c, c, c, indexing="ij")
    return torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)


def _save_ply(path, xyz, rgb):
    """Minimal ASCII PLY writer for colored points."""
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


def _jet(t):
    """Tiny jet-style colormap. t in [0, 1] -> Nx3 uint8."""
    t = np.clip(t, 0, 1)
    r = np.clip(1.5 - np.abs(4*t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4*t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4*t - 1), 0, 1)
    return np.stack([r, g, b], axis=-1) * 255


@torch.no_grad()
def _eval_grid(model, surface_enc, R, device, chunk=32768):
    """Run encoder+occ decoder, then sdf decoder over all R^3 voxel centers.

    Returns (occ_logit_flat[R**3], sdf_pred_flat[R**3]) on CPU as numpy.
    """
    centers = _voxel_centers(R, device)            # (R^3, 3)
    out = model(surface_enc, queries=None, active={"occ"})
    latent  = out["latent"]                        # (1, D)
    occ_log = out["occ"].squeeze(1).reshape(-1)    # (R^3,)

    sdf_dec = (model.module.sdf_decoder if hasattr(model, "module")
               else model.sdf_decoder)
    sdf_pieces = []
    for s in range(0, centers.shape[0], chunk):
        pts = centers[s:s+chunk].unsqueeze(0)      # (1, n, 3)
        v = sdf_dec(latent, pts).squeeze(0).reshape(-1)
        sdf_pieces.append(v)
    sdf_pred = torch.cat(sdf_pieces, 0)
    return occ_log.cpu().numpy(), sdf_pred.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prob-run",  required=True)
    ap.add_argument("--logit-run", required=True)
    ap.add_argument("--prob-ckpt",  type=int, default=None)
    ap.add_argument("--logit-ckpt", type=int, default=None)
    ap.add_argument("--n-shapes", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="viz/sign_flips")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-points-per-ply", type=int, default=80000,
                    help="random subsample for ply size")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    runs = {"prob": args.prob_run, "logit": args.logit_run}
    ckpts = {"prob": args.prob_ckpt, "logit": args.logit_ckpt}

    # Use prob run's config for dataset (both runs share same data)
    cfg = load_config(os.path.join(runs["prob"], "config.yaml"), None)
    OmegaConf.update(cfg, "data.augment", False)
    R = getattr(cfg.decoder, "voxel_resolution", 64) or 64
    cell = 2.0 / R
    use_normals = cfg.model.use_normals

    # val csv for held-out shapes
    val_csv = getattr(cfg.data, "val_csv", None)
    if val_csv is None:
        val_csv = os.path.join(cfg.data.folder, "shapenet_val.csv")
    ds = ShapeNet(
        split="val",
        sdf_sampling=True, sdf_size=cfg.decoder.sdf_size,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cfg.decoder.gt_pc_size,
        dataset_folder=cfg.data.folder,
        csv_path=val_csv,
        augment=False,
        occ_resolution=R,
        categories=getattr(cfg.data, "categories", None),
    )
    print(f"[viz] val set size = {len(ds)}")

    # pick shapes deterministically
    shape_idxs = list(range(min(args.n_shapes, len(ds))))

    # build models once each
    models_by_target = {}
    for tag, run_dir in runs.items():
        ep = ckpts[tag] if ckpts[tag] is not None else _latest_ckpt(run_dir)
        ckpt_path = os.path.join(run_dir, f"checkpoint-{ep}.pth")
        cfg_t = load_config(os.path.join(run_dir, "config.yaml"), None)
        m = build_model(cfg_t, device=device)
        load_checkpoint(m, ckpt_path)
        m.eval()
        models_by_target[tag] = (m, ep)
        print(f"[viz] {tag:5s}  ckpt={ckpt_path}")

    out_root = args.out
    os.makedirs(out_root, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    summary_rows = []

    for si in shape_idxs:
        (points, labels, surface, gt_pc, surface_normals, gt_normals,
         _, npz_path, _, sdf_gt_grid, *_) = ds[si]
        if sdf_gt_grid.numel() == 0:
            print(f"[viz] shape {si}: no sdf_grid_64, skipping"); continue

        sdf_gt_flat = sdf_gt_grid.reshape(-1).numpy()
        centers_np  = _voxel_centers(R, "cpu").numpy()

        shape_id = os.path.splitext(os.path.basename(str(npz_path)))[0]
        shape_dir = os.path.join(out_root, f"shape{si:02d}_{shape_id}")
        os.makedirs(shape_dir, exist_ok=True)

        # save input surface (white)
        surf_xyz = surface.numpy()
        surf_rgb = np.full_like(surf_xyz, 255)
        _save_ply(os.path.join(shape_dir, "surface.ply"), surf_xyz, surf_rgb)

        surface_b = surface.unsqueeze(0).to(device)
        normals_b = surface_normals.unsqueeze(0).to(device)
        surface_enc = (torch.cat([surface_b, normals_b], dim=-1)
                       if use_normals else surface_b)

        for tag, (m, ep) in models_by_target.items():
            occ_log, sdf_pred = _eval_grid(m, surface_enc, R, device)

            occ_inside = occ_log > 0           # sigmoid>0.5
            gt_inside  = sdf_gt_flat < 0
            wrong = (occ_inside != gt_inside)

            # --- Stats: separate near-surface vs deep-far ---
            abs_gt = np.abs(sdf_gt_flat)
            band_near = abs_gt <= 3 * cell
            band_far  = abs_gt > 10 * cell

            n_total = wrong.size
            n_wrong = int(wrong.sum())
            n_wrong_near = int((wrong & band_near).sum())
            n_wrong_far  = int((wrong & band_far).sum())
            mean_logit_far = (np.abs(occ_log[wrong & band_far]).mean()
                              if (wrong & band_far).any() else 0.0)
            summary_rows.append((si, shape_id, tag, ep,
                                 n_wrong, n_wrong_near, n_wrong_far,
                                 mean_logit_far))

            # --- Build colored PLYs ---
            # Color by |sdf_gt|: near=blue, mid=green, far=red — so a
            # large red cluster = deep wrongness (the bug we fixed).
            t = np.clip(abs_gt / (15 * cell), 0, 1)
            rgb_full = _jet(t)

            # Confidence dimming: scale brightness by tanh(|occ_logit|/3)
            conf = np.tanh(np.abs(occ_log) / 3.0)[:, None]
            rgb_full = rgb_full * conf + (1 - conf) * 80   # dim = grey

            # subset: only sign-wrong voxels
            idx_wrong = np.flatnonzero(wrong)
            if idx_wrong.size > args.max_points_per_ply:
                idx_wrong = rng.choice(idx_wrong, args.max_points_per_ply,
                                       replace=False)
            _save_ply(os.path.join(shape_dir, f"{tag}_occ_wrong.ply"),
                      centers_np[idx_wrong], rgb_full[idx_wrong])

            # also save deep-far wrong only — the smoking gun
            idx_wrong_far = np.flatnonzero(wrong & band_far)
            if idx_wrong_far.size > args.max_points_per_ply:
                idx_wrong_far = rng.choice(idx_wrong_far,
                                           args.max_points_per_ply,
                                           replace=False)
            # solid red, brightness ~ confidence
            far_conf = np.tanh(np.abs(occ_log[idx_wrong_far]) / 3.0)
            far_rgb = np.stack([255 * far_conf,
                                30 * np.ones_like(far_conf),
                                30 * np.ones_like(far_conf)], axis=-1)
            _save_ply(os.path.join(shape_dir, f"{tag}_occ_wrong_far.ply"),
                      centers_np[idx_wrong_far], far_rgb)

            print(f"[viz] shape{si:02d} {tag} ep{ep}: "
                  f"wrong={n_wrong} (near={n_wrong_near}, far={n_wrong_far}); "
                  f"mean |logit| at far-wrong = {mean_logit_far:.2f}")

    # --- Summary ---
    print()
    print("=== Summary: occ-decoder sign flips per shape ===")
    print(f"{'shape':<8s}  {'tag':<6s}  {'ep':>4s}  {'n_wrong':>8s}  "
          f"{'near':>6s}  {'far':>6s}  {'|logit|@far':>11s}")
    for r in summary_rows:
        si, sid, tag, ep, nw, nn, nf, ml = r
        print(f"shp{si:02d}    {tag:<6s}  {ep:>4d}  {nw:>8d}  "
              f"{nn:>6d}  {nf:>6d}  {ml:>11.2f}")

    # aggregate prob vs logit
    print()
    print("=== Aggregate (mean across shapes) ===")
    for tag in ("prob", "logit"):
        rows = [r for r in summary_rows if r[2] == tag]
        if not rows: continue
        arr = np.array([(r[4], r[5], r[6], r[7]) for r in rows], dtype=float)
        m = arr.mean(0)
        print(f"  {tag:<6s}  n_wrong={m[0]:>8.0f}  near={m[1]:>6.0f}  "
              f"far={m[2]:>6.0f}  |logit|@far={m[3]:.2f}")

    print()
    print(f"PLYs written to: {out_root}/")
    print("Open in MeshLab/Blender. Compare prob_occ_wrong_far.ply vs "
          "logit_occ_wrong_far.ply per shape — if the fix works the logit "
          "version's far-wrong cluster should be much sparser/dimmer.")


if __name__ == "__main__":
    main()
