"""Visualize the spatial distribution of the SDF↔Occ hinge gradient on
`occ_logit`, for the prob-target vs logit-target hinges.

Why this is the right viz: at *converged* ckpts no run has deep occ sign-
flips — supervision cleans those up. The bug we fixed is not in the final
predictions; it lives in *where the hinge can apply pressure during
training*. The prob target's σ·sech² double-saturation means that at any
voxel where the occ decoder is confidently inside or outside (|occ_logit|
large — most voxels far from the surface), the gradient on `occ_logit`
collapses to ~0. So the hinge can never *move* occ at those voxels — it
can only push SDF, which is the contraction failure mode.

This script picks any chair, runs the forward, and at every voxel where
the hinge would fire (sign(occ_prob−0.5) ≠ sign(−sdf_pred), |sdf_pred|>cell),
computes the hinge gradient w.r.t. occ_logit under each target:

    prob:  |dL/dlogit| = sharpness · (1 − target²) · σ · (1 − σ) · |sdf_pred|
    logit: |dL/dlogit| = (1/k) · |sdf_pred|       if -k < occ_logit < k else 0

Saves PLYs:
    surface.ply              — input surface (white)
    fires.ply                — fired voxel centers (yellow), brightness = hinge value
    prob_grad.ply            — fired voxels, jet(grad_prob), 0=blue 1=red
    logit_grad.ply           — fired voxels, jet(grad_logit), 0=blue 1=red
    prob_dead.ply            — fires where |grad_prob| < 1e-4 of max  (the bug)
    logit_alive.ply          — same fires, but under logit target with non-zero grad

Side by side in MeshLab: prob_dead.ply will show a halo of cold voxels far
from the surface where prob can't push occ; logit_alive.ply will show that
the same voxels do get gradient under the logit target.

Usage:
    python -m eval.viz_hinge_gradient_field <run_dir> --ckpt 999 \\
        --n-shapes 3 --out viz/hinge_grad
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
    t = np.clip(t, 0, 1)
    r = np.clip(1.5 - np.abs(4*t - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4*t - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4*t - 1), 0, 1)
    return np.stack([r, g, b], axis=-1) * 255


@torch.no_grad()
def _eval_grid(model, surface_enc, R, device, chunk=32768):
    centers = _voxel_centers(R, device)
    out = model(surface_enc, queries=None, active={"occ"})
    latent  = out["latent"]
    occ_log = out["occ"].squeeze(1).reshape(-1)
    sdf_dec = (model.module.sdf_decoder if hasattr(model, "module")
               else model.sdf_decoder)
    pieces = []
    for s in range(0, centers.shape[0], chunk):
        v = sdf_dec(latent, centers[s:s+chunk].unsqueeze(0)).squeeze(0).reshape(-1)
        pieces.append(v)
    sdf_pred = torch.cat(pieces, 0)
    return occ_log.cpu().numpy(), sdf_pred.cpu().numpy(), centers.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", type=int, default=None)
    ap.add_argument("--n-shapes", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="viz/hinge_grad")
    ap.add_argument("--sharpness", type=float, default=20.0)
    ap.add_argument("--logit-scale", type=float, default=5.0)
    ap.add_argument("--cell-mult", type=float, default=1.0)
    ap.add_argument("--margin-mult", type=float, default=1.0)
    ap.add_argument("--synthetic-wrong", action="store_true",
                    help="Override occ_logit with a confidently-wrong sign at "
                         "every voxel and plot the gradient field. Isolates "
                         "the saturation bug from training dynamics.")
    ap.add_argument("--synthetic-magnitude", type=float, default=8.0,
                    help="|occ_logit| for the synthetic confidently-wrong "
                         "override. 8 ⇒ sigmoid≈0.9997 (deep saturation).")
    args = ap.parse_args()

    device = torch.device(args.device)
    ep = args.ckpt if args.ckpt is not None else _latest_ckpt(args.run_dir)
    cfg = load_config(os.path.join(args.run_dir, "config.yaml"), None)
    OmegaConf.update(cfg, "data.augment", False)
    R = getattr(cfg.decoder, "voxel_resolution", 64) or 64
    cell = 2.0 / R
    dead_zone = args.cell_mult * cell
    margin    = args.margin_mult * cell
    use_normals = cfg.model.use_normals

    print(f"[viz] run={args.run_dir}  ckpt={ep}  R={R}  cell={cell:.4f}")
    print(f"[viz] sharpness={args.sharpness}  logit_scale={args.logit_scale}  "
          f"dead={dead_zone:.4f}  margin={margin:.4f}")

    ckpt_path = os.path.join(args.run_dir, f"checkpoint-{ep}.pth")
    model = build_model(cfg, device=device)
    load_checkpoint(model, ckpt_path)
    model.eval()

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
        occ_resolution=R,
        categories=getattr(cfg.data, "categories", None),
    )
    print(f"[viz] val set: {len(ds)} shapes")

    out_root = args.out
    os.makedirs(out_root, exist_ok=True)
    summary = []

    for si in range(min(args.n_shapes, len(ds))):
        (points, labels, surface, gt_pc, surface_normals, gt_normals,
         _, npz_path, _, sdf_gt_grid, *_) = ds[si]

        shape_id = os.path.splitext(os.path.basename(str(npz_path)))[0]
        shape_dir = os.path.join(out_root, f"shape{si:02d}_{shape_id}")
        os.makedirs(shape_dir, exist_ok=True)

        surf_xyz = surface.numpy()
        _save_ply(os.path.join(shape_dir, "surface.ply"),
                  surf_xyz, np.full_like(surf_xyz, 255))

        s_in = surface.unsqueeze(0).to(device)
        n_in = surface_normals.unsqueeze(0).to(device)
        enc  = torch.cat([s_in, n_in], -1) if use_normals else s_in
        occ_log, sdf_pred, centers = _eval_grid(model, enc, R, device)

        if args.synthetic_wrong:
            # Replace occ_logit with a confidently-wrong sign at every voxel:
            # occ predicts INSIDE where sdf says outside, and vice versa.
            # Convention: sdf<0=inside, occ_log>0=inside. Disagreement ⇔
            # sign(occ_log)==sign(sdf_pred). So we set occ_log = +sign(sdf).
            # The bug isolated: under prob target the hinge cannot move occ
            # at any of these voxels because σ' ≈ 0; under logit target it
            # has constant gradient 1/k everywhere |occ_log|<k.
            occ_log = np.sign(sdf_pred) * args.synthetic_magnitude
            print(f"[viz] shape{si:02d}: SYNTHETIC mode, |occ_log|="
                  f"{args.synthetic_magnitude}")

        # Sigmoid prob and target under each space
        occ_prob = 1.0 / (1.0 + np.exp(-occ_log))

        # hinge fires: sign(occ_prob - 0.5) != sign(-sdf_pred), |sdf|>dead
        # equivalent: occ_log * sdf_pred > 0 (both +) or both - means
        # occ_inside (logit>0) ↔ sdf_pred<0 (inside). Disagreement when
        # signs of (occ_log) and (-sdf_pred) differ → occ_log * sdf_pred > 0.
        sign_disagree = (occ_log * sdf_pred) > 0
        active_mask   = sign_disagree & (np.abs(sdf_pred) > dead_zone)

        # PROB target: target = tanh(sharpness * (0.5 - occ_prob))
        target_prob = np.tanh(args.sharpness * (0.5 - occ_prob))
        # hinge: relu(margin - target * sdf_pred). Active when arg>0.
        hinge_prob = np.maximum(margin - target_prob * sdf_pred, 0.0) * active_mask
        # ∂hinge/∂occ_log via target: dL/dlogit = -sdf_pred * dt/dlogit (when fires)
        # dt/dlogit = (1 - tanh²(·)) · sharpness · (-σ(1-σ))
        dt_dlog_prob = (1 - target_prob**2) * args.sharpness * (-occ_prob * (1 - occ_prob))
        fired_p = (hinge_prob > 0).astype(np.float32)
        grad_prob_logit = -sdf_pred * dt_dlog_prob * fired_p

        # LOGIT target: target = clip(-occ_log/k, -1, 1)
        k = args.logit_scale
        target_log = np.clip(-occ_log / k, -1.0, 1.0)
        hinge_log = np.maximum(margin - target_log * sdf_pred, 0.0) * active_mask
        in_band = (np.abs(occ_log) < k).astype(np.float32)
        dt_dlog_logit = (-1.0 / k) * in_band
        fired_l = (hinge_log > 0).astype(np.float32)
        grad_logit_logit = -sdf_pred * dt_dlog_logit * fired_l

        fires_idx = np.flatnonzero(active_mask)

        # ─── stats stratified by |sdf_pred| band ─────────────────
        abs_sdf = np.abs(sdf_pred)
        bands = np.where(abs_sdf <= 3*cell, 0, np.where(abs_sdf <= 10*cell, 1, 2))
        band_names = ["near", "mid", "far"]
        for bi, bn in enumerate(band_names):
            in_b = (bands == bi) & active_mask
            n_b = int(in_b.sum())
            if n_b == 0:
                summary.append((si, bn, 0, 0.0, 0.0, 0.0)); continue
            gp = np.abs(grad_prob_logit[in_b])
            gl = np.abs(grad_logit_logit[in_b])
            summary.append((si, bn, n_b,
                            float(gp.mean()), float(gl.mean()),
                            float(gl.mean()/max(gp.mean(), 1e-12))))
            print(f"shp{si:02d} {bn:>4s}: fires={n_b:>5d}  "
                  f"|grad_prob|={gp.mean():.3e}  |grad_logit|={gl.mean():.3e}  "
                  f"ratio={gl.mean()/max(gp.mean(),1e-12):8.1f}×")

        if fires_idx.size == 0:
            print(f"[viz] shape{si:02d}: no fires"); continue

        # ─── PLYs ─────────────────────────────────────────────────
        # Common: voxels at fire locations, color by gradient magnitude
        fire_xyz = centers[fires_idx]
        # Normalize each separately so each ply is readable
        gp_at = np.abs(grad_prob_logit[fires_idx])
        gl_at = np.abs(grad_logit_logit[fires_idx])
        # Use a SHARED scale so the two are comparable: scale by max(gl_at)
        # since logit gradients are reliably ≥ prob gradients.
        scale = max(gl_at.max(), 1e-12)
        rgb_p = _jet(gp_at / scale)
        rgb_l = _jet(gl_at / scale)
        _save_ply(os.path.join(shape_dir, "prob_grad.ply"), fire_xyz, rgb_p)
        _save_ply(os.path.join(shape_dir, "logit_grad.ply"), fire_xyz, rgb_l)

        # Highlight: fires that prob_target effectively cannot move
        dead_thresh = scale * 1e-3
        prob_dead = gp_at < dead_thresh
        logit_alive = gl_at >= dead_thresh
        # The "smoking gun": fires that are dead under prob but alive under logit
        rescued = prob_dead & logit_alive
        if rescued.any():
            # Color by |sdf_pred| to show how far they are from the surface
            abs_sdf_at = np.abs(sdf_pred[fires_idx][rescued])
            t = np.clip(abs_sdf_at / (15 * cell), 0, 1)
            rgb_r = _jet(t)
            _save_ply(os.path.join(shape_dir, "rescued_by_logit.ply"),
                      fire_xyz[rescued], rgb_r)
            # Also a bright red version for figures
            n_res = int(rescued.sum())
            rgb_r2 = np.tile(np.array([255, 30, 30]), (n_res, 1))
            _save_ply(os.path.join(shape_dir, "rescued_by_logit_red.ply"),
                      fire_xyz[rescued], rgb_r2)
            # And the dead-under-prob set in cold blue
            n_dead = int(prob_dead.sum())
            rgb_d = np.tile(np.array([20, 50, 200]), (n_dead, 1))
            _save_ply(os.path.join(shape_dir, "dead_under_prob.ply"),
                      fire_xyz[prob_dead], rgb_d)
            print(f"[viz] shape{si:02d}: fires={fires_idx.size}  "
                  f"dead-under-prob={n_dead}  rescued-by-logit={n_res}")
        else:
            print(f"[viz] shape{si:02d}: fires={fires_idx.size}, no rescued")

    # Aggregate band ratios
    print()
    print("=== Aggregate gradient ratio (logit / prob) by |sdf_pred| band ===")
    for bn in ["near", "mid", "far"]:
        rows = [r for r in summary if r[1] == bn and r[2] > 0]
        if not rows: print(f"  {bn:>4s}  no fires"); continue
        ratios = np.array([r[5] for r in rows])
        print(f"  {bn:>4s}  n_shapes_with_fires={len(rows)}  "
              f"median ratio = {np.median(ratios):.1f}×  "
              f"min={ratios.min():.1f}×  max={ratios.max():.1f}×")

    print()
    print(f"PLYs in: {out_root}/")
    print("Open prob_grad.ply and logit_grad.ply side-by-side in MeshLab. "
          "Same voxel set, but prob's heatmap will go cold (blue) far from "
          "the surface while logit's stays warm. rescued_by_logit_red.ply "
          "shows exactly the voxels where the prob target's saturation "
          "killed gradient and the logit fix restores it.")


if __name__ == "__main__":
    main()
