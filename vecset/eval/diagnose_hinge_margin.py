"""Compare deadzone-hinge fire rate and gradient magnitudes across margin settings.

Loss per sample (logit target):
    target  = clamp(-occ_logit / k, -1, 1)
    mask    = (|sdf_pred| > cell_mult * cell_width)             # detached
    L       = relu(margin_mult * cell_width − target * sdf_pred) * mask

For each margin_mult ∈ {0, 1, 2}, on a few real batches, reports:

  fire-rate breakdown:
    - sign-disagree fires (target·sdf < 0 AND |sdf|>cell)         [margin-independent]
    - margin-only fires    (0 ≤ target·sdf < margin AND |sdf|>cell) [only for m>0]
    - total active fraction
  per-voxel |target| at fired voxels (saturated vs in-band)
  ||∂L/∂sdf_decoder||  and  ||∂L/∂occ_decoder||  per batch (mean ± cv)

Usage:
    python -m eval.diagnose_hinge_margin <run_dir> [--ckpt N] [--n-batches K]
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint
import models as _model_registry  # noqa: F401


def _decoder_grad_norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    sq = 0.0
    for g in grads:
        if g is None:
            continue
        sq += g.detach().float().pow(2).sum().item()
    return float(sq) ** 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", type=int, default=None)
    ap.add_argument("--margin-mults", type=float, nargs="+",
                    default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--n-batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--n-samples", type=int, default=4096)
    ap.add_argument("--cell-mult", type=float, default=1.0)
    ap.add_argument("--logit-scale", type=float, default=None,
                    help="Override sdf_occ_deadzone_logit_scale; default reads from cfg")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg_path = os.path.join(args.run_dir, "config.yaml")
    cfg = load_config(cfg_path, None)
    OmegaConf.update(cfg, "train.batch_size", args.batch_size)

    if args.ckpt is None:
        epochs = []
        for fn in os.listdir(args.run_dir):
            if fn.startswith("checkpoint-") and fn.endswith(".pth"):
                tag = fn[len("checkpoint-"):-len(".pth")]
                if tag.isdigit():
                    epochs.append(int(tag))
        ckpt_epoch = max(epochs)
    else:
        ckpt_epoch = args.ckpt
    ckpt_path = os.path.join(args.run_dir, f"checkpoint-{ckpt_epoch}.pth")
    print(f"[hingedz] config={cfg_path}")
    print(f"[hingedz] checkpoint={ckpt_path}")

    device = torch.device(args.device)
    model = build_model(cfg, device=device)
    load_checkpoint(model, ckpt_path)
    model.train(True)  # enable grad on decoders

    use_normals = cfg.model.use_normals
    R = getattr(cfg.decoder, "voxel_resolution", 64) or 64
    cell = 2.0 / R
    dz   = args.cell_mult * cell

    k = (args.logit_scale if args.logit_scale is not None
         else getattr(cfg.decoder, "sdf_occ_deadzone_logit_scale", 5.0))

    print(f"[hingedz] R={R}  cell={cell:.5f}  dead_zone={dz:.5f}  logit_scale={k}")
    print(f"[hingedz] margin_mults={args.margin_mults}  bs={args.batch_size}  "
          f"n_samples={args.n_samples}  n_batches={args.n_batches}")

    ds = ShapeNet(
        split="train", sdf_sampling=True, sdf_size=cfg.decoder.sdf_size,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cfg.decoder.gt_pc_size,
        dataset_folder=cfg.data.folder,
        csv_path=getattr(cfg.data, "train_csv", None),
        augment=False, occ_resolution=R,
        categories=getattr(cfg.data, "categories", None),
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=getattr(cfg.data, "num_workers", 4),
        pin_memory=True, drop_last=True,
    )

    sdf_decoder = (model.module.sdf_decoder if hasattr(model, "module")
                   else model.sdf_decoder)
    occ_decoder = (model.module.occ_decoder if hasattr(model, "module")
                   else model.occ_decoder)
    sdf_params = [p for p in sdf_decoder.parameters() if p.requires_grad]
    occ_params = [p for p in occ_decoder.parameters() if p.requires_grad]

    # Voxel centers
    coords = torch.linspace(-1.0, 1.0, R, device=device)
    xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing='ij')
    voxel_centers = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)

    # Per-margin accumulators
    stats = {m: dict(
        sign_disagree=[], margin_only=[],   # fire-rate components
        total_active=[], target_abs_at_fire=[],
        target_saturated_at_fire=[],
        loss_value=[],
        grad_sdf=[], grad_occ=[],
    ) for m in args.margin_mults}

    # Margin-independent ground-truth stats on sign-violation voxels (target*sdf<0):
    #   sdf_correct  = sign(sdf_pred) matches sign(sdf_gt)  → SDF was right, occ was wrong
    #   occ_correct  = sign(occ_logit) matches GT (logit>0 ↔ sdf_gt<0) → occ was right, sdf was wrong
    #   abs_product  = |target * sdf_pred| at violations (depth of violation)
    #   abs_sdf      = |sdf_pred| at violations
    #   abs_target   = |target|  at violations
    gt_stats = dict(
        n_viol=[], n_sdf_correct=[], n_occ_correct=[], n_both_near_zero=[],
        abs_product=[], abs_sdf=[], abs_target=[],
        # Also track over-the-deadzone agreement: voxels where signs agree (no fire at m=0)
        # but ground truth says sign(sdf_pred) is wrong — i.e. occ AND sdf both wrong.
        n_agree_but_both_wrong=[],
        n_agree_outside_dz=[],
    )

    it = iter(loader)
    n_done = 0
    while n_done < args.n_batches:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        n_done += 1

        (points, labels, surface, gt_pc, surface_normals, gt_normals, _, _,
         occ_gt_grid, sdf_gt_grid, *_) = batch
        surface = surface.to(device, non_blocking=True)
        surface_normals = surface_normals.to(device, non_blocking=True)
        if sdf_gt_grid is None or sdf_gt_grid.numel() == 0:
            sys.exit("[hingedz] sdf_gt_grid not present in batch — need it for GT comparison")
        sdf_gt_grid = sdf_gt_grid.to(device, non_blocking=True)   # [B, R, R, R]
        surface_enc = (torch.cat([surface, surface_normals], dim=-1)
                       if use_normals else surface)

        outputs = model(surface_enc, queries=None, active={"occ"})
        latent  = outputs["latent"]
        occ_log = outputs["occ"]                              # [B, 1, R, R, R]
        B = latent.shape[0]

        occ_logit_flat = occ_log.squeeze(1).reshape(B, -1)
        sdf_gt_flat    = sdf_gt_grid.reshape(B, -1)            # [B, R³]
        idx = torch.randint(0, R**3, (B, args.n_samples), device=device)
        sampled_pts   = voxel_centers[idx]
        sampled_logit = torch.gather(occ_logit_flat, 1, idx)
        sampled_sdf_gt = torch.gather(sdf_gt_flat, 1, idx)     # [B, n]
        target = torch.clamp(-sampled_logit / k, -1.0, 1.0)

        sdf_pred = sdf_decoder(latent, sampled_pts)            # [B, n]
        mask = (sdf_pred.abs() > dz).float().detach()

        # Margin-independent quantities
        prod = target * sdf_pred                               # signed agreement
        sign_disagree_mask  = (prod < 0).float() * mask        # always fire
        agree_outside_dz    = (prod >= 0).float() * mask
        with torch.no_grad():
            n_total = mask.numel()
            n_outside_dz = mask.sum().item()
            n_sign_disagree = sign_disagree_mask.sum().item()

            # GT comparison on sign violations.
            # sdf_pred > 0 means model thinks "outside"; sdf_gt > 0 truly outside.
            # occ logit > 0 means model thinks "inside" (occupied); maps to sdf_gt < 0.
            viol = sign_disagree_mask.bool()                   # only outside dead zone
            if viol.any():
                sp_v  = sdf_pred[viol]
                sg_v  = sampled_sdf_gt[viol]
                ol_v  = sampled_logit[viol]
                tg_v  = target[viol]
                # Treat |sdf_gt| < 0.5*cell as "near GT surface" (ambiguous truth).
                eps = 0.5 * cell
                near = sg_v.abs() < eps
                # SDF prediction matches GT sign?
                sdf_correct = (torch.sign(sp_v) == torch.sign(sg_v)) & ~near
                # Occ prediction matches GT? (occ_logit>0 ↔ sdf_gt<0)
                occ_correct = (torch.sign(ol_v) == -torch.sign(sg_v)) & ~near
                # |product| at violations (depth)
                abs_prod_v = (tg_v * sp_v).abs()
                gt_stats["n_viol"].append(int(viol.sum().item()))
                gt_stats["n_sdf_correct"].append(int(sdf_correct.sum().item()))
                gt_stats["n_occ_correct"].append(int(occ_correct.sum().item()))
                gt_stats["n_both_near_zero"].append(int(near.sum().item()))
                gt_stats["abs_product"].append(float(abs_prod_v.mean().item()))
                gt_stats["abs_sdf"].append(float(sp_v.abs().mean().item()))
                gt_stats["abs_target"].append(float(tg_v.abs().mean().item()))
            else:
                for k_ in ("n_viol","n_sdf_correct","n_occ_correct","n_both_near_zero"):
                    gt_stats[k_].append(0)
                for k_ in ("abs_product","abs_sdf","abs_target"):
                    gt_stats[k_].append(0.0)

            # Sanity counterpart: voxels where signs AGREE (no fire at m=0) but
            # GT says sdf_pred is wrong-sign — both decoders wrong, same way.
            agree = agree_outside_dz.bool()
            if agree.any():
                sp_a = sdf_pred[agree]; sg_a = sampled_sdf_gt[agree]
                near_a = sg_a.abs() < 0.5 * cell
                both_wrong = (torch.sign(sp_a) != torch.sign(sg_a)) & ~near_a
                gt_stats["n_agree_outside_dz"].append(int(agree.sum().item()))
                gt_stats["n_agree_but_both_wrong"].append(int(both_wrong.sum().item()))
            else:
                gt_stats["n_agree_outside_dz"].append(0)
                gt_stats["n_agree_but_both_wrong"].append(0)

        for m in args.margin_mults:
            margin = m * cell
            arg = margin - prod
            active_now = (arg > 0).float() * mask
            margin_only = active_now * agree_outside_dz       # signs agree but product < margin
            with torch.no_grad():
                n_active_total = active_now.sum().item()
                n_margin_only  = margin_only.sum().item()
                # |target| at fired voxels
                fired = active_now.bool()
                if fired.any():
                    tg = target[fired].abs()
                    tg_mean = tg.mean().item()
                    tg_sat  = (tg >= 1.0 - 1e-6).float().mean().item()
                else:
                    tg_mean = 0.0; tg_sat = 0.0

            # Fraction stats
            stats[m]["sign_disagree"].append(n_sign_disagree / n_total)
            stats[m]["margin_only"].append(n_margin_only / n_total)
            stats[m]["total_active"].append(n_active_total / n_total)
            stats[m]["target_abs_at_fire"].append(tg_mean)
            stats[m]["target_saturated_at_fire"].append(tg_sat)

            # Gradient norms — note: sampled_logit and sdf_pred carry grad to
            # encoder/decoders. Compute loss with the same forward graph.
            loss = (F.relu(arg) * mask).mean()
            stats[m]["loss_value"].append(loss.item())
            stats[m]["grad_sdf"].append(_decoder_grad_norm(loss, sdf_params))
            stats[m]["grad_occ"].append(_decoder_grad_norm(loss, occ_params))

        if n_done % 5 == 0:
            print(f"[hingedz] batch {n_done}/{args.n_batches}  "
                  f"sign-disagree fire-rate={n_sign_disagree/n_total:.4f}")

    # ── Report ──────────────────────────────────────────────
    def fmt(name, vals):
        a = np.asarray(vals, dtype=np.float64)
        if a.size == 0:
            return f"{name:<28s} no samples"
        return (f"{name:<28s} mean={a.mean():>9.5f}  std={a.std(ddof=1) if a.size>1 else 0:>9.5f}  "
                f"min={a.min():>9.5f}  max={a.max():>9.5f}")

    print()
    print(f"=== Hinge diagnostic (logit target, k={k}, ckpt={ckpt_epoch}) ===")
    print(f"    cell={cell:.5f}  dead_zone={dz:.5f}  voxels per batch = {args.batch_size}*{args.n_samples}")
    print()
    for m in args.margin_mults:
        margin = m * cell
        print(f"--- margin_mult = {m}  (margin = {margin:.5f}) ---")
        s = stats[m]
        print(fmt("  sign-disagree fire-rate", s["sign_disagree"]))
        print(fmt("  margin-only   fire-rate", s["margin_only"]))
        print(fmt("  total active  fire-rate", s["total_active"]))
        print(fmt("  |target| at fired vox",   s["target_abs_at_fire"]))
        print(fmt("  frac saturated at fire",  s["target_saturated_at_fire"]))
        print(fmt("  loss value (mean over voxels)", s["loss_value"]))
        print(fmt("  ||∂L/∂sdf_decoder||",     s["grad_sdf"]))
        print(fmt("  ||∂L/∂occ_decoder||",     s["grad_occ"]))
        print()

    # ── Ground-truth breakdown on sign-violation voxels ────
    print()
    print("=== Sign-violation voxels vs ground truth (margin-independent) ===")
    n_viol_total = float(np.sum(gt_stats["n_viol"]))
    n_sdf_c      = float(np.sum(gt_stats["n_sdf_correct"]))
    n_occ_c      = float(np.sum(gt_stats["n_occ_correct"]))
    n_near       = float(np.sum(gt_stats["n_both_near_zero"]))
    n_agree_tot  = float(np.sum(gt_stats["n_agree_outside_dz"]))
    n_agree_wrong= float(np.sum(gt_stats["n_agree_but_both_wrong"]))
    if n_viol_total > 0:
        print(f"  total violations (across batches): {int(n_viol_total)}")
        print(f"    SDF prediction correct (sdf right, occ wrong) : "
              f"{int(n_sdf_c)} / {int(n_viol_total)}  "
              f"({100*n_sdf_c/n_viol_total:.1f}%)")
        print(f"    OCC prediction correct (occ right, sdf wrong) : "
              f"{int(n_occ_c)} / {int(n_viol_total)}  "
              f"({100*n_occ_c/n_viol_total:.1f}%)")
        print(f"    near GT surface (|sdf_gt|<0.5*cell, ambiguous): "
              f"{int(n_near)} / {int(n_viol_total)}  "
              f"({100*n_near/n_viol_total:.1f}%)")
        print(f"  mean |target * sdf_pred| at violations : "
              f"{float(np.mean(gt_stats['abs_product'])):.5f}")
        print(f"  mean |sdf_pred|           at violations : "
              f"{float(np.mean(gt_stats['abs_sdf'])):.5f}")
        print(f"  mean |target|             at violations : "
              f"{float(np.mean(gt_stats['abs_target'])):.5f}")
    else:
        print("  no sign violations sampled")
    if n_agree_tot > 0:
        print(f"  control: voxels where signs agree but BOTH wrong vs GT: "
              f"{int(n_agree_wrong)} / {int(n_agree_tot)}  "
              f"({100*n_agree_wrong/n_agree_tot:.1f}%)  "
              f"— these never fire under any margin")

    # Headline comparison table
    print()
    print("=== Headline comparison ===")
    print(f"{'margin_mult':>11s}  {'fire-rate':>9s}  {'margin-only %':>13s}  "
          f"{'<|tgt|>fired':>12s}  {'∂sdf':>10s}  {'∂occ':>10s}")
    for m in args.margin_mults:
        s = stats[m]
        fr = float(np.mean(s["total_active"]))
        mo = float(np.mean(s["margin_only"]))
        mo_pct = 100 * mo / max(fr, 1e-12)
        tg = float(np.mean(s["target_abs_at_fire"]))
        gs = float(np.mean(s["grad_sdf"]))
        go = float(np.mean(s["grad_occ"]))
        print(f"{m:>11.2f}  {fr:>9.4f}  {mo_pct:>12.1f}%  "
              f"{tg:>12.4f}  {gs:>10.4f}  {go:>10.4f}")


if __name__ == "__main__":
    main()
