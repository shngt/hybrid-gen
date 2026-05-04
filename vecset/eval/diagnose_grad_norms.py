"""Per-loss latent gradient-norm diagnostic.

Loads a training checkpoint and replays the same forward pass as
`engines.engine_ae.train_one_epoch` over a number of training batches.
For each batch, computes ||∂L_i/∂latent|| for each loss term separately,
then reports mean/std/cv/min/max across batches.

Goal: verify whether consistency-loss gradients (cross_cons + norm_align,
sdf_occ deadzone, manifold_*) have higher variance than the bedrock losses
(vol/near/surface/pc/occ).

Usage:
    python -m eval.diagnose_grad_norms <run_dir> [--ckpt N] [--n-batches 50]
"""

import argparse
import os
import statistics
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

# Repo-relative imports
from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint
from engines.engine_ae import (
    _build_sdf_inputs, _compute_sdf_losses, _latent_grad_norm,
    chamfer_loss, surfel_loss,
    cross_decoder_consistency, sdf_occ_deadzone_consistency,
    sdf_occ_margin_consistency, sdf_occ_consistency, sdf_occ_l2_consistency,
    build_manifold_latents, load_flow_sampler,
)
import models as _model_registry  # noqa: F401  (model registry side-effects)


def _summary(name, vals):
    if not vals:
        return f"{name:<28s}  no samples"
    arr = np.asarray(vals, dtype=np.float64)
    nonzero = arr[arr > 0]
    if nonzero.size == 0:
        return f"{name:<28s}  all zero (loss does not touch latent)"
    m = arr.mean()
    s = arr.std(ddof=1) if arr.size > 1 else 0.0
    cv = (s / m) if m > 0 else 0.0
    return (f"{name:<28s}  mean={m:8.4f}  std={s:8.4f}  cv={cv:5.2f}  "
            f"min={arr.min():8.4f}  max={arr.max():8.4f}  "
            f"n={arr.size}  zero={int((arr == 0).sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="output/ae/<exp> directory containing config.yaml + checkpoints")
    ap.add_argument("--ckpt", type=int, default=None,
                    help="checkpoint epoch (default: latest checkpoint-N.pth)")
    ap.add_argument("--n-batches", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="override (default: cfg.train.batch_size)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---------------- config + checkpoint ---------------- #
    cfg_path = os.path.join(args.run_dir, "config.yaml")
    cfg = load_config(cfg_path, None)
    if args.batch_size is not None:
        OmegaConf.update(cfg, "train.batch_size", args.batch_size)

    # Discover checkpoint
    if args.ckpt is None:
        epochs = []
        for fn in os.listdir(args.run_dir):
            if fn.startswith("checkpoint-") and fn.endswith(".pth"):
                tag = fn[len("checkpoint-"):-len(".pth")]
                if tag.isdigit():
                    epochs.append(int(tag))
        if not epochs:
            sys.exit("no checkpoint-<N>.pth found")
        ckpt_epoch = max(epochs)
    else:
        ckpt_epoch = args.ckpt
    ckpt_path = os.path.join(args.run_dir, f"checkpoint-{ckpt_epoch}.pth")
    print(f"[diag] config={cfg_path}")
    print(f"[diag] checkpoint={ckpt_path}")

    device = torch.device(args.device)
    model = build_model(cfg, device=device)
    load_checkpoint(model, ckpt_path)
    model.train(True)  # enable dropout — same as training pass
    print(f"[diag] model arch={cfg.model.arch}  use_normals={cfg.model.use_normals}")

    # Flow sampler (if configured)
    flow_sampler = None
    flow_ckpt = getattr(cfg.decoder, "flow_manifold_ckpt", None)
    if flow_ckpt:
        flow_n_steps = getattr(cfg.decoder, "flow_manifold_n_steps", 10)
        flow_sampler = load_flow_sampler(flow_ckpt, device, n_steps=flow_n_steps)
        print(f"[diag] flow_sampler loaded: {flow_ckpt} (n_steps={flow_n_steps})")

    # ---------------- dataset ---------------- #
    occ_res = getattr(cfg.decoder, "voxel_resolution", 0)
    categories = getattr(cfg.data, "categories", None)
    augment = getattr(cfg.data, "augment", False)
    ds = ShapeNet(
        split="train",
        sdf_sampling=True, sdf_size=cfg.decoder.sdf_size,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cfg.decoder.gt_pc_size,
        dataset_folder=cfg.data.folder,
        csv_path=getattr(cfg.data, "train_csv", None),
        augment=augment,
        occ_resolution=occ_res,
        categories=categories,
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=cfg.train.batch_size, shuffle=True,
        num_workers=getattr(cfg.data, "num_workers", 4),
        pin_memory=True, drop_last=True,
    )

    # ---------------- training-loop hyperparams ---------------- #
    active           = set(cfg.decoder.active)
    lambda_pc        = cfg.decoder.lambda_pc
    lambda_near      = cfg.decoder.lambda_near
    n_vol            = cfg.decoder.n_vol
    sdf_clamp        = cfg.decoder.sdf_clamp
    use_eikonal      = cfg.decoder.use_eikonal
    lambda_eikonal   = cfg.decoder.lambda_eikonal
    use_consistency  = cfg.decoder.use_consistency
    use_normals      = cfg.model.use_normals
    use_occ          = getattr(cfg.decoder, "voxel_resolution", 0) > 0
    lambda_occ       = getattr(cfg.decoder, "lambda_occ", 1.0)
    occ_loss_type    = getattr(cfg.decoder, "occ_loss_type", "bce")
    occ_is_sdf       = occ_loss_type in ("sdf_l1", "sdf_l2")
    occ_sdf_clamp    = getattr(cfg.decoder, "occ_sdf_clamp", sdf_clamp)
    occ_criterion    = (torch.nn.BCEWithLogitsLoss()
                        if use_occ and occ_loss_type == "bce" else None)
    lambda_normal    = cfg.decoder.lambda_normal
    bidirectional_consistency = getattr(cfg.decoder, "bidirectional_consistency", False)
    lambda_consistency = getattr(cfg.decoder, "lambda_consistency", 1.0)
    lambda_normal_pc = cfg.decoder.lambda_normal_pc

    # SDF↔Occ
    sdf_occ_cons_type = getattr(cfg.decoder, "sdf_occ_consistency_type", "chamfer")
    sdf_occ_cons_weight = getattr(cfg.decoder, "sdf_occ_consistency_weight",
                                  getattr(cfg.decoder, "lambda_consistency", 1.0))
    _R = getattr(cfg.decoder, "voxel_resolution", 64) or 64
    sdf_occ_margin = getattr(cfg.decoder, "sdf_occ_margin", None) or (2.0 / _R)
    sdf_occ_margin_n = getattr(cfg.decoder, "sdf_occ_margin_n_samples", 4096)
    sdf_occ_margin_sharp = getattr(cfg.decoder, "sdf_occ_margin_sharpness", 20.0)
    sdf_occ_margin_detach = getattr(cfg.decoder, "sdf_occ_margin_detach_sdf", False)
    sdf_occ_dz_n = getattr(cfg.decoder, "sdf_occ_deadzone_n_samples", 4096)
    sdf_occ_dz_sharp = getattr(cfg.decoder, "sdf_occ_deadzone_sharpness", 20.0)
    sdf_occ_dz_cell = getattr(cfg.decoder, "sdf_occ_deadzone_cell_mult", 1.0)
    sdf_occ_dz_marg = getattr(cfg.decoder, "sdf_occ_deadzone_margin_mult", None)
    sdf_occ_dz_detach = getattr(cfg.decoder, "sdf_occ_deadzone_detach_sdf", False)
    sdf_occ_chamfer_cell_mult = getattr(cfg.decoder, "sdf_occ_chamfer_cell_mult", 0.0)
    sdf_occ_l2_n = getattr(cfg.decoder, "sdf_occ_l2_n_samples", 4096)
    sdf_occ_l2_clamp = getattr(cfg.decoder, "sdf_occ_l2_clamp", occ_sdf_clamp)
    sdf_occ_l2_detach = getattr(cfg.decoder, "sdf_occ_l2_detach_sdf", False)

    use_sdf_occ_cons = (use_occ and "sdf" in active and "occ" in active)
    use_manifold_cons = getattr(cfg.decoder, "use_manifold_consistency", False)
    manifold_cons_weight = getattr(cfg.decoder, "manifold_consistency_weight", 1.0)
    manifold_interp_enabled = getattr(cfg.decoder, "manifold_interp_enabled", True)
    manifold_noise_enabled = getattr(cfg.decoder, "manifold_noise_enabled", True)
    manifold_noise_std = getattr(cfg.decoder, "manifold_noise_std", 0.1)
    manifold_noise_std_mode = getattr(cfg.decoder, "manifold_noise_std_mode", "fraction")

    # alpha for chamfer-type sdf↔occ; we just use the late-anneal endpoint here
    alpha = float(getattr(cfg.decoder, "alpha_end", 50.0))

    print(f"[diag] active={sorted(active)}  use_consistency={use_consistency}  "
          f"use_sdf_occ_cons={use_sdf_occ_cons} ({sdf_occ_cons_type})  "
          f"use_manifold_cons={use_manifold_cons}")
    print(f"[diag] running {args.n_batches} batches @ batch_size={cfg.train.batch_size}")

    crit = torch.nn.L1Loss()

    # ---------------- collect per-loss grad norms ---------------- #
    # The reported norm includes the loss's coefficient (lambda_*).
    norms = {
        "sdf_vol": [], "sdf_near": [], "sdf_surface": [],
        "pc_chamfer": [],
        "occ": [],
        "cross_cons": [], "cross_norm_align": [], "cross_total": [],
        "sdf_occ_cons": [],
        "manifold_cross_cons": [],
        "manifold_sdf_occ_cons": [],
    }

    it = iter(loader)
    n_done = 0
    while n_done < args.n_batches:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        n_done += 1

        (points, labels, surface, gt_pc, surface_normals, gt_normals, _, _,
         occ_gt_grid, sdf_gt_grid, *_) = batch
        points = points.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        surface = surface.to(device, non_blocking=True)
        gt_pc = gt_pc.to(device, non_blocking=True)
        surface_normals = surface_normals.to(device, non_blocking=True)
        gt_normals = gt_normals.to(device, non_blocking=True)
        if use_occ:
            occ_gt_grid = occ_gt_grid.to(device, non_blocking=True)
            if (occ_is_sdf or sdf_occ_cons_type == "l2") and sdf_gt_grid.numel() > 0:
                sdf_gt_grid = sdf_gt_grid.to(device, non_blocking=True)

        surface_enc = (torch.cat([surface, surface_normals], dim=-1)
                       if use_normals else surface)

        # Forward
        if "sdf" in active:
            if use_eikonal:
                points = points.requires_grad_(True)
            points_all, surface_for_norm = _build_sdf_inputs(
                points, surface, use_eikonal, use_consistency, use_normals)
            outputs = model(surface_enc, points_all, active=active)
            sdf_losses = _compute_sdf_losses(
                outputs["o"], labels, points,
                n_query=points.shape[1], n_surf=surface.shape[1], n_vol=n_vol,
                criterion=crit, lambda_near=lambda_near, lambda_eikonal=lambda_eikonal,
                use_eikonal=use_eikonal, use_consistency=use_consistency,
                sdf_clamp=sdf_clamp,
                surface_for_norm=surface_for_norm,
                surface_normals=surface_normals,
                lambda_normal=lambda_normal,
                use_normals=use_normals,
            )
        else:
            outputs = model(surface_enc, queries=None, active=active)
            sdf_losses = {}

        latent = outputs["latent"]

        # Per-loss grad norms (include the coefficient that the loss is summed
        # with in the total — same as engine_ae logging).
        if sdf_losses:
            norms["sdf_vol"].append(_latent_grad_norm(sdf_losses["vol"], latent))
            norms["sdf_near"].append(_latent_grad_norm(lambda_near * sdf_losses["near"], latent))
            norms["sdf_surface"].append(_latent_grad_norm(sdf_losses["surface"], latent))

        if "pc" in active:
            pc_pred = outputs["pc"]
            if use_normals:
                pc_normals = torch.nn.functional.normalize(pc_pred[:, :, 3:], dim=-1)
                loss_chamfer, loss_normal_pc = surfel_loss(
                    pc_pred[:, :, :3], pc_normals, gt_pc, gt_normals)
                loss_pc = loss_chamfer + lambda_normal_pc * loss_normal_pc
            else:
                loss_chamfer = chamfer_loss(pc_pred[:, :, :3], gt_pc)
                loss_pc = loss_chamfer
            norms["pc_chamfer"].append(_latent_grad_norm(lambda_pc * loss_pc, latent))

        if "occ" in active and use_occ and "occ" in outputs:
            occ_out = outputs["occ"]
            if occ_is_sdf:
                pred = occ_out
                tgt = sdf_gt_grid.unsqueeze(1)
                if occ_sdf_clamp is not None:
                    pred = pred.clamp(-occ_sdf_clamp, occ_sdf_clamp)
                    tgt = tgt.clamp(-occ_sdf_clamp, occ_sdf_clamp)
                diff = pred - tgt
                loss_occ = diff.abs().mean() if occ_loss_type == "sdf_l1" else diff.pow(2).mean()
            else:
                loss_occ = occ_criterion(occ_out, occ_gt_grid.unsqueeze(1))
            norms["occ"].append(_latent_grad_norm(lambda_occ * loss_occ, latent))

        # Cross-cons
        if use_consistency and "pc" in active and "sdf" in active:
            cc_loss, cc_norm = cross_decoder_consistency(
                model, latent, outputs["pc"],
                lambda_normal=lambda_normal,
                bidirectional=bidirectional_consistency,
            )
            # Decompose: probe SDF=0 term and norm-align term separately
            sdf_zero = cc_loss - lambda_normal * cc_norm
            norms["cross_cons"].append(
                _latent_grad_norm(lambda_consistency * sdf_zero, latent))
            norms["cross_norm_align"].append(
                _latent_grad_norm(lambda_consistency * lambda_normal * cc_norm, latent))
            norms["cross_total"].append(
                _latent_grad_norm(lambda_consistency * cc_loss, latent))

        # SDF↔Occ cons
        if use_sdf_occ_cons and "occ" in outputs:
            occ_log = outputs["occ"]
            if sdf_occ_cons_type == "margin":
                so_loss, _ = sdf_occ_margin_consistency(
                    model, latent, occ_log,
                    margin=sdf_occ_margin, n_samples=sdf_occ_margin_n,
                    sharpness=sdf_occ_margin_sharp, detach_sdf=sdf_occ_margin_detach)
            elif sdf_occ_cons_type == "deadzone":
                so_loss, _ = sdf_occ_deadzone_consistency(
                    model, latent, occ_log,
                    n_samples=sdf_occ_dz_n, sharpness=sdf_occ_dz_sharp,
                    cell_mult=sdf_occ_dz_cell, margin_mult=sdf_occ_dz_marg,
                    detach_sdf=sdf_occ_dz_detach)
            elif sdf_occ_cons_type == "l2":
                so_loss, _ = sdf_occ_l2_consistency(
                    model, latent, occ_log,
                    resolution=_R, n_samples=sdf_occ_l2_n,
                    sdf_clamp=sdf_occ_l2_clamp, detach_sdf=sdf_occ_l2_detach)
            else:
                so_loss, _ = sdf_occ_consistency(
                    model, latent, occ_log, alpha,
                    resolution=_R, lambda_normal=lambda_normal,
                    dead_zone=sdf_occ_chamfer_cell_mult * (2.0 / _R))
            norms["sdf_occ_cons"].append(
                _latent_grad_norm(sdf_occ_cons_weight * so_loss, latent))

        # Manifold cons
        if use_manifold_cons:
            real_lat = latent
            if flow_sampler is not None:
                z_list = [flow_sampler(real_lat.shape[0])]
            else:
                z_list = build_manifold_latents(
                    real_lat,
                    interp_enabled=manifold_interp_enabled,
                    noise_enabled=manifold_noise_enabled,
                    noise_std=manifold_noise_std,
                    noise_std_mode=manifold_noise_std_mode,
                )
            pc_dec = (model.module.pc_decoder if hasattr(model, "module") else model.pc_decoder)
            occ_dec = (model.module.occ_decoder if hasattr(model, "module") else model.occ_decoder)
            do_cross = ("pc" in active and "sdf" in active and use_consistency
                        and pc_dec is not None)
            do_so = (use_sdf_occ_cons and occ_dec is not None)
            mc_total = None
            ms_total = None
            for z_syn in z_list:
                if do_cross:
                    pc_syn = pc_dec(z_syn)
                    mc, _ = cross_decoder_consistency(
                        model, z_syn, pc_syn,
                        lambda_normal=lambda_normal,
                        bidirectional=bidirectional_consistency)
                    mc_total = mc if mc_total is None else mc_total + mc
                if do_so:
                    occ_syn = occ_dec(z_syn)
                    if sdf_occ_cons_type == "margin":
                        ms, _ = sdf_occ_margin_consistency(
                            model, z_syn, occ_syn,
                            margin=sdf_occ_margin, n_samples=sdf_occ_margin_n,
                            sharpness=sdf_occ_margin_sharp,
                            detach_sdf=sdf_occ_margin_detach)
                    elif sdf_occ_cons_type == "deadzone":
                        ms, _ = sdf_occ_deadzone_consistency(
                            model, z_syn, occ_syn,
                            n_samples=sdf_occ_dz_n, sharpness=sdf_occ_dz_sharp,
                            cell_mult=sdf_occ_dz_cell, margin_mult=sdf_occ_dz_marg,
                            detach_sdf=sdf_occ_dz_detach)
                    elif sdf_occ_cons_type == "l2":
                        ms, _ = sdf_occ_l2_consistency(
                            model, z_syn, occ_syn,
                            resolution=_R, n_samples=sdf_occ_l2_n,
                            sdf_clamp=sdf_occ_l2_clamp, detach_sdf=sdf_occ_l2_detach)
                    else:
                        ms, _ = sdf_occ_consistency(
                            model, z_syn, occ_syn, alpha,
                            resolution=_R, lambda_normal=lambda_normal,
                            dead_zone=sdf_occ_chamfer_cell_mult * (2.0 / _R))
                    ms_total = ms if ms_total is None else ms_total + ms
            n_syn = max(len(z_list), 1)
            if mc_total is not None:
                mc_total = mc_total / n_syn
                norms["manifold_cross_cons"].append(_latent_grad_norm(
                    manifold_cons_weight * lambda_consistency * mc_total, latent))
            if ms_total is not None:
                ms_total = ms_total / n_syn
                norms["manifold_sdf_occ_cons"].append(_latent_grad_norm(
                    manifold_cons_weight * sdf_occ_cons_weight * ms_total, latent))

        if (n_done % 5) == 0:
            print(f"[diag] {n_done}/{args.n_batches}")

    # ---------------- summary ---------------- #
    print()
    print(f"=== Per-loss latent gradient-norm distribution "
          f"(checkpoint-{ckpt_epoch}, {args.n_batches} batches @ bs={cfg.train.batch_size}) ===")
    order = ["sdf_vol", "sdf_near", "sdf_surface",
             "pc_chamfer", "occ",
             "cross_cons", "cross_norm_align", "cross_total",
             "sdf_occ_cons",
             "manifold_cross_cons", "manifold_sdf_occ_cons"]
    for k in order:
        print(_summary(k, norms[k]))


if __name__ == "__main__":
    main()
