"""Probe the *effective* dimensionality of trained latents.

For each run, encode all val shapes → Z ∈ R^{N×D}. Then compute:
  * Singular value spectrum of (Z - mean) / sqrt(N-1)  →  σ_i = std along PC_i
  * Participation ratio PR = (Σσ_i²)² / Σσ_i⁴   (effective dim, single scalar)
  * Cumulative variance: smallest k s.t. Σ_{i≤k} σ_i² ≥ {0.90, 0.99} · Σσ_i²

If the encoder has collapsed to a low-rank subspace, PR will be ≪ D and
the cumulative-variance counts will tell us where the cliff is.

For joint runs we also project the per-head encoder gradient (averaged over
a few val batches at ep999) into the PCA basis of Z, to see which singular
directions each head pulls.

Usage:  python scripts/probe_latent_spectrum.py
"""

from pathlib import Path

import numpy as np
import torch

import models as _model_registry  # noqa: F401
from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode
from engines.engine_ae import (
    chamfer_loss, surfel_loss,
    cross_decoder_consistency,
    sdf_occ_pairwise_monotonic_consistency,
)


RUNS = [
    "chairs_occ_only_dcgan_wbce15",
    "chairs_both_dcgan_seed1",
    "chairs_both_dcgan_monotonic_pred_prob_nodetach_cross100_wt0.5",
]
# Optionally override which epoch to load per-run. Default is 999.
CKPT_EPOCH = {}
BATCH_SIZE = 8
GRAD_BATCHES = 4   # batches to average per-head gradients over (joint runs only)


def collect_latents(model, loader, use_normals, device):
    Z = []
    with torch.no_grad():
        for batch in loader:
            surface = batch[2].to(device)
            normals = batch[4].to(device)
            latent = model_encode(model, surface, normals, use_normals)
            if latent.ndim == 3:  # vecset tokens — flatten to [B, M*D]
                latent = latent.flatten(1)
            Z.append(latent.cpu())
    Z = torch.cat(Z, dim=0).float()
    return Z  # [N, D]


def spectrum_stats(Z: torch.Tensor):
    """Return (sigmas, PR, k90, k99) for centered Z."""
    Zc = Z - Z.mean(dim=0, keepdim=True)
    # SVD on Zc / sqrt(N-1): singular values = std along PCs.
    N = Zc.shape[0]
    U, S, Vh = torch.linalg.svd(Zc / max(1, (N - 1) ** 0.5), full_matrices=False)
    sigmas = S  # [min(N,D)]
    var = sigmas ** 2
    total = var.sum().item()
    cum = torch.cumsum(var, dim=0) / total
    k90 = int((cum >= 0.90).nonzero()[0, 0].item()) + 1
    k99 = int((cum >= 0.99).nonzero()[0, 0].item()) + 1
    PR = (var.sum().item() ** 2) / (var.pow(2).sum().item() + 1e-30)
    return sigmas, PR, k90, k99, Vh  # Vh: [k, D] PC basis


def head_grads(run, cfg, model, loader, device, use_normals):
    """Collect mean per-head encoder gradient over a few batches."""
    sdf_clamp = cfg.decoder.sdf_clamp
    active = set(cfg.decoder.active)
    lambda_normal_pc = cfg.decoder.lambda_normal_pc
    lambda_consistency = getattr(cfg.decoder, "lambda_consistency", 0.0)
    lambda_normal = getattr(cfg.decoder, "lambda_normal", 0.0)
    sdf_occ_w = getattr(cfg.decoder, "sdf_occ_consistency_weight", 0.0)
    sdf_occ_type = getattr(cfg.decoder, "sdf_occ_consistency_type", "")
    occ_pos_weight = getattr(cfg.decoder, "occ_pos_weight", None)

    pw = (torch.tensor([float(occ_pos_weight)], device=device)
          if occ_pos_weight is not None else None)
    occ_crit = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    sdf_crit = torch.nn.L1Loss()

    use_cross_cons = getattr(cfg.decoder, "use_consistency", False) and lambda_consistency > 0
    HEADS = ["sdf", "chamfer"]
    if use_normals:
        HEADS.append("normal_pc")
    if "occ" in active:
        HEADS.append("occ")
    if use_cross_cons:
        HEADS.append("cross_cons")
    if sdf_occ_w > 0 and sdf_occ_type == "monotonic":
        HEADS.append("sdf_occ_mono")

    grads = {h: [] for h in HEADS}
    bi = 0
    for batch in loader:
        if bi >= GRAD_BATCHES:
            break
        points = batch[0].to(device); labels = batch[1].to(device)
        surface = batch[2].to(device); gt_pc = batch[3].to(device)
        normals = batch[4].to(device); gt_normals = batch[5].to(device)
        occ_gt_grid = batch[8].to(device)
        sdf_gt_grid = batch[9].to(device) if batch[9].numel() else None

        feats = model_encode(model, surface, normals, use_normals)
        latent = feats.detach().requires_grad_(True)

        sdf_pred = model.sdf_decoder(latent, points)
        L_sdf = sdf_crit(sdf_pred.clamp(-sdf_clamp, sdf_clamp), labels.clamp(-sdf_clamp, sdf_clamp))
        g, = torch.autograd.grad(L_sdf, latent, retain_graph=True, allow_unused=True)
        grads["sdf"].append(g.detach().cpu() if g is not None else None)

        pc_out = model.pc_decoder(latent)
        if use_normals:
            L_ch, L_npc = surfel_loss(pc_out[:, :, :3], pc_out[:, :, 3:], gt_pc, gt_normals)
            g, = torch.autograd.grad(L_ch, latent, retain_graph=True, allow_unused=True)
            grads["chamfer"].append(g.detach().cpu() if g is not None else None)
            g, = torch.autograd.grad(L_npc, latent, retain_graph=True, allow_unused=True)
            grads["normal_pc"].append(g.detach().cpu() if g is not None else None)
        else:
            L_ch = chamfer_loss(pc_out[:, :, :3], gt_pc)
            g, = torch.autograd.grad(L_ch, latent, retain_graph=True, allow_unused=True)
            grads["chamfer"].append(g.detach().cpu() if g is not None else None)

        occ_logits = None
        if "occ" in active:
            occ_logits = model.occ_decoder(latent)
            L_occ = occ_crit(occ_logits, occ_gt_grid.unsqueeze(1).float())
            g, = torch.autograd.grad(L_occ, latent, retain_graph=True, allow_unused=True)
            grads["occ"].append(g.detach().cpu() if g is not None else None)

        if "cross_cons" in HEADS:
            bidir = getattr(cfg.decoder, "bidirectional_consistency", False)
            try:
                L_cross, _ = cross_decoder_consistency(model, latent, pc_out, lambda_normal, bidirectional=bidir)
                if L_cross.requires_grad:
                    g, = torch.autograd.grad(L_cross, latent, retain_graph=True, allow_unused=True)
                    grads["cross_cons"].append(g.detach().cpu() if g is not None else None)
            except Exception as e:
                print(f"  [cross_cons skipped: {e}]")

        if "sdf_occ_mono" in HEADS and occ_logits is not None:
            mono_kwargs = dict(
                use_gt_sdf=getattr(cfg.decoder, "sdf_occ_pairwise_use_gt_sdf", False),
                n_pairs=getattr(cfg.decoder, "sdf_occ_pairwise_n_pairs", 4096),
                margin=getattr(cfg.decoder, "sdf_occ_pairwise_margin", 0.0),
                drop_eps_ds=getattr(cfg.decoder, "sdf_occ_pairwise_drop_eps_ds", 1e-3),
                frac_inside=getattr(cfg.decoder, "sdf_occ_pairwise_frac_inside", 0.5),
                detach_sdf=getattr(cfg.decoder, "sdf_occ_pairwise_detach_sdf", True),
                softsign_sharpness=getattr(cfg.decoder, "sdf_occ_pairwise_softsign_sharpness", 0.0),
                target_space=getattr(cfg.decoder, "sdf_occ_pairwise_target_space", "logit"),
            )
            try:
                L_mono, _ = sdf_occ_pairwise_monotonic_consistency(
                    model, latent, occ_logits,
                    sdf_grid_gt=(sdf_gt_grid if mono_kwargs["use_gt_sdf"] else None),
                    **mono_kwargs,
                )
                if L_mono.requires_grad:
                    g, = torch.autograd.grad(L_mono, latent, retain_graph=True, allow_unused=True)
                    grads["sdf_occ_mono"].append(g.detach().cpu() if g is not None else None)
            except Exception as e:
                print(f"  [mono skipped: {e}]")

        bi += 1

    # Mean gradient per head: average across batches, flatten batch dim
    mean_grads = {}
    for h, gs in grads.items():
        gs = [g for g in gs if g is not None]
        if not gs:
            continue
        # each g: [B, D] (pointnet) or [B, M, D] (vecset). Flatten last two for vecset.
        stacked = torch.cat([g.flatten(1) if g.ndim > 2 else g for g in gs], dim=0)  # [B_total, D]
        mean_grads[h] = stacked.mean(dim=0)  # [D]
    return mean_grads


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary_rows = []
    for run in RUNS:
        print(f"\n=== {run} ===")
        cfg = load_config(f"output/ae/{run}/config.yaml")
        ep = CKPT_EPOCH.get(run, 999)
        cfg.resume = f"output/ae/{run}/checkpoint-{ep}.pth"
        if cfg.model.arch == "pointnet_deepsdf_256":
            from omegaconf import OmegaConf
            OmegaConf.update(cfg, "model.arch", "pointnet_deepsdf")
        model = build_model(cfg, device).eval()
        load_checkpoint(model, cfg.resume)
        use_normals = cfg.model.use_normals

        dataset = ShapeNet(
            split="val", sdf_sampling=True, sdf_size=1024,
            surface_sampling=True, surface_size=cfg.model.point_cloud_size,
            gt_pc_size=8192, dataset_folder=cfg.data.folder, augment=False,
            categories=getattr(cfg.data, "categories", None),
            occ_resolution=getattr(cfg.decoder, "voxel_resolution", 64),
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        # 1. Collect latents
        Z = collect_latents(model, loader, use_normals, device)
        N, D = Z.shape
        sigmas, PR, k90, k99, Vh = spectrum_stats(Z)
        print(f"  N={N}, D={D}, ‖μ‖={Z.mean(0).norm().item():.3f}")
        print(f"  σ_1={sigmas[0]:.3f}, σ_2={sigmas[1]:.3f}, σ_10={sigmas[min(9,len(sigmas)-1)]:.3f}, "
              f"σ_50={sigmas[min(49,len(sigmas)-1)]:.3f}, σ_100={sigmas[min(99,len(sigmas)-1)]:.3f}")
        print(f"  Participation ratio = {PR:.2f}   (vs D={D})")
        print(f"  90% variance reached by k={k90} components")
        print(f"  99% variance reached by k={k99} components")
        summary_rows.append((run, N, D, PR, k90, k99))

        # 2. Project per-head gradients into PCA basis (joint runs)
        if "active" in cfg.decoder and "sdf" in cfg.decoder.active and "pc" in cfg.decoder.active:
            # Reload loader (consumed)
            loader2 = torch.utils.data.DataLoader(
                dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
            grads = head_grads(run, cfg, model, loader2, device, use_normals)
            if grads:
                # Energy-in-top-k for each head
                # Vh: [k_components, D] from SVD of Z. Project g into PC basis: g @ Vh.T → [k_components]
                k_top = min(50, Vh.shape[0])
                Vh_top = Vh[:k_top]  # [k_top, D]
                print(f"  Per-head gradient energy in top-{k_top} PCs of Z:")
                for h, g in grads.items():
                    g = g.float()
                    if g.shape[0] != Vh.shape[1]:
                        # shape mismatch — skip
                        print(f"    {h}: shape mismatch g={g.shape} vs PCs={Vh.shape}")
                        continue
                    proj = Vh_top @ g  # [k_top]
                    total = g.pow(2).sum().item() + 1e-30
                    frac_top = (proj.pow(2).sum().item()) / total
                    # also cumulative within top
                    cum_e = (proj.pow(2).cumsum(0) / total)
                    k20 = int((cum_e >= 0.5 * frac_top).nonzero()[0, 0].item()) + 1 if frac_top > 0 else None
                    print(f"    {h:<14s}: ‖g‖={g.norm().item():.4f}  E_top{k_top}={frac_top*100:.1f}%  "
                          f"50%-of-top-energy in k={k20}")

        del model
        torch.cuda.empty_cache()

    print("\n=== Summary ===")
    print(f"{'run':<60s} {'N':>4s} {'D':>5s} {'PR':>7s} {'k90':>5s} {'k99':>5s}")
    for r, N, D, PR, k90, k99 in summary_rows:
        print(f"{r:<60s} {N:>4d} {D:>5d} {PR:>7.2f} {k90:>5d} {k99:>5d}")


if __name__ == "__main__":
    main()
