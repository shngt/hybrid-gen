"""Probe per-head latent gradient norm + pairwise cosines at a late checkpoint.

Loads ep999 of a run, feeds N batches through the encoder, then for each
loss head computes its loss and `latent.grad` via autograd. Reports:
  * per-head ‖∂L_h/∂latent‖  (raw and lambda-scaled)
  * pairwise cosines between gradient vectors averaged across batches

Tells which head is yanking the encoder hardest and whether heads pull in
the same or opposing directions.

Usage:  python scripts/probe_head_gradients.py
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import models as _model_registry  # noqa: F401
from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint
from engines.engine_ae import (
    chamfer_loss, surfel_loss,
    cross_decoder_consistency,
    sdf_occ_pairwise_monotonic_consistency,
)


RUNS = [
    "chairs_both_dcgan_seed1",
    "chairs_both_dcgan_monotonic_pred_prob_nodetach_cross100_wt0.5",
]
N_BATCHES = 4   # average per-head grad norms over this many batches
BATCH_SIZE = 8


def encode_to_leaf(model, surface, surface_normals, use_normals):
    """Run encoder, then detach to get a leaf tensor that requires grad."""
    if use_normals:
        x = torch.cat([surface, surface_normals], dim=-1)
    else:
        x = surface
    feats = model.encoder(x)
    return feats.detach().requires_grad_(True)


def grad_norm(loss, leaf):
    g, = torch.autograd.grad(loss, leaf, retain_graph=True, create_graph=False,
                              allow_unused=True)
    if g is None:
        return torch.zeros_like(leaf)
    return g


def cosine(a, b):
    a, b = a.flatten(), b.flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-12)).item()


@torch.enable_grad()
def probe_run(run: str, n_batches: int = N_BATCHES, batch_size: int = BATCH_SIZE):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(f"output/ae/{run}/config.yaml")
    cfg.resume = f"output/ae/{run}/checkpoint-999.pth"
    if cfg.model.arch == "pointnet_deepsdf_256":
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, "model.arch", "pointnet_deepsdf")
    model = build_model(cfg, device).eval()
    load_checkpoint(model, cfg.resume)
    use_normals = cfg.model.use_normals
    sdf_clamp = cfg.decoder.sdf_clamp
    active = set(cfg.decoder.active)
    lambda_near = cfg.decoder.lambda_near
    lambda_pc = cfg.decoder.lambda_pc
    lambda_normal_pc = cfg.decoder.lambda_normal_pc
    lambda_occ = getattr(cfg.decoder, "lambda_occ", 1.0)
    lambda_consistency = getattr(cfg.decoder, "lambda_consistency", 0.0)
    lambda_normal = getattr(cfg.decoder, "lambda_normal", 0.0)
    sdf_occ_w = getattr(cfg.decoder, "sdf_occ_consistency_weight", 0.0)
    sdf_occ_type = getattr(cfg.decoder, "sdf_occ_consistency_type", "")
    occ_pos_weight = getattr(cfg.decoder, "occ_pos_weight", None)

    dataset = ShapeNet(
        split="val", sdf_sampling=True, sdf_size=1024,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=8192, dataset_folder=cfg.data.folder, augment=False,
        categories=getattr(cfg.data, "categories", None),
        occ_resolution=getattr(cfg.decoder, "voxel_resolution", 64),
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    pw = (torch.tensor([float(occ_pos_weight)], device=device)
          if occ_pos_weight is not None else None)
    occ_crit = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    sdf_crit = torch.nn.L1Loss()

    HEADS = ["sdf", "chamfer", "normal_pc", "occ"]
    use_cross_cons = getattr(cfg.decoder, "use_consistency", False) and lambda_consistency > 0
    if use_cross_cons:
        HEADS += ["cross_cons"]
    if sdf_occ_w > 0 and sdf_occ_type == "monotonic":
        HEADS += ["sdf_occ_mono"]

    grads = {h: [] for h in HEADS}
    losses_log = {h: [] for h in HEADS}

    bi = 0
    for batch in loader:
        if bi >= n_batches:
            break
        points, labels, surface, gt_pc, surface_normals, gt_normals, _, _, occ_gt_grid, sdf_gt_grid, *_ = batch
        points = points.to(device); labels = labels.to(device)
        surface = surface.to(device); gt_pc = gt_pc.to(device)
        surface_normals = surface_normals.to(device)
        occ_gt_grid = occ_gt_grid.to(device)
        sdf_gt_grid = sdf_gt_grid.to(device) if sdf_gt_grid.numel() else None
        B = surface.shape[0]

        latent = encode_to_leaf(model, surface, surface_normals, use_normals)

        # SDF
        sdf_q = points  # vol+near for train; here points are vol-only from dataset
        sdf_pred = model.sdf_decoder(latent, sdf_q)
        out = sdf_pred.clamp(-sdf_clamp, sdf_clamp)
        gt  = labels.clamp(-sdf_clamp, sdf_clamp)
        L_sdf = sdf_crit(out, gt)
        g_sdf = grad_norm(L_sdf, latent)
        grads["sdf"].append(g_sdf); losses_log["sdf"].append(L_sdf.item())

        # PC + normal_pc
        pc_out = model.pc_decoder(latent)
        if use_normals:
            L_ch, L_npc = surfel_loss(pc_out[:, :, :3], pc_out[:, :, 3:], gt_pc, gt_normals.to(device))
            g_ch = grad_norm(L_ch, latent)
            g_npc = grad_norm(L_npc, latent)
            grads["chamfer"].append(g_ch); losses_log["chamfer"].append(L_ch.item())
            grads["normal_pc"].append(g_npc); losses_log["normal_pc"].append(L_npc.item())
        else:
            L_ch = chamfer_loss(pc_out[:, :, :3], gt_pc)
            g_ch = grad_norm(L_ch, latent)
            grads["chamfer"].append(g_ch); losses_log["chamfer"].append(L_ch.item())

        # OCC
        if "occ" in active:
            occ_logits = model.occ_decoder(latent)
            occ_target = occ_gt_grid.unsqueeze(1).float()
            L_occ = occ_crit(occ_logits, occ_target)
            g_occ = grad_norm(L_occ, latent)
            grads["occ"].append(g_occ); losses_log["occ"].append(L_occ.item())

        # Cross-cons (SDF↔PC). Returns (loss, norm_align).
        if "cross_cons" in HEADS:
            bidir = getattr(cfg.decoder, "bidirectional_consistency", False)
            try:
                L_cross, L_cross_na = cross_decoder_consistency(
                    model, latent, pc_out, lambda_normal,
                    bidirectional=bidir,
                )
                if L_cross.requires_grad:
                    g_cross = grad_norm(L_cross, latent)
                    grads["cross_cons"].append(g_cross)
                    losses_log["cross_cons"].append(L_cross.item())
            except Exception as e:
                print(f"  [cross-cons failed: {type(e).__name__}: {e}]")

        # SDF↔Occ monotonic
        if "sdf_occ_mono" in HEADS and "occ" in active:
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
                L_mono, _abs_dl = sdf_occ_pairwise_monotonic_consistency(
                    model, latent, occ_logits,
                    sdf_grid_gt=(sdf_gt_grid if mono_kwargs["use_gt_sdf"] else None),
                    **mono_kwargs,
                )
                if L_mono.requires_grad:
                    g_mono = grad_norm(L_mono, latent)
                    grads["sdf_occ_mono"].append(g_mono)
                    losses_log["sdf_occ_mono"].append(L_mono.item())
                else:
                    print(f"  [mono cons: no valid pairs (zero loss)]")
            except Exception as e:
                print(f"  [mono cons failed: {type(e).__name__}: {e}]")

        bi += 1

    # Aggregate: mean grad norm per head, and pairwise cosines
    lambdas = {"sdf": 1.0, "chamfer": lambda_pc, "normal_pc": lambda_normal_pc,
               "occ": lambda_occ, "sdf_occ_mono": sdf_occ_w, "cross_cons": lambda_consistency}

    print(f"\n=== {run} (ep999, {bi} batches × B={batch_size}) ===")
    print(f"{'head':<14s} {'loss':>9s} {'‖∂L/∂z‖':>11s} {'λ·‖∂L/∂z‖':>12s}")
    valid_heads = [h for h in HEADS if grads[h]]
    norms = {}
    for h in valid_heads:
        g_stack = torch.stack([g.flatten() for g in grads[h]])  # [B, D]
        n = g_stack.norm(dim=-1).mean().item()
        norms[h] = n
        lam = lambdas.get(h, 1.0)
        L = np.mean(losses_log[h])
        print(f"{h:<14s} {L:>9.4f} {n:>11.4f} {lam*n:>12.4f}")

    # Pairwise cosines (averaged across batches)
    print(f"\nPairwise cosine ⟨∂L_a/∂z, ∂L_b/∂z⟩:")
    header = "       " + " ".join(f"{h:>11s}" for h in valid_heads)
    print(header)
    for ha in valid_heads:
        row = [f"{ha:<6s}"]
        for hb in valid_heads:
            if ha == hb:
                row.append(f"{'-':>11s}")
                continue
            cs = []
            ga = grads[ha]; gb = grads[hb]
            for i in range(min(len(ga), len(gb))):
                cs.append(cosine(ga[i], gb[i]))
            row.append(f"{np.mean(cs):>11.3f}")
        print(" ".join(row))


def main():
    torch.manual_seed(0)
    for run in RUNS:
        probe_run(run)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
