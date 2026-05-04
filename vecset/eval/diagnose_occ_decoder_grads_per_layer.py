"""Per-layer breakdown of how the deadzone hinge updates the occ decoder.

The DCGAN occ decoder is a coarse→fine stack:
    fc        : latent → 4³  (most compressed, every voxel comes from this)
    blocks.0  : 4³  → 8³
    blocks.1  : 8³  → 16³
    blocks.2  : 16³ → 32³
    blocks.3  : 32³ → 64³
    to_occ    : 1×1×1 conv at 64³  (per-voxel logit)

Sparse hinge fires (~75 voxels of 262k) should disproportionately reach the
later, higher-resolution layers (each fired voxel routes through few channels
in `to_occ`) and barely reach the early layers (each fc neuron averages over
the full volume). This script measures that split.

For each batch, computes ||∂L/∂group|| for both:
  * BCE supervision (with λ_occ)
  * sdf_occ_deadzone hinge (with sdf_occ_consistency_weight)

Reports per-group mean/cv and the dz/bce ratio per layer.

Usage:
    python -m eval.diagnose_occ_decoder_grads_per_layer <run_dir> [--ckpt N]
"""

import argparse
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint
from engines.engine_ae import sdf_occ_deadzone_consistency
import models as _model_registry  # noqa: F401


def _grouped_params(occ_decoder):
    """Group the DCGAN decoder's parameters by top-level submodule."""
    groups = {"fc": [], "blocks.0": [], "blocks.1": [], "blocks.2": [],
              "blocks.3": [], "to_occ": [], "other": []}
    for name, p in occ_decoder.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("fc."):
            groups["fc"].append(p)
        elif name.startswith("blocks.0."):
            groups["blocks.0"].append(p)
        elif name.startswith("blocks.1."):
            groups["blocks.1"].append(p)
        elif name.startswith("blocks.2."):
            groups["blocks.2"].append(p)
        elif name.startswith("blocks.3."):
            groups["blocks.3"].append(p)
        elif name.startswith("to_occ."):
            groups["to_occ"].append(p)
        else:
            groups["other"].append(p)
    # drop empty groups
    return {k: v for k, v in groups.items() if v}


def _group_grad_norm(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    sq = 0.0
    for g in grads:
        if g is None:
            continue
        sq += g.detach().float().pow(2).sum().item()
    return float(sq) ** 0.5


def _summary(name, vals):
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return f"{name:<26s}  no samples"
    m = arr.mean()
    s = arr.std(ddof=1) if arr.size > 1 else 0.0
    cv = (s / m) if m > 0 else 0.0
    return (f"{name:<26s}  mean={m:9.4f}  std={s:9.4f}  cv={cv:5.2f}  "
            f"min={arr.min():9.4f}  max={arr.max():9.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", type=int, default=None)
    ap.add_argument("--n-batches", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-space", choices=["prob", "logit"], default=None,
                    help="Override sdf_occ_deadzone_target_space; default reads from cfg")
    ap.add_argument("--logit-scale", type=float, default=None,
                    help="Override sdf_occ_deadzone_logit_scale; default reads from cfg")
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
        if not epochs:
            sys.exit("no checkpoint")
        ckpt_epoch = max(epochs)
    else:
        ckpt_epoch = args.ckpt
    ckpt_path = os.path.join(args.run_dir, f"checkpoint-{ckpt_epoch}.pth")
    print(f"[occlayer] config={cfg_path}")
    print(f"[occlayer] checkpoint={ckpt_path}")

    device = torch.device(args.device)
    model = build_model(cfg, device=device)
    load_checkpoint(model, ckpt_path)
    model.train(True)

    use_normals = cfg.model.use_normals
    R = getattr(cfg.decoder, "voxel_resolution", 64) or 64

    cell_mult = getattr(cfg.decoder, "sdf_occ_deadzone_cell_mult", 1.0)
    margin_mult = getattr(cfg.decoder, "sdf_occ_deadzone_margin_mult", None)
    sharpness = getattr(cfg.decoder, "sdf_occ_deadzone_sharpness", 20.0)
    n_samples = getattr(cfg.decoder, "sdf_occ_deadzone_n_samples", 4096)
    detach_sdf = getattr(cfg.decoder, "sdf_occ_deadzone_detach_sdf", False)
    sdf_occ_w = getattr(cfg.decoder, "sdf_occ_consistency_weight",
                        getattr(cfg.decoder, "lambda_consistency", 1.0))
    lambda_occ = getattr(cfg.decoder, "lambda_occ", 1.0)

    target_space = (args.target_space if args.target_space is not None
                    else getattr(cfg.decoder, "sdf_occ_deadzone_target_space", "logit"))
    logit_scale  = (args.logit_scale  if args.logit_scale  is not None
                    else getattr(cfg.decoder, "sdf_occ_deadzone_logit_scale", 5.0))

    ds = ShapeNet(
        split="train",
        sdf_sampling=True, sdf_size=cfg.decoder.sdf_size,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cfg.decoder.gt_pc_size,
        dataset_folder=cfg.data.folder,
        csv_path=getattr(cfg.data, "train_csv", None),
        augment=False,
        occ_resolution=R,
        categories=getattr(cfg.data, "categories", None),
    )
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=True,
        num_workers=getattr(cfg.data, "num_workers", 4),
        pin_memory=True, drop_last=True,
    )

    occ_decoder = (model.module.occ_decoder if hasattr(model, "module")
                   else model.occ_decoder)
    groups = _grouped_params(occ_decoder)
    n_per_group = {k: sum(p.numel() for p in v) for k, v in groups.items()}
    print(f"[occlayer] groups & param counts:")
    for k, n in n_per_group.items():
        print(f"           {k:<10s}  {n/1e3:>7.1f}k")
    print(f"[occlayer] sdf_occ_w={sdf_occ_w}  lambda_occ={lambda_occ}  "
          f"detach_sdf={detach_sdf}  bs={args.batch_size}  R={R}")
    print(f"[occlayer] target_space={target_space}  logit_scale={logit_scale}")

    bce = torch.nn.BCEWithLogitsLoss()

    norms_bce = {k: [] for k in groups}
    norms_dz  = {k: [] for k in groups}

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
        occ_gt_grid = occ_gt_grid.to(device, non_blocking=True)
        surface_enc = (torch.cat([surface, surface_normals], dim=-1)
                       if use_normals else surface)

        outputs = model(surface_enc, queries=None, active={"occ"})
        latent  = outputs["latent"]
        occ_log = outputs["occ"]

        loss_bce = lambda_occ * bce(occ_log, occ_gt_grid.unsqueeze(1))
        for k, plist in groups.items():
            norms_bce[k].append(_group_grad_norm(loss_bce, plist))

        dz_loss, _ = sdf_occ_deadzone_consistency(
            model, latent, occ_log,
            n_samples=n_samples, sharpness=sharpness,
            cell_mult=cell_mult, margin_mult=margin_mult,
            detach_sdf=detach_sdf,
            target_space=target_space, logit_scale=logit_scale,
        )
        scaled_dz = sdf_occ_w * dz_loss
        for k, plist in groups.items():
            norms_dz[k].append(_group_grad_norm(scaled_dz, plist))

        if n_done % 5 == 0:
            print(f"[occlayer] {n_done}/{args.n_batches}  "
                  + "  ".join(f"{k}:dz={norms_dz[k][-1]:.4f}" for k in groups))

    # ─── summary ─────────────────────────────────────────
    print()
    print(f"=== Per-layer occ-decoder gradient magnitude  "
          f"(checkpoint-{ckpt_epoch}, {n_done} batches @ bs={args.batch_size}) ===")

    print()
    print("(a) BCE supervision  ||∂L_bce·λ_occ / ∂group||")
    for k in groups:
        print(_summary(f"  {k}", norms_bce[k]))
    print()
    print("(b) Deadzone hinge   ||∂L_dz·w / ∂group||")
    for k in groups:
        print(_summary(f"  {k}", norms_dz[k]))
    print()
    print("(c) Per-batch ratio  dz / bce  (per group)")
    for k in groups:
        ratios = [d / max(b, 1e-12) for d, b in zip(norms_dz[k], norms_bce[k])]
        print(_summary(f"  {k}", ratios))
    print()
    print("(d) Mean-of-means budget share within each loss "
          "(% of total grad mass over groups)")
    bce_means = {k: float(np.mean(norms_bce[k])) for k in groups}
    dz_means  = {k: float(np.mean(norms_dz[k]))  for k in groups}
    bce_total = sum(bce_means.values())
    dz_total  = sum(dz_means.values())
    print(f"  {'group':<10s}  {'BCE %':>8s}  {'DZ %':>8s}  "
          f"{'BCE mean':>10s}  {'DZ mean':>10s}  {'params (k)':>10s}")
    for k in groups:
        bp = 100 * bce_means[k] / bce_total if bce_total else 0
        dp = 100 * dz_means[k] / dz_total   if dz_total  else 0
        print(f"  {k:<10s}  {bp:>7.1f}%  {dp:>7.1f}%  "
              f"{bce_means[k]:>10.4f}  {dz_means[k]:>10.4f}  "
              f"{n_per_group[k]/1e3:>10.1f}")


if __name__ == "__main__":
    main()
