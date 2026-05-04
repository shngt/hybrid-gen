"""For each fired sdf_occ_deadzone voxel, decide who is wrong: SDF or Occ.

When the deadzone hinge fires, by construction sign(sdf_pred) and the occ
decoder's binary call disagree at that voxel. We have ground truth
`sdf_grid_64` at exactly the same voxel centres, so we can settle each fire:

    sdf_correct = sign(sdf_pred) == sign(sdf_gt)
    occ_correct = (occ_prob > 0.5) == (sdf_gt < 0)

Among fires, exactly one of these is true (modulo |sdf_gt|≈0). Aggregating
across many batches tells us whether the high-leverage "deep / far"
fires are flagging real SDF errors, real Occ errors, or both.

Two views:
  * by count            — how often is each decoder wrong on fired voxels?
  * by hinge contribution — what share of the *loss magnitude* comes from
                            sdf-wrong vs occ-wrong fires? This is the one
                            that matters: deep-far sdf-wrong fires drive cv.

Stratified by |sdf_pred| band so we can see the regime where each decoder
is the failing one.

Usage:
    python -m eval.diagnose_sdf_occ_correctness <run_dir> [--ckpt N] [--n-batches 60]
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
import models as _model_registry  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--ckpt", type=int, default=None)
    ap.add_argument("--n-batches", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg_path = os.path.join(args.run_dir, "config.yaml")
    cfg = load_config(cfg_path, None)
    OmegaConf.update(cfg, "train.batch_size", args.batch_size)
    # Force no augment so sdf_grid_64 stays aligned (rotations aren't applied to grids).
    OmegaConf.update(cfg, "data.augment", False)

    if args.ckpt is None:
        epochs = []
        for fn in os.listdir(args.run_dir):
            if fn.startswith("checkpoint-") and fn.endswith(".pth"):
                tag = fn[len("checkpoint-"):-len(".pth")]
                if tag.isdigit():
                    epochs.append(int(tag))
        if not epochs:
            sys.exit("no checkpoint-<N>.pth")
        ckpt_epoch = max(epochs)
    else:
        ckpt_epoch = args.ckpt
    ckpt_path = os.path.join(args.run_dir, f"checkpoint-{ckpt_epoch}.pth")
    print(f"[corr] config={cfg_path}")
    print(f"[corr] checkpoint={ckpt_path}")

    device = torch.device(args.device)
    model = build_model(cfg, device=device)
    load_checkpoint(model, ckpt_path)
    model.train(True)

    occ_res = getattr(cfg.decoder, "voxel_resolution", 64) or 64
    R = occ_res
    use_normals = cfg.model.use_normals
    cell = 2.0 / R
    cell_mult = getattr(cfg.decoder, "sdf_occ_deadzone_cell_mult", 1.0)
    margin_mult = getattr(cfg.decoder, "sdf_occ_deadzone_margin_mult", None) or cell_mult
    sharpness = getattr(cfg.decoder, "sdf_occ_deadzone_sharpness", 20.0)
    n_samples = getattr(cfg.decoder, "sdf_occ_deadzone_n_samples", 4096)
    dead_zone = cell_mult * cell
    margin    = margin_mult * cell
    print(f"[corr] R={R}  cell={cell:.4f}  dead={dead_zone:.4f}  margin={margin:.4f}  "
          f"sharp={sharpness}  n_samples={n_samples}  bs={args.batch_size}")

    coords = torch.linspace(-1.0, 1.0, R, device=device)
    xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing="ij")
    voxel_centers = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)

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

    sdf_decoder = (model.module.sdf_decoder if hasattr(model, "module")
                   else model.sdf_decoder)

    band_keys = ["near", "mid", "far"]   # dead band can't fire by construction
    def _band_idx(abs_sdf):
        # 0=near, 1=mid, 2=far. Returns the same shape as abs_sdf.
        b = torch.zeros_like(abs_sdf, dtype=torch.long)
        b[(abs_sdf > 3 * cell) & (abs_sdf <= 10 * cell)] = 1
        b[abs_sdf > 10 * cell] = 2
        return b

    # Aggregators
    fires_total = 0
    fires_sdf_wrong_n = 0
    fires_occ_wrong_n = 0
    fires_tied_n      = 0   # |sdf_gt| effectively 0
    loss_sum_sdf_wrong = 0.0
    loss_sum_occ_wrong = 0.0
    loss_sum_tied      = 0.0

    by_band_count   = {k: {"sdf_wrong": 0, "occ_wrong": 0, "tied": 0} for k in band_keys}
    by_band_loss    = {k: {"sdf_wrong": 0.0, "occ_wrong": 0.0, "tied": 0.0} for k in band_keys}

    # GT |sdf| distribution at fired voxels
    abs_sdf_gt_at_fires_sw = []
    abs_sdf_gt_at_fires_ow = []

    it = iter(loader)
    n_done = 0
    n_skipped = 0
    while n_done < args.n_batches:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)

        (points, labels, surface, gt_pc, surface_normals, gt_normals, _, _,
         occ_gt_grid, sdf_gt_grid, *_) = batch
        if sdf_gt_grid.numel() == 0:
            n_skipped += 1
            continue
        n_done += 1

        surface = surface.to(device, non_blocking=True)
        surface_normals = surface_normals.to(device, non_blocking=True)
        sdf_gt_grid = sdf_gt_grid.to(device, non_blocking=True)
        surface_enc = (torch.cat([surface, surface_normals], dim=-1)
                       if use_normals else surface)

        with torch.no_grad():
            outputs = model(surface_enc, queries=None, active={"occ"})
            latent  = outputs["latent"]
            occ_log = outputs["occ"]
            B = latent.shape[0]

            occ_prob_flat = torch.sigmoid(occ_log.squeeze(1)).reshape(B, -1)
            sdf_gt_flat   = sdf_gt_grid.reshape(B, -1)

            idx = torch.randint(0, R ** 3, (B, n_samples), device=device)
            sampled_pts = voxel_centers[idx]
            sampled_occ = torch.gather(occ_prob_flat, 1, idx)
            sampled_sdf_gt = torch.gather(sdf_gt_flat, 1, idx)
            target = torch.tanh(sharpness * (0.5 - sampled_occ))

            sdf_pred = sdf_decoder(latent, sampled_pts)

            mask = (sdf_pred.abs() > dead_zone).float()
            hinge = torch.nn.functional.relu(margin - target * sdf_pred) * mask
            fired = (hinge > 0)

        # Flatten across batch
        sdf_p = sdf_pred[fired].cpu().numpy()
        occ_p = sampled_occ[fired].cpu().numpy()
        sdf_g = sampled_sdf_gt[fired].cpu().numpy()
        h_v   = hinge[fired].cpu().numpy()
        abs_sdf_p = np.abs(sdf_p)

        # Convention: sdf < 0 = inside, occ_prob > 0.5 = inside
        sdf_in   = (sdf_p < 0)
        occ_in   = (occ_p > 0.5)
        gt_eps   = 1e-6
        gt_in    = (sdf_g < -gt_eps)
        gt_out   = (sdf_g > gt_eps)
        gt_tied  = ~(gt_in | gt_out)

        sdf_correct = (sdf_in == gt_in) & ~gt_tied
        occ_correct = (occ_in == gt_in) & ~gt_tied
        sdf_wrong   = ~sdf_correct & ~gt_tied
        occ_wrong   = ~occ_correct & ~gt_tied

        # Bands by |sdf_pred|
        bands = np.where(abs_sdf_p <= 3 * cell, 0,
                  np.where(abs_sdf_p <= 10 * cell, 1, 2))

        fires_total += int(fired.sum().item())
        fires_sdf_wrong_n += int(sdf_wrong.sum())
        fires_occ_wrong_n += int(occ_wrong.sum())
        fires_tied_n      += int(gt_tied.sum())
        loss_sum_sdf_wrong += float(h_v[sdf_wrong].sum())
        loss_sum_occ_wrong += float(h_v[occ_wrong].sum())
        loss_sum_tied      += float(h_v[gt_tied].sum())

        for bi, bk in enumerate(band_keys):
            in_band = (bands == bi)
            by_band_count[bk]["sdf_wrong"] += int((in_band & sdf_wrong).sum())
            by_band_count[bk]["occ_wrong"] += int((in_band & occ_wrong).sum())
            by_band_count[bk]["tied"]      += int((in_band & gt_tied).sum())
            by_band_loss[bk]["sdf_wrong"]  += float(h_v[in_band & sdf_wrong].sum())
            by_band_loss[bk]["occ_wrong"]  += float(h_v[in_band & occ_wrong].sum())
            by_band_loss[bk]["tied"]       += float(h_v[in_band & gt_tied].sum())

        if sdf_wrong.any():
            abs_sdf_gt_at_fires_sw.append(np.abs(sdf_g[sdf_wrong]))
        if occ_wrong.any():
            abs_sdf_gt_at_fires_ow.append(np.abs(sdf_g[occ_wrong]))

        if n_done % 5 == 0:
            print(f"[corr] {n_done}/{args.n_batches}  "
                  f"fired={int(fired.sum().item())}  "
                  f"sdf_wrong={int(sdf_wrong.sum())}  "
                  f"occ_wrong={int(occ_wrong.sum())}  tied={int(gt_tied.sum())}")

    if n_skipped:
        print(f"[corr] skipped {n_skipped} batches missing sdf_grid_64")

    print()
    print(f"=== sdf_occ_deadzone fired-voxel correctness  "
          f"(checkpoint-{ckpt_epoch}, {n_done} batches) ===")
    if fires_total == 0:
        print("No fires.")
        return
    total_loss = loss_sum_sdf_wrong + loss_sum_occ_wrong + loss_sum_tied
    print(f"Fires total: {fires_total}")
    print(f"  by COUNT:           sdf_wrong={fires_sdf_wrong_n}  "
          f"occ_wrong={fires_occ_wrong_n}  tied(|gt|≈0)={fires_tied_n}")
    print(f"  by COUNT %:         sdf_wrong={100*fires_sdf_wrong_n/fires_total:.1f}%  "
          f"occ_wrong={100*fires_occ_wrong_n/fires_total:.1f}%  "
          f"tied={100*fires_tied_n/fires_total:.1f}%")
    print(f"  by LOSS share %:    sdf_wrong={100*loss_sum_sdf_wrong/total_loss:.1f}%  "
          f"occ_wrong={100*loss_sum_occ_wrong/total_loss:.1f}%  "
          f"tied={100*loss_sum_tied/total_loss:.1f}%")

    print()
    print("Stratified by |sdf_pred| band  (cell={:.4f}):".format(cell))
    print("  band     fired         sdf_wrong  occ_wrong   tied   |   "
          "loss-share: sdf_wrong  occ_wrong  tied")
    for bk in band_keys:
        bc = by_band_count[bk]; bl = by_band_loss[bk]
        n = bc["sdf_wrong"] + bc["occ_wrong"] + bc["tied"]
        ls = bl["sdf_wrong"] + bl["occ_wrong"] + bl["tied"]
        if n == 0:
            print(f"  {bk:<6s}   {n:>10d}    (no fires)")
            continue
        sw_pct  = 100 * bc["sdf_wrong"] / n
        ow_pct  = 100 * bc["occ_wrong"] / n
        tied_pct = 100 * bc["tied"] / n
        sw_lpct = 100 * bl["sdf_wrong"] / total_loss
        ow_lpct = 100 * bl["occ_wrong"] / total_loss
        tied_lpct = 100 * bl["tied"] / total_loss
        print(f"  {bk:<6s}   {n:>10d}    "
              f"{sw_pct:>7.1f}%  {ow_pct:>7.1f}%  {tied_pct:>5.1f}%   |   "
              f"           {sw_lpct:>7.1f}%  {ow_lpct:>7.1f}%  {tied_lpct:>5.1f}%")

    print()
    if abs_sdf_gt_at_fires_sw:
        a = np.concatenate(abs_sdf_gt_at_fires_sw)
        print(f"|sdf_gt| at sdf-wrong fires:  median={np.median(a):.4f}  "
              f"p90={np.quantile(a, 0.9):.4f}  max={a.max():.4f}  n={len(a)}")
    if abs_sdf_gt_at_fires_ow:
        a = np.concatenate(abs_sdf_gt_at_fires_ow)
        print(f"|sdf_gt| at occ-wrong fires:  median={np.median(a):.4f}  "
              f"p90={np.quantile(a, 0.9):.4f}  max={a.max():.4f}  n={len(a)}")


if __name__ == "__main__":
    main()
