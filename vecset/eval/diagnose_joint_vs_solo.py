"""Three diagnostics for joint sdf+pc+occ vs occ-only training of the slim DCGAN occ head.

Usage:
    python eval/diagnose_joint_vs_solo.py \
        --joint chairs_both_dcgan_slim --solo chairs_occ_only_dcgan_slim \
        [--max-shapes 100] [--out output/ae/analysis/joint_vs_solo.json]

Diagnostics:
  (1) Post-sigmoid prediction histograms, stratified by GT label (occupied / empty)
  (2) Per-decoder gradient norm |∂L/∂z|₂ at the encoder output (joint model only)
  (3) Recall stratified by depth-from-surface (using |sdf_gt| as proxy)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import models as model_registry  # noqa: F401
from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode


HIST_EDGES = np.linspace(0.0, 1.0, 21)  # 20 bins of width 0.05
SDF_BANDS  = [(0.00, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20),
              (0.20, 0.40), (0.40, 1.00)]


def chamfer_l2(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Bidirectional Chamfer L2 (single-batch)."""
    dist = torch.cdist(pred.float(), gt.float())
    return dist.min(dim=2)[0].mean() + dist.min(dim=1)[0].mean()


def load_model_and_data(run_name: str, device: torch.device):
    run_dir = Path('output/ae') / run_name
    cfg = load_config(str(run_dir / 'config.yaml'))
    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')
    ckpt = run_dir / 'checkpoint-999.pth'
    cfg.resume = str(ckpt)
    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, str(ckpt))

    occ_res = int(getattr(cfg.decoder, 'voxel_resolution', 64) or 64)
    dataset = ShapeNet(
        split='val', sdf_sampling=False, surface_sampling=True,
        surface_size=cfg.model.point_cloud_size, gt_pc_size=8192,
        dataset_folder=cfg.data.folder, augment=False,
        occ_resolution=occ_res,
        categories=getattr(cfg.data, 'categories', None),
    )
    return model, cfg, dataset


def run_pred_and_recall(run_name: str, max_shapes: int | None, device: torch.device):
    """Diagnostics 1 + 3: prediction histogram by GT, recall by |sdf| band."""
    model, cfg, dataset = load_model_and_data(run_name, device)
    use_normals = cfg.model.use_normals

    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    hist_pos = np.zeros(len(HIST_EDGES) - 1, dtype=np.int64)
    hist_neg = np.zeros(len(HIST_EDGES) - 1, dtype=np.int64)
    band_tp  = np.zeros(len(SDF_BANDS), dtype=np.int64)  # voxels predicted occ AND gt occ in band
    band_gt  = np.zeros(len(SDF_BANDS), dtype=np.int64)  # voxels gt occ in band

    n = 0
    for i, batch in enumerate(loader):
        if max_shapes and i >= max_shapes:
            break
        surface         = batch[2].to(device)
        surface_normals = batch[4].to(device)
        occ_gt          = batch[8]         # [1,R,R,R]
        sdf_gt_grid     = batch[9]         # [1,R,R,R]
        if occ_gt.numel() == 0 or sdf_gt_grid.numel() == 0:
            continue
        with torch.no_grad():
            latent  = model_encode(model, surface, surface_normals, use_normals)
            occ_out = model.occ_decoder(latent)
            probs   = torch.sigmoid(occ_out).squeeze().cpu().numpy()
        gt = occ_gt.squeeze().numpy().astype(bool)
        sdf_abs = np.abs(sdf_gt_grid.squeeze().numpy())

        # (1) histograms by GT label
        hist_pos += np.histogram(probs[ gt], bins=HIST_EDGES)[0]
        hist_neg += np.histogram(probs[~gt], bins=HIST_EDGES)[0]

        # (3) recall stratified by |sdf|
        pred = probs > 0.5
        for b, (lo, hi) in enumerate(SDF_BANDS):
            mask = gt & (sdf_abs >= lo) & (sdf_abs < hi)
            band_gt[b] += int(mask.sum())
            band_tp[b] += int((pred & mask).sum())
        n += 1
        if (n % 50) == 0:
            print(f"  {run_name}: {n}/{len(dataset)}", flush=True)

    band_recall = np.where(band_gt > 0, band_tp / np.maximum(band_gt, 1), np.nan)
    return dict(
        run=run_name, n_shapes=n,
        hist_edges=HIST_EDGES.tolist(),
        hist_gt_occupied=hist_pos.tolist(),
        hist_gt_empty=hist_neg.tolist(),
        sdf_bands=[list(b) for b in SDF_BANDS],
        band_gt_count=band_gt.tolist(),
        band_recall=band_recall.tolist(),
    )


def grad_norms_joint(run_name: str, n_batches: int, device: torch.device):
    """Diagnostic 2: |∂L_branch/∂latent|₂ for each train branch on the joint model."""
    model, cfg, dataset = load_model_and_data(run_name, device)
    if not (hasattr(model, 'sdf_decoder') and hasattr(model, 'pc_decoder')
            and hasattr(model, 'occ_decoder')):
        print(f"  {run_name}: not a joint model; skipping grad-norm diagnostic")
        return None
    use_normals = cfg.model.use_normals
    sdf_clamp = float(getattr(cfg.decoder, 'sdf_clamp', 0.1) or 0.1)

    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
    model.eval()  # ignore dropout/BN-train randomness for the gradient probe

    rows = []
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        points          = batch[0].to(device)         # [1, N, 3]
        sdf_gt          = batch[1].to(device)         # [1, N]
        surface         = batch[2].to(device)
        gt_pc           = batch[3].to(device)
        surface_normals = batch[4].to(device)
        occ_gt          = batch[8].to(device).float()  # [1, R, R, R]
        if occ_gt.numel() == 0:
            continue
        # Subsample SDF queries to bound memory in the per-batch grad pass.
        N = points.shape[1]
        if N > 4096:
            idx = torch.randperm(N, device=device)[:4096]
            points = points[:, idx]; sdf_gt = sdf_gt[:, idx]

        # Encode once with grad ON, then detach and clone the latent so we can
        # back-prop each branch loss to a leaf tensor matching the encoder output.
        latent_full = model_encode(model, surface, surface_normals, use_normals)

        # SDF branch
        z = latent_full.detach().clone().requires_grad_(True)
        sdf_pred = model.sdf_decoder(z, points)
        sp = sdf_pred.clamp(-sdf_clamp, sdf_clamp)
        sg = sdf_gt.clamp(-sdf_clamp, sdf_clamp)
        L_sdf = F.smooth_l1_loss(sp, sg)
        g_sdf = torch.autograd.grad(L_sdf, z)[0]
        g_sdf_norm = g_sdf.flatten(1).norm(dim=1).mean().item()

        # PC branch
        z = latent_full.detach().clone().requires_grad_(True)
        pc_pred = model.pc_decoder(z)
        L_pc = chamfer_l2(pc_pred[:, :, :3], gt_pc)
        g_pc = torch.autograd.grad(L_pc, z)[0]
        g_pc_norm = g_pc.flatten(1).norm(dim=1).mean().item()

        # Occ branch
        z = latent_full.detach().clone().requires_grad_(True)
        occ_logits = model.occ_decoder(z).squeeze(1)
        L_occ = F.binary_cross_entropy_with_logits(occ_logits, occ_gt)
        g_occ = torch.autograd.grad(L_occ, z)[0]
        g_occ_norm = g_occ.flatten(1).norm(dim=1).mean().item()

        rows.append((g_sdf_norm, g_pc_norm, g_occ_norm,
                     L_sdf.item(), L_pc.item(), L_occ.item()))

    arr = np.array(rows)  # [N, 6]
    return dict(
        run=run_name, n_batches=len(rows), batch_size=1,
        grad_norm_mean=dict(sdf=float(arr[:, 0].mean()),
                            pc=float(arr[:, 1].mean()),
                            occ=float(arr[:, 2].mean())),
        grad_norm_median=dict(sdf=float(np.median(arr[:, 0])),
                              pc=float(np.median(arr[:, 1])),
                              occ=float(np.median(arr[:, 2]))),
        loss_mean=dict(sdf=float(arr[:, 3].mean()),
                       pc=float(arr[:, 4].mean()),
                       occ=float(arr[:, 5].mean())),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--joint', required=True, help='Joint-trained run name')
    parser.add_argument('--solo',  required=True, help='Occ-only run name')
    parser.add_argument('--max-shapes', type=int, default=None)
    parser.add_argument('--n-grad-batches', type=int, default=20)
    parser.add_argument('--out', default='output/ae/analysis/joint_vs_solo.json')
    cli = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n=== {cli.joint}: prediction-distribution + recall-by-depth ===", flush=True)
    joint_pred = run_pred_and_recall(cli.joint, cli.max_shapes, device)
    print(f"\n=== {cli.solo}: prediction-distribution + recall-by-depth ===", flush=True)
    solo_pred  = run_pred_and_recall(cli.solo,  cli.max_shapes, device)
    print(f"\n=== {cli.joint}: per-decoder gradient norms ===", flush=True)
    grad_info  = grad_norms_joint(cli.joint, cli.n_grad_batches, device)

    out = dict(joint=joint_pred, solo=solo_pred, grad_norms=grad_info)
    Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
    with open(cli.out, 'w') as f:
        json.dump(out, f, indent=2)

    # ── Print summary ──────────────────────────────────────────────────────────
    print("\n── Diagnostic 1: prediction histograms, stratified by GT ────────────")
    print("    20 bins, [0.00, 0.05) ... [0.95, 1.00]; counts pooled across all shapes")
    print(f"\n    {'bin':<14} | {'JOINT_pos':>10} {'JOINT_neg':>10} | {'SOLO_pos':>10} {'SOLO_neg':>10}")
    jpos = np.array(joint_pred['hist_gt_occupied']); jneg = np.array(joint_pred['hist_gt_empty'])
    spos = np.array(solo_pred['hist_gt_occupied']);  sneg = np.array(solo_pred['hist_gt_empty'])
    jpos_p = jpos / max(jpos.sum(), 1); jneg_p = jneg / max(jneg.sum(), 1)
    spos_p = spos / max(spos.sum(), 1); sneg_p = sneg / max(sneg.sum(), 1)
    for i, (lo, hi) in enumerate(zip(HIST_EDGES[:-1], HIST_EDGES[1:])):
        print(f"    [{lo:.2f},{hi:.2f}) | "
              f"{jpos_p[i]*100:>9.2f}% {jneg_p[i]*100:>9.2f}% | "
              f"{spos_p[i]*100:>9.2f}% {sneg_p[i]*100:>9.2f}%")
    # mass below 0.5 among GT-occupied:
    cut = 10  # bin index for 0.5
    j_below = jpos[:cut].sum() / max(jpos.sum(), 1)
    s_below = spos[:cut].sum() / max(spos.sum(), 1)
    print(f"\n    GT-occupied mass below 0.5: JOINT={j_below*100:.2f}%, SOLO={s_below*100:.2f}%")
    # mass above 0.5 among GT-empty:
    j_above = jneg[cut:].sum() / max(jneg.sum(), 1)
    s_above = sneg[cut:].sum() / max(sneg.sum(), 1)
    print(f"    GT-empty   mass above 0.5: JOINT={j_above*100:.2f}%, SOLO={s_above*100:.2f}%")

    print("\n── Diagnostic 2: gradient norms |∂L_branch/∂latent|₂ (joint model) ──")
    if grad_info:
        gnm = grad_info['grad_norm_mean']; gnd = grad_info['grad_norm_median']
        lm  = grad_info['loss_mean']
        print(f"    n_batches={grad_info['n_batches']} bs={grad_info['batch_size']}")
        print(f"    {'branch':<6} {'L mean':>10} {'|∂L/∂z| mean':>14} {'|∂L/∂z| median':>16}")
        for k in ('sdf', 'pc', 'occ'):
            print(f"    {k:<6} {lm[k]:>10.5f} {gnm[k]:>14.5f} {gnd[k]:>16.5f}")
        ratios = (gnm['sdf']/gnm['occ'], gnm['pc']/gnm['occ'])
        print(f"    grad-norm ratios:  sdf/occ={ratios[0]:.2f}×  pc/occ={ratios[1]:.2f}×")

    print("\n── Diagnostic 3: recall stratified by |sdf_gt| (depth from surface) ─")
    print(f"    {'band':<12} {'gt_count':>10} {'JOINT_recall':>14} {'SOLO_recall':>14}")
    for b, (lo, hi) in enumerate(SDF_BANDS):
        jc = joint_pred['band_gt_count'][b]; jr = joint_pred['band_recall'][b]
        sc = solo_pred['band_gt_count'][b];  sr = solo_pred['band_recall'][b]
        print(f"    [{lo:.2f},{hi:.2f}) {jc:>10d} {jr*100:>13.2f}% {sr*100:>13.2f}%")

    print(f"\nSaved → {cli.out}")


if __name__ == '__main__':
    main()
