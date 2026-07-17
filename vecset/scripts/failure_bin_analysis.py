"""Per-shape failure binning + descriptor analysis for single-rep autoencoders.

For one checkpoint (SDF-only / PC-only / Occ-only), runs inference over the
val ("test") split, computes a per-shape reconstruction error, and bins the
shapes into 10 deciles ordered worst -> best. Each shape's GT surface cloud and
reconstructed geometry are written into the bin folder so failures can be
inspected. A set of interpretable GT shape descriptors is also computed so we
can characterise *what kind of shape* each model is worst at.

Error metric per rep:
  sdf : Chamfer-L2sq (x1e3) between MC mesh surface samples and GT cloud.
  pc  : Chamfer-L2sq (x1e3) between predicted cloud and GT cloud.
  occ : 1 - IoU(occ_grid_R) between sigmoid>0.5 prediction and GT occ grid.

Usage:
  python scripts/failure_bin_analysis.py configs/exp_sdf_only_1k.yaml \
      --rep sdf --out output/ae/analysis/failure_bins \
      [--mesh-resolution 256] [--occ-resolution 64] [--max-shapes N]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes
from tqdm import tqdm

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode
from utils.geometry import (build_grid, query_sdf_grid, extract_mesh,
                            sample_mesh_points, chamfer_l2sq)


# ── GT shape descriptors (rep-independent, so reps are comparable) ───────────

def gt_descriptors(gt_pc: np.ndarray, occ_grid: np.ndarray | None) -> dict:
    """Interpretable geometry stats computed from GT only."""
    d = {}
    # Bounding box extents + thinness from the GT surface cloud.
    mn, mx = gt_pc.min(0), gt_pc.max(0)
    ext = mx - mn
    d['ext_x'], d['ext_y'], d['ext_z'] = [float(e) for e in ext]
    d['bbox_diag'] = float(np.linalg.norm(ext))
    srt = np.sort(ext)
    d['thinness'] = float(srt[0] / (srt[2] + 1e-9))        # min/max extent
    d['aspect_midmax'] = float(srt[1] / (srt[2] + 1e-9))
    # PCA singular spread of the cloud (flatness / elongation).
    c = gt_pc - gt_pc.mean(0)
    s = np.linalg.svd(c, compute_uv=False)
    s = s / (s[0] + 1e-9)
    d['pca_s1'], d['pca_s2'] = float(s[1]), float(s[2])
    # Occupancy-grid descriptors: bulk vs thin/openwork, part count.
    if occ_grid is not None and occ_grid.size > 0:
        occ = occ_grid.astype(bool)
        n_occ = int(occ.sum())
        d['occ_frac'] = float(n_occ) / occ.size
        # surface voxels / occupied voxels: high => thin/sheet-like shells.
        eroded = ndimage.binary_erosion(occ)
        d['surf_to_vol'] = float((occ & ~eroded).sum()) / (n_occ + 1e-9)
        # connected components (separated parts: e.g. detached legs/arms/base).
        _, n_comp = ndimage.label(occ)
        d['n_components'] = int(n_comp)
    else:
        d['occ_frac'] = d['surf_to_vol'] = float('nan')
        d['n_components'] = -1
    return d


def occ_to_mesh(prob: np.ndarray) -> trimesh.Trimesh | None:
    """Marching cubes on an occupancy-probability grid at the 0.5 level."""
    if prob.min() >= 0.5 or prob.max() <= 0.5:
        return None
    R = prob.shape[0]
    verts, faces, _, _ = marching_cubes(prob, level=0.5)
    verts = verts / (R - 1) * 2.0 - 1.0
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def save_pc_ply(path: Path, pts: np.ndarray):
    trimesh.PointCloud(pts).export(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('overrides', nargs='*')
    ap.add_argument('--rep', required=True, choices=['sdf', 'pc', 'occ'])
    ap.add_argument('--out', default='output/ae/analysis/failure_bins')
    ap.add_argument('--mesh-resolution', type=int, default=256)
    ap.add_argument('--occ-resolution', type=int, default=64)
    ap.add_argument('--occ-threshold', type=float, default=0.5)
    ap.add_argument('--n-points', type=int, default=8192)
    ap.add_argument('--split', default='val')
    ap.add_argument('--max-shapes', type=int, default=None)
    ap.add_argument('--resume', default=None, help='checkpoint path override')
    cli = ap.parse_args()

    cfg = load_config(cli.config, cli.overrides or None)
    device = torch.device(cfg.device)
    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')

    ckpt = cli.resume or str(Path(cfg.output_dir) / 'checkpoint-999.pth')
    model = build_model(cfg, device); model.eval()
    load_checkpoint(model, ckpt)
    print(f'[{cli.rep}] loaded {ckpt}')

    use_normals = cfg.model.use_normals
    occ_loss_type = getattr(cfg.decoder, 'occ_loss_type', 'bce')

    # Always load occ_grid (for GT descriptors) even for sdf/pc reps.
    dataset = ShapeNet(
        split=cli.split, sdf_sampling=False,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cli.n_points, dataset_folder=cfg.data.folder, augment=False,
        occ_resolution=cli.occ_resolution,
        categories=getattr(cfg.data, 'categories', None),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False,
                                         num_workers=4, drop_last=False)
    n_eval = min(len(dataset), cli.max_shapes) if cli.max_shapes else len(dataset)
    print(f'Evaluating {n_eval}/{len(dataset)} shapes ({cli.split})')

    records = []   # per-shape dicts
    geoms = {}     # shape_id -> (gt_pc, recon_obj)  kept in mem then written per-bin

    for i, batch in enumerate(tqdm(loader, total=n_eval)):
        if i >= n_eval:
            break
        surface = batch[2].to(device)
        gt_pc = batch[3].numpy()[0]
        surface_normals = batch[4].to(device)
        label = batch[6][0]
        npz_path = batch[7][0]
        occ_gt = batch[8]
        shape_id = Path(npz_path).stem
        occ_grid_np = occ_gt.squeeze().numpy().astype(bool) if occ_gt.numel() > 0 else None

        with torch.no_grad():
            latent = model_encode(model, surface, surface_normals, use_normals)

            recon_pc = None
            recon_mesh = None
            if cli.rep == 'pc':
                pc_out = model.pc_decoder(latent).squeeze(0).cpu().numpy()
                recon_pc = pc_out[:, :3]
                err = chamfer_l2sq(recon_pc, gt_pc)
            elif cli.rep == 'sdf':
                sdf_vol = query_sdf_grid(model, latent, cli.mesh_resolution, device)
                recon_mesh = extract_mesh(sdf_vol, cli.mesh_resolution)
                if recon_mesh is None or len(recon_mesh.faces) == 0:
                    err = float('inf')   # total failure: no zero crossing
                else:
                    pred_pts = sample_mesh_points(recon_mesh, cli.n_points)
                    err = chamfer_l2sq(pred_pts, gt_pc)
            elif cli.rep == 'occ':
                occ_out = model.occ_decoder(latent)
                if occ_loss_type in ('sdf_l1', 'sdf_l2'):
                    prob = (-occ_out.squeeze().cpu().numpy())  # sdf: inside<0
                    prob = (prob > 0).astype(np.float32)       # binary-ish
                    occ_pred = occ_out.squeeze().cpu().numpy() <= 0
                else:
                    prob_full = torch.sigmoid(occ_out).squeeze().cpu().numpy()
                    occ_pred = prob_full > cli.occ_threshold
                    prob = prob_full
                inter = (occ_pred & occ_grid_np).sum()
                union = (occ_pred | occ_grid_np).sum()
                iou = float(inter) / float(union) if union > 0 else 1.0
                err = 1.0 - iou
                recon_mesh = occ_to_mesh(prob)

        rec = {'shape_id': shape_id, 'label': str(label), 'error': float(err),
               'npz_path': npz_path}
        rec.update(gt_descriptors(gt_pc, occ_grid_np))
        records.append(rec)
        geoms[shape_id] = (gt_pc, recon_pc, recon_mesh, occ_grid_np)

    # ── Rank + bin into deciles (worst first) ───────────────────────────────
    records.sort(key=lambda r: r['error'], reverse=True)
    n = len(records)
    out_root = Path(cli.out) / cli.rep
    out_root.mkdir(parents=True, exist_ok=True)

    for rank, rec in enumerate(records):
        b = min(9, rank * 10 // n)   # decile index 0..9 (0 = worst 10%)
        rec['rank'] = rank
        rec['bin'] = b
        lo, hi = b * 10, b * 10 + 10
        bin_dir = out_root / f'bin{b:02d}_{lo:03d}-{hi:03d}pct'
        sdir = bin_dir / rec['shape_id']
        sdir.mkdir(parents=True, exist_ok=True)
        gt_pc, recon_pc, recon_mesh, occ_grid_np = geoms[rec['shape_id']]
        save_pc_ply(sdir / 'gt.ply', gt_pc)
        if recon_pc is not None:
            save_pc_ply(sdir / 'recon_pc.ply', recon_pc)
        if recon_mesh is not None and len(recon_mesh.faces) > 0:
            recon_mesh.export(str(sdir / 'recon_mesh.obj'))
        with open(sdir / 'meta.json', 'w') as f:
            json.dump(rec, f, indent=2)

    # ── Dump full table ─────────────────────────────────────────────────────
    with open(out_root / 'all_shapes.json', 'w') as f:
        json.dump(records, f, indent=2)

    # CSV for quick inspection
    keys = ['rank', 'bin', 'shape_id', 'error', 'bbox_diag', 'thinness',
            'aspect_midmax', 'pca_s1', 'pca_s2', 'occ_frac', 'surf_to_vol',
            'n_components', 'ext_x', 'ext_y', 'ext_z']
    import csv
    with open(out_root / 'all_shapes.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        w.writeheader()
        for r in records:
            w.writerow(r)

    errs = np.array([r['error'] for r in records if np.isfinite(r['error'])])
    n_inf = sum(1 for r in records if not np.isfinite(r['error']))
    print(f'[{cli.rep}] done. n={n} finite={len(errs)} inf(failed-MC)={n_inf}')
    print(f'  error mean={errs.mean():.4f} median={np.median(errs):.4f} '
          f'max={errs.max():.4f}')
    print(f'  written -> {out_root}')


if __name__ == '__main__':
    main()
