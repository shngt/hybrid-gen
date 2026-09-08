"""Evaluate a pretrained VecSet model on the val split.

SDF mode: marching cubes → sample n_samples points → Chamfer vs GT surface.
PC mode:  random cube queries → predicted surface points → filter → Chamfer vs GT surface.

Also computes the exact training losses (loss_vol, loss_near, loss_surface) using
the same balanced sampling as Objaverse, so they can be cross-checked against log.txt.

GT surface points are taken directly from the .npz files (no augmentation).
Outputs (CSV + first-10 reconstructions) are written alongside the checkpoint.
"""

import argparse
import csv
import glob
import os

import mcubes
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import trimesh
from scipy.spatial import cKDTree
from tqdm import tqdm

from models import autoencoder

SDF_SIZE = 1024   # must match Objaverse(sdf_size=1024) used in main_ae.py


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',    type=str, required=True)
    parser.add_argument('--pth',      type=str, required=True)
    parser.add_argument('--mode',     choices=['sdf', 'pc', 'patch', 'joint'], required=True)
    parser.add_argument('--data_path', default='/scratch/09034/sp53252/hygen/shapenet_sph_pts_npz/')
    parser.add_argument('--split',    choices=['train', 'val'], default='val')
    parser.add_argument('--n_shapes', type=int, default=None,
                        help='Limit to first N shapes (None = all shapes in split)')
    # SDF-specific
    parser.add_argument('--resolution',    type=int,   default=128)
    # PC-specific
    parser.add_argument('--n_queries',     type=int,   default=100000)
    parser.add_argument('--filter_radius', type=float, default=1.1,
                        help='Drop predicted points with L2 norm > this (0 = off)')
    # Common
    parser.add_argument('--n_samples', type=int, default=50000,
                        help='Points sampled from each reconstruction and GT for Chamfer')
    parser.add_argument('--chamfer_subsample', type=int, default=2048,
                        help='Points per side for patch Chamfer in joint mode')
    parser.add_argument('--pc_size',   type=int, default=8192)
    parser.add_argument('--device',    default='cuda')
    parser.add_argument('--seed',      type=int, default=0)
    parser.add_argument('--compat',    action='store_true',
                        help='Remap original-repo checkpoint keys (decoder_cross_attn → decoders.sdf)')
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Chamfer distance
# ---------------------------------------------------------------------------

def chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Chamfer: mean of both one-sided nearest-neighbour distances."""
    tree_a = cKDTree(a)
    tree_b = cKDTree(b)
    d_ab = tree_b.query(a, k=1)[0]
    d_ba = tree_a.query(b, k=1)[0]
    return float((d_ab.mean() + d_ba.mean()) / 2.0)


# ---------------------------------------------------------------------------
# Balanced sampling — mirrors Objaverse.__getitem__ exactly
# ---------------------------------------------------------------------------

def sample_query_points(npz_path: str, rng: np.random.Generator):
    """Return (points [2048,3], sdf_labels [2048]) with balanced vol sampling."""
    with np.load(npz_path) as data:
        vol_points = data['vol_points']
        vol_sdf    = data['vol_sdf']
        near_points = data['near_points']
        near_sdf    = data['near_sdf']

    # ---- vol: 512 inside (sdf<0) + 512 outside (sdf>=0) -------------------
    pos_mask = vol_sdf < 0
    if pos_mask.sum() > SDF_SIZE // 2:
        ind = rng.choice(pos_mask.sum(), SDF_SIZE // 2, replace=False)
        pos_pts = vol_points[pos_mask][ind]
        pos_sdf = vol_sdf[pos_mask][ind]
    else:
        # fall back: sample from near (mirrors Objaverse fallback)
        pos_mask2 = near_sdf < 0
        if pos_mask2.sum() > SDF_SIZE // 2:
            ind = rng.choice(pos_mask2.sum(), SDF_SIZE // 2, replace=False)
            pos_pts = near_points[pos_mask2][ind]
            pos_sdf = near_sdf[pos_mask2][ind]
        else:
            ind = rng.choice(vol_points.shape[0], SDF_SIZE // 2, replace=False)
            pos_pts = vol_points[ind]
            pos_sdf = vol_sdf[ind]

    neg_mask = vol_sdf >= 0
    ind = rng.choice(neg_mask.sum(), SDF_SIZE // 2, replace=False)
    neg_pts = vol_points[neg_mask][ind]
    neg_sdf = vol_sdf[neg_mask][ind]

    vol_pts_s = np.concatenate([pos_pts, neg_pts], axis=0)   # [1024, 3]
    vol_sdf_s = np.concatenate([pos_sdf, neg_sdf], axis=0)   # [1024]

    # ---- near: 1024 random ------------------------------------------------
    ind = rng.choice(near_points.shape[0], SDF_SIZE, replace=False)
    near_pts_s = near_points[ind]
    near_sdf_s = near_sdf[ind]

    pts    = np.concatenate([vol_pts_s,  near_pts_s],  axis=0).astype(np.float32)
    labels = np.concatenate([vol_sdf_s,  near_sdf_s],  axis=0).astype(np.float32)
    return pts, labels          # [2048, 3], [2048]


# ---------------------------------------------------------------------------
# Training-loss computation (identical layout to engine_ae.py)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_train_losses(model, surface_in, pts, labels, device):
    """Run model with points_all = cat([pts, surface]) and return loss dict."""
    criterion = nn.L1Loss()
    pts_t    = torch.from_numpy(pts)[None].to(device)         # [1, 2048, 3]
    labels_t = torch.from_numpy(labels)[None].to(device)      # [1, 2048]

    points_all = torch.cat([pts_t, surface_in], dim=1)        # [1, 2048+pc_size, 3]
    out = model(surface_in, points_all, decoder_names=['sdf'])
    sdf = out['outputs']['sdf'].squeeze(-1)                    # [1, 2048+pc_size]

    loss_vol     = criterion(sdf[:, :SDF_SIZE],              labels_t[:, :SDF_SIZE]).item()
    loss_near    = criterion(sdf[:, SDF_SIZE:2*SDF_SIZE],    labels_t[:, SDF_SIZE:]).item()
    loss_surface = sdf[:, 2*SDF_SIZE:].abs().mean().item()
    loss_total   = loss_vol + 10 * loss_near + loss_surface

    return dict(loss_vol=loss_vol, loss_near=loss_near,
                loss_surface=loss_surface, loss_total=loss_total)


@torch.no_grad()
def compute_joint_train_losses(model, surface_in, pts, labels, device, chamfer_subsample=2048):
    criterion = nn.L1Loss()
    pts_t    = torch.from_numpy(pts)[None].to(device)
    labels_t = torch.from_numpy(labels)[None].to(device)

    points_all = torch.cat([pts_t, surface_in], dim=1)
    out = model(surface_in, points_all, decoder_names=['sdf', 'patch'])
    sdf = out['outputs']['sdf'].squeeze(-1)
    gen = out['outputs']['patch']

    loss_vol     = criterion(sdf[:, :SDF_SIZE],           labels_t[:, :SDF_SIZE]).item()
    loss_near    = criterion(sdf[:, SDF_SIZE:2*SDF_SIZE], labels_t[:, SDF_SIZE:]).item()
    loss_surface = sdf[:, 2*SDF_SIZE:].abs().mean().item()

    # Patch Chamfer (torch cdist, subsampled)
    pred = gen
    gt   = surface_in.float()
    if pred.shape[1] > chamfer_subsample:
        idx = torch.randperm(pred.shape[1], device=pred.device)[:chamfer_subsample]
        pred = pred[:, idx]
    if gt.shape[1] > chamfer_subsample:
        idx = torch.randperm(gt.shape[1], device=gt.device)[:chamfer_subsample]
        gt = gt[:, idx]
    dist      = torch.cdist(pred, gt)
    loss_patch = ((dist.min(2)[0].mean() + dist.min(1)[0].mean()) / 2).item()

    loss_total = loss_vol + 10 * loss_near + loss_surface + loss_patch
    return dict(loss_vol=loss_vol, loss_near=loss_near, loss_surface=loss_surface,
                loss_patch=loss_patch, loss_total=loss_total)


# ---------------------------------------------------------------------------
# Per-mode reconstruction helpers
# ---------------------------------------------------------------------------

def reconstruct_sdf(model, surface, grid, density, gap):
    with torch.no_grad():
        out = model(surface, grid, decoder_names=['sdf'])
        volume = out['outputs']['sdf'][0, :, 0]
        volume = volume.view(density + 1, density + 1, density + 1).permute(1, 0, 2).cpu().numpy()
    verts, faces = mcubes.marching_cubes(volume, 0)
    if len(verts) == 0:
        return None
    verts = verts * gap - 1.0
    return trimesh.Trimesh(verts, faces)


def reconstruct_pc(model, surface, queries_np, queries, filter_radius):
    with torch.no_grad():
        out = model(surface, queries, decoder_names=['pc'])
        displacement = out['outputs']['pc'][0].cpu().numpy()
    predicted = queries_np + displacement
    if filter_radius > 0:
        mask = np.linalg.norm(predicted, axis=1) <= filter_radius
        predicted = predicted[mask]
    return predicted


def reconstruct_patch(model, surface):
    with torch.no_grad():
        out = model(surface, decoder_names=['patch'])
    return out['outputs']['patch'][0].cpu().numpy()   # [N*K, 3]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True
    device = torch.device(args.device)

    # ---- Output paths (alongside the checkpoint) ---------------------------
    pth_abs   = os.path.abspath(args.pth)
    ckpt_dir  = os.path.dirname(pth_abs)
    ckpt_stem = os.path.splitext(os.path.basename(pth_abs))[0]
    tag       = f"{ckpt_stem}_eval_{args.mode}_{args.split}"

    recon_dir = os.path.join(ckpt_dir, f"{tag}_recons")
    os.makedirs(recon_dir, exist_ok=True)
    csv_path = os.path.join(ckpt_dir, f"{tag}.csv")

    # ---- Find files (mirrors objaverse.py split logic) ---------------------
    all_files = sorted(glob.glob(
        os.path.join(args.data_path, '**', '*.npz'), recursive=True))
    n_val = max(1, int(0.1 * len(all_files)))
    files = all_files[-n_val:] if args.split == 'val' else all_files[:-n_val]
    if args.n_shapes is not None:
        files = files[:args.n_shapes]
    print(f"Evaluating {len(files)} shapes ({args.split} split, mode={args.mode})")
    print(f"CSV        : {csv_path}")
    print(f"Recons dir : {recon_dir}  (first 10 shapes)")

    # ---- Load model --------------------------------------------------------
    model = autoencoder.__dict__[args.model](pc_size=args.pc_size)
    ckpt  = torch.load(pth_abs, map_location='cpu', weights_only=False)
    state = ckpt['model']
    if args.compat:
        state = autoencoder.remap_orig_state_dict(state)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)

    # ---- Pre-build SDF grid ------------------------------------------------
    if args.mode in ('sdf', 'joint'):
        density = args.resolution
        gap = 2.0 / density
        lin = np.linspace(-1, 1, density + 1, dtype=np.float32)
        xv, yv, zv = np.meshgrid(lin, lin, lin)
        grid_np = np.stack([xv, yv, zv]).reshape(3, -1).T
        grid = torch.from_numpy(grid_np)[None].to(device)
    else:
        density = gap = grid = None

    # ---- Pre-build PC query points -----------------------------------------
    if args.mode == 'pc':
        rng_q = np.random.default_rng(args.seed)
        queries_np = rng_q.uniform(-1, 1, size=(args.n_queries, 3)).astype(np.float32)
        queries = torch.from_numpy(queries_np)[None].to(device)
    else:
        queries_np = queries = None

    # ---- Eval loop ---------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    rows = []
    n_saved = 0

    for npz_path in tqdm(files):
        stem = os.path.splitext(os.path.basename(npz_path))[0]

        try:
            with np.load(npz_path) as data:
                surface_pts = data['surface_points'].astype(np.float32)
        except Exception as e:
            print(f"  skip {npz_path}: {e}")
            continue

        # Model input: random pc_size subset of surface points
        idx_in = rng.choice(surface_pts.shape[0], args.pc_size, replace=False)
        surface_in = torch.from_numpy(surface_pts[idx_in])[None].to(device)

        # GT for Chamfer: subsample surface points to n_samples
        replace_gt = surface_pts.shape[0] < args.n_samples
        idx_gt = rng.choice(surface_pts.shape[0], args.n_samples, replace=replace_gt)
        gt_pts = surface_pts[idx_gt]

        # ---- Training losses -----------------------------------------------
        train_losses = {}
        if args.mode == 'sdf':
            try:
                pts, labels = sample_query_points(npz_path, rng)
                train_losses = compute_train_losses(model, surface_in, pts, labels, device)
            except Exception as e:
                print(f"  loss computation failed for {npz_path}: {e}")
        elif args.mode == 'joint':
            try:
                pts, labels = sample_query_points(npz_path, rng)
                train_losses = compute_joint_train_losses(
                    model, surface_in, pts, labels, device, args.chamfer_subsample)
            except Exception as e:
                print(f"  loss computation failed for {npz_path}: {e}")

        # ---- Reconstruct + optionally save ---------------------------------
        if args.mode == 'sdf':
            mesh = reconstruct_sdf(model, surface_in, grid, density, gap)
            if mesh is None:
                print(f"  empty mesh: {npz_path}")
                continue
            recon_pts = np.asarray(mesh.sample(args.n_samples), dtype=np.float32)
            if n_saved < 10:
                mesh.export(os.path.join(recon_dir, f"{stem}.obj"))
                n_saved += 1

        elif args.mode == 'pc':
            recon_pts = reconstruct_pc(
                model, surface_in, queries_np, queries, args.filter_radius)
            if len(recon_pts) == 0:
                print(f"  no points after filter: {npz_path}")
                continue
            if len(recon_pts) > args.n_samples:
                idx_r = rng.choice(len(recon_pts), args.n_samples, replace=False)
                recon_pts = recon_pts[idx_r]
            if n_saved < 0:
                trimesh.PointCloud(recon_pts).export(
                    os.path.join(recon_dir, f"{stem}.ply"))
                n_saved += 1

        elif args.mode == 'patch':
            recon_pts = reconstruct_patch(model, surface_in)
            if len(recon_pts) > args.n_samples:
                idx_r = rng.choice(len(recon_pts), args.n_samples, replace=False)
                recon_pts = recon_pts[idx_r]
            if n_saved < 0:
                trimesh.PointCloud(recon_pts).export(
                    os.path.join(recon_dir, f"{stem}.ply"))
                n_saved += 1

        else:  # joint — must be last, uses continue above
            with torch.no_grad():
                out = model(surface_in, grid, decoder_names=['sdf', 'patch'])
                volume = out['outputs']['sdf'][0, :, 0]
                volume = volume.view(density+1, density+1, density+1).permute(1,0,2).cpu().numpy()
                patch_pts = out['outputs']['patch'][0].cpu().numpy()

            verts, faces = mcubes.marching_cubes(volume, 0)
            if len(verts) == 0:
                print(f"  empty mesh: {npz_path}")
                continue
            verts = verts * gap - 1.0
            mesh = trimesh.Trimesh(verts, faces)
            sdf_recon_pts = np.asarray(mesh.sample(args.n_samples), dtype=np.float32)

            if len(patch_pts) > args.n_samples:
                idx_r = rng.choice(len(patch_pts), args.n_samples, replace=False)
                patch_sub = patch_pts[idx_r]
            else:
                patch_sub = patch_pts

            if n_saved < 10:
                mesh.export(os.path.join(recon_dir, f"{stem}_sdf.obj"))
                trimesh.PointCloud(patch_pts).export(os.path.join(recon_dir, f"{stem}_patch.ply"))
                n_saved += 1

            cd_sdf   = chamfer_distance(sdf_recon_pts, gt_pts)
            cd_patch = chamfer_distance(patch_sub, gt_pts)
            row = {'shape': stem, 'chamfer_sdf': cd_sdf, 'chamfer_patch': cd_patch, **train_losses}
            rows.append(row)
            continue

        cd = chamfer_distance(recon_pts, gt_pts)
        row = {'shape': stem, 'chamfer': cd, **train_losses}
        rows.append(row)

    # ---- Write CSV ---------------------------------------------------------
    if args.mode == 'joint':
        fieldnames = ['shape', 'chamfer_sdf', 'chamfer_patch',
                      'loss_vol', 'loss_near', 'loss_surface', 'loss_patch', 'loss_total']
    else:
        fieldnames = ['shape', 'chamfer']
        if args.mode == 'sdf':
            fieldnames += ['loss_vol', 'loss_near', 'loss_surface', 'loss_total']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # ---- Report ------------------------------------------------------------
    print(f"\nShapes evaluated : {len(rows)}")
    if args.mode == 'joint':
        sdf_arr   = np.array([r['chamfer_sdf']   for r in rows])
        patch_arr = np.array([r['chamfer_patch'] for r in rows])
        print(f"Chamfer SDF   mean / median / std : {sdf_arr.mean():.6f} / {np.median(sdf_arr):.6f} / {sdf_arr.std():.6f}")
        print(f"Chamfer Patch mean / median / std : {patch_arr.mean():.6f} / {np.median(patch_arr):.6f} / {patch_arr.std():.6f}")
        if rows and 'loss_vol' in rows[0]:
            print(f"\n--- Training losses ---")
            for key in ('loss_vol', 'loss_near', 'loss_surface', 'loss_patch', 'loss_total'):
                vals = np.array([r[key] for r in rows])
                print(f"{key:20s}: {vals.mean():.6f}")
    else:
        arr = np.array([r['chamfer'] for r in rows])
        print(f"Chamfer mean     : {arr.mean():.6f}")
        print(f"Chamfer median   : {np.median(arr):.6f}")
        print(f"Chamfer std      : {arr.std():.6f}")
        if args.mode == 'sdf' and rows and 'loss_vol' in rows[0]:
            print(f"\n--- Training losses (should match log.txt) ---")
            for key in ('loss_vol', 'loss_near', 'loss_surface', 'loss_total'):
                vals = np.array([r[key] for r in rows])
                print(f"{key:20s}: {vals.mean():.6f}")
    print(f"\nCSV written to   : {csv_path}")


if __name__ == '__main__':
    main()
