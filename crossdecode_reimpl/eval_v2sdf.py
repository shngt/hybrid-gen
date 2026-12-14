"""Recon-vs-GT eval for the shapenet_v2_sdf SDF run, on its OWN seeded-shuffle
val split (nested category dirs). Reuses recon_gt_reimpl.py helpers; enumerates
the val files via the same Objaverse loader used in training (so the split matches
exactly). Reports CD under both metrics + mesh-fail count.
"""
import argparse, os, json
import numpy as np, torch
from utils.objaverse import Objaverse
from recon_gt_reimpl import (load_model, latents, sdf_vol, extract_mesh_skimage,
                             sample_mesh, chamfer_l2sq, chamfer_linear)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='point_vec1024x32_dim1024_depth24_nb')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data', default='/scratch/09030/shngt/rotsync/shapenet_v2_sdf')
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--n_points', type=int, default=8192)
    p.add_argument('--max_shapes', type=int, default=300)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    # exact val split from the training loader (seeded shuffle inside __init__)
    ds = Objaverse(split='val', sdf_sampling=False, surface_sampling=False,
                   dataset_folder=args.data, return_sdf=False)
    files = [m[0] for m in ds.models]
    rng = np.random.default_rng(0)
    if args.max_shapes and len(files) > args.max_shapes:
        idx = rng.choice(len(files), args.max_shapes, replace=False)
        files = [files[i] for i in sorted(idx)]
    print(f"val files: {len(ds.models)}; evaluating {len(files)} | res {args.resolution}")

    m = load_model(args.model, args.ckpt)
    ours, lin, n_skip = [], [], 0
    for k, fp in enumerate(files):
        try:
            surf = np.load(fp)['surface_points'].astype(np.float32)
        except Exception as e:
            n_skip += 1; continue
        sin = torch.from_numpy(surf[rng.choice(surf.shape[0], 8192, replace=surf.shape[0] < 8192)]).float().unsqueeze(0).to('cuda')
        with torch.no_grad():
            x = latents(m, sin)
            vol = sdf_vol(m, x, args.resolution)
        mesh = extract_mesh_skimage(vol, args.resolution)
        if mesh is None or len(mesh.faces) == 0:
            n_skip += 1; continue
        recon = sample_mesh(mesh, args.n_points)
        gt = surf[rng.choice(surf.shape[0], args.n_points, replace=surf.shape[0] < args.n_points)]
        ours.append(chamfer_l2sq(recon, gt)); lin.append(chamfer_linear(recon, gt))
        if k % 50 == 0:
            print(f"  [{k}/{len(files)}] cd_ours={ours[-1]:.3f} cd_lin={lin[-1]:.5f}")

    o, l = np.array(ours), np.array(lin)
    summary = dict(ckpt=args.ckpt, n_eval=len(ours), n_skip=n_skip, resolution=args.resolution,
                   cd_ours_mean=float(o.mean()), cd_ours_median=float(np.median(o)), cd_ours_std=float(o.std()),
                   cd_lin_mean=float(l.mean()), cd_lin_median=float(np.median(l)))
    json.dump(dict(summary=summary, cd_ours=o.tolist()), open(args.out, 'w'), indent=2)
    print("\n===== SUMMARY =====")
    print(f"evaluated {len(ours)} (skip {n_skip})")
    print(f"CD ours   (l2sq x1e3): mean {summary['cd_ours_mean']:.3f}  med {summary['cd_ours_median']:.3f}  std {summary['cd_ours_std']:.3f}")
    print(f"CD linear (their /2) : mean {summary['cd_lin_mean']:.5f}  med {summary['cd_lin_median']:.5f}")
    print(f"reference: shp1 (canonical data) recon median ~0.85 (ours-metric)")
    print(f"written {args.out}")

if __name__ == '__main__':
    main()
