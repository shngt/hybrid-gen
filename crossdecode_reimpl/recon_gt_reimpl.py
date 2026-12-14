"""Reconstruction-vs-GT error on reimpl (sp53252) checkpoints.

For each shape: encode surface -> SDF marching-cubes mesh -> sample -> Chamfer
against GT surface_points (their raw-mesh npz).

Reports the SAME shape under TWO metrics on identical (recon, gt) arrays:
  - cd_ours   = chamfer_l2sq   (squared-L2, summed both ways, x1e3)  [utils/geometry.py]
  - cd_theirs = chamfer_linear (raw-L2, mean each way, /2)           [reimpl eval.py]

Also cross-checks marching-cubes libraries (skimage vs PyMCubes) on the SAME
SDF volume for the first --n_mc_check shapes: if the geometry pipelines are
equivalent, chamfer_l2sq(mesh_skimage, mesh_mcubes) ~ 0.

Geometry helpers (build_grid/extract_mesh/sample_mesh/chamfer_l2sq) are byte-for-byte
identical to utils/geometry.py (they were reimplemented to match it in consistency_reimpl.py).
"""
import argparse, csv, os
import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes
from scipy.spatial import cKDTree
from models import autoencoder as A

DEV = 'cuda'


# ── OUR geometry+metric (identical to utils/geometry.py) ─────────────────────
def build_grid(res):
    lin = torch.linspace(-1., 1., res, device=DEV)
    g = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)
    return g.reshape(-1, 3)

def extract_mesh_skimage(vol, res):
    if vol.min() >= 0 or vol.max() <= 0:
        return None
    v, f, _, _ = marching_cubes(vol, level=0.0)
    v = v / (res - 1) * 2.0 - 1.0
    m = trimesh.Trimesh(vertices=v, faces=f, process=False)
    comps = m.split(only_watertight=False)
    if len(comps) > 1:
        m = max(comps, key=lambda c: len(c.faces))
    return m

def sample_mesh(m, n):
    p, _ = trimesh.sample.sample_surface(m, n)
    return np.asarray(p, dtype=np.float32)

def chamfer_l2sq(pred, gt):
    """OURS: squared-L2, summed both directions, x1e3."""
    pred = torch.from_numpy(pred).float().unsqueeze(0)
    gt   = torch.from_numpy(gt).float().unsqueeze(0)
    d = torch.cdist(pred, gt)
    return (d.min(2)[0].pow(2).mean() + d.min(1)[0].pow(2).mean()).item() * 1e3


# ── THEIR metric (reimpl eval.py chamfer_distance) ───────────────────────────
def chamfer_linear(a, b):
    """THEIRS: raw-L2, mean each way, /2 (no scaling)."""
    ta, tb = cKDTree(a), cKDTree(b)
    d_ab = tb.query(a, k=1)[0]
    d_ba = ta.query(b, k=1)[0]
    return float((d_ab.mean() + d_ba.mean()) / 2.0)


# ── THEIR marching-cubes path (reimpl eval.py, PyMCubes) ─────────────────────
def extract_mesh_mcubes(vol_ij, res):
    """Reproduce reimpl eval.py mesh from an ij-ordered volume using PyMCubes.
    Optional cross-check; only runs if a PyMCubes-style `marching_cubes` is present."""
    import mcubes
    if not hasattr(mcubes, 'marching_cubes'):
        return None
    if vol_ij.min() >= 0 or vol_ij.max() <= 0:
        return None
    vol = np.transpose(vol_ij, (1, 0, 2))  # ij -> their (xy+permute) layout
    v, f = mcubes.marching_cubes(vol, 0)
    if len(v) == 0:
        return None
    gap = 2.0 / (res - 1)
    v = v * gap - 1.0
    return trimesh.Trimesh(v, f, process=False)


def load_model(name, pth):
    m = A.__dict__[name](pc_size=8192).to(DEV).eval()
    ck = torch.load(pth, map_location='cpu', weights_only=False)
    sd = ck.get('model', ck)
    miss, unexp = m.load_state_dict(sd, strict=False)
    print(f"  loaded {os.path.basename(pth)} (ep{ck.get('epoch')}): missing={len(miss)} unexpected={len(unexp)}")
    return m

@torch.no_grad()
def latents(model, surface):
    bn = model.encode(surface)
    return model.learn(bn['x'])

@torch.no_grad()
def sdf_vol(model, x, res, chunk=64**3):
    grid = build_grid(res)
    vals = []
    for j in range(0, grid.shape[0], chunk):
        vals.append(model.decode('sdf', x, grid[j:j+chunk].unsqueeze(0)).squeeze(-1).cpu())
    return torch.cat(vals, dim=1)[0].reshape(res, res, res).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='point_vec1024x32_dim1024_depth24_nb')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data', default='/scratch/09034/sp53252/hygen/shapenet_sph_pts_npz')
    p.add_argument('--csv', default='/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz_spher/shapenet_val_common_clean.csv')
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--n_points', type=int, default=8192)
    p.add_argument('--n_mc_check', type=int, default=0, help='shapes to cross-check skimage vs PyMCubes (0=off; needs PyMCubes)')
    p.add_argument('--max_shapes', type=int, default=None)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    ids = [r[1] for r in csv.reader(open(args.csv)) if r]
    if args.max_shapes:
        ids = ids[:args.max_shapes]
    print(f"{len(ids)} shapes | model={args.model} | res={args.resolution} | n_pts={args.n_points}")

    m = load_model(args.model, args.ckpt)
    rng = np.random.default_rng(0)
    rows, n_skip, mc_checks = [], 0, []

    for k, mid in enumerate(ids):
        fp = os.path.join(args.data, mid + '.obj.npz')
        if not os.path.exists(fp):
            n_skip += 1; continue
        d = np.load(fp)
        surf = d['surface_points'].astype(np.float32)
        sidx = rng.choice(surf.shape[0], 8192, replace=False)
        surface = torch.from_numpy(surf[sidx]).float().unsqueeze(0).to(DEV)

        with torch.no_grad():
            x = latents(m, surface)
            vol = sdf_vol(m, x, args.resolution)

        mesh = extract_mesh_skimage(vol, args.resolution)
        if mesh is None or len(mesh.faces) == 0:
            n_skip += 1; print(f"  [{k}] empty mesh {mid}"); continue

        recon = sample_mesh(mesh, args.n_points)
        gidx = rng.choice(surf.shape[0], args.n_points, replace=surf.shape[0] < args.n_points)
        gt = surf[gidx]

        cd_ours = chamfer_l2sq(recon, gt)
        cd_theirs = chamfer_linear(recon, gt)
        rows.append(dict(shape=mid, cd_ours=cd_ours, cd_theirs=cd_theirs))

        # geometry cross-check: same volume, other MC library
        if len(mc_checks) < args.n_mc_check:
            mesh_mc = extract_mesh_mcubes(vol, args.resolution)
            if mesh_mc is not None and len(mesh_mc.faces) > 0:
                recon_mc = sample_mesh(mesh_mc, args.n_points)
                mc_checks.append(chamfer_l2sq(recon, recon_mc))

        if k % 25 == 0:
            print(f"  [{k}/{len(ids)}] {mid}: cd_ours={cd_ours:.3f} cd_theirs={cd_theirs:.5f}")

    ours = np.array([r['cd_ours'] for r in rows])
    theirs = np.array([r['cd_theirs'] for r in rows])
    summary = dict(
        n_eval=len(rows), n_skip=n_skip, resolution=args.resolution, n_points=args.n_points,
        cd_ours_mean=float(ours.mean()), cd_ours_median=float(np.median(ours)), cd_ours_std=float(ours.std()),
        cd_theirs_mean=float(theirs.mean()), cd_theirs_median=float(np.median(theirs)), cd_theirs_std=float(theirs.std()),
        mc_check_mean=float(np.mean(mc_checks)) if mc_checks else None,
        mc_check_max=float(np.max(mc_checks)) if mc_checks else None,
        mc_check_n=len(mc_checks),
    )
    import json
    with open(args.out, 'w') as f:
        json.dump(dict(summary=summary, rows=rows), f, indent=2)

    print("\n===== SUMMARY =====")
    print(f"evaluated {summary['n_eval']} (skipped {n_skip})")
    print(f"CD ours   (l2sq x1e3): mean {summary['cd_ours_mean']:.3f}  med {summary['cd_ours_median']:.3f}  std {summary['cd_ours_std']:.3f}")
    print(f"CD theirs (lin /2)   : mean {summary['cd_theirs_mean']:.5f}  med {summary['cd_theirs_median']:.5f}  std {summary['cd_theirs_std']:.5f}")
    print(f"MC-lib cross-check (skimage vs mcubes, l2sq x1e3): mean {summary['mc_check_mean']} max {summary['mc_check_max']} over {summary['mc_check_n']} shapes")
    print(f"written {args.out}")


if __name__ == '__main__':
    main()
