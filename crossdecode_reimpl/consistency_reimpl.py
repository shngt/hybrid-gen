"""PC<->SDF inter-decoder consistency for the sp53252 VecSet checkpoints.

Metric (matches our eval_{cross_,}consistency): chamfer_l2sq(patch-decoder points,
SDF-mesh surface points), x10^3. Intrinsic to the model (no GT), so it is unaffected
by the watertight-vs-raw preprocessing difference — we feed each model its own
training-distribution input (their flat data).

  --mode separate : sdf mesh from shp1  + patch cloud from patch1  (independent latents)
  --mode joint    : sdf mesh + patch cloud from joint_nocon        (shared latent, no cons loss)
"""
import argparse, csv, json, os
import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes
from models import autoencoder as A

DEV = 'cuda'

# ── geometry helpers (reimplemented to match utils/geometry.py exactly) ──
def build_grid(res):
    lin = torch.linspace(-1., 1., res, device=DEV)
    g = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)
    return g.reshape(-1, 3)

def extract_mesh(vol, res):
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
    return np.asarray(p)

def chamfer_l2sq(pred, gt):
    pred = torch.from_numpy(pred).float().unsqueeze(0)
    gt   = torch.from_numpy(gt).float().unsqueeze(0)
    d = torch.cdist(pred, gt)
    return (d.min(2)[0].pow(2).mean() + d.min(1)[0].pow(2).mean()).item() * 1e3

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
def sdf_mesh(model, x, res, chunk=64**3):
    grid = build_grid(res)
    vals = []
    for j in range(0, grid.shape[0], chunk):
        vals.append(model.decode('sdf', x, grid[j:j+chunk].unsqueeze(0)).squeeze(-1).cpu())
    vol = torch.cat(vals, dim=1)[0].reshape(res, res, res).numpy()
    return extract_mesh(vol, res)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['separate', 'joint'], required=True)
    p.add_argument('--sdf_model', default='point_vec1024x32_dim1024_depth24_nb')
    p.add_argument('--sdf_ckpt')
    p.add_argument('--patch_model', default='point_vec1024x32_dim1024_depth24_nb_patch')
    p.add_argument('--patch_ckpt')
    p.add_argument('--joint_model', default='point_vec1024x32_dim1024_depth24_nb_joint')
    p.add_argument('--joint_ckpt')
    p.add_argument('--data', default='/scratch/09034/sp53252/hygen/shapenet_sph_pts_npz')
    p.add_argument('--csv', default='/scratch/09030/shngt/3d_joint_rep/data/shapenet_npz_spher/shapenet_val_common_clean.csv')
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--n_points', type=int, default=8192)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    ids = [r[1] for r in csv.reader(open(args.csv)) if r]
    print(f"{len(ids)} shapes | mode={args.mode}")

    if args.mode == 'separate':
        m_sdf = load_model(args.sdf_model, args.sdf_ckpt)
        m_pc  = load_model(args.patch_model, args.patch_ckpt)
    else:
        m_j = load_model(args.joint_model, args.joint_ckpt)

    rng = np.random.default_rng(0)
    cds, n_skip = [], 0
    for k, mid in enumerate(ids):
        fp = os.path.join(args.data, mid + '.obj.npz')
        if not os.path.exists(fp):
            n_skip += 1; continue
        surf = np.load(fp)['surface_points']
        sidx = rng.choice(surf.shape[0], 8192, replace=False)
        surface = torch.from_numpy(surf[sidx]).float().unsqueeze(0).to(DEV)
        with torch.no_grad():
            if args.mode == 'separate':
                x_s = latents(m_sdf, surface)
                mesh = sdf_mesh(m_sdf, x_s, args.resolution)
                x_p = latents(m_pc, surface)
                patch = m_pc.patch_decoder(x_p)[0, :, :3].cpu().numpy()
            else:
                x = latents(m_j, surface)
                mesh = sdf_mesh(m_j, x, args.resolution)
                patch = m_j.patch_decoder(x)[0, :, :3].cpu().numpy()
        if mesh is None or len(mesh.faces) == 0:
            n_skip += 1; continue
        mpts = sample_mesh(mesh, args.n_points)
        cds.append(chamfer_l2sq(patch, mpts))
        if (k+1) % 50 == 0:
            print(f"  {k+1}/{len(ids)}  running median={np.median(cds):.4f}")

    arr = np.array(cds)
    res = dict(mode=args.mode, n_evaluated=int(arr.size), n_skipped=n_skip,
               cd_consistency_mean=float(arr.mean()), cd_consistency_median=float(np.median(arr)),
               cd_consistency_std=float(arr.std()), cd_consistency_p90=float(np.percentile(arr,90)),
               cd_consistency_p95=float(np.percentile(arr,95)), resolution=args.resolution, n_points=args.n_points)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=2)
    print(json.dumps(res, indent=2))

if __name__ == '__main__':
    main()
