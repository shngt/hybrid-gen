"""PointNet OOD eval: reconstruction (SDF-only vs joint) + cross-decoder
consistency (separate vs joint) on an OOD npz set (surface_points only).

Mirrors crossdecode_reimpl/recon_gt_reimpl.py + consistency_reimpl.py but uses
OUR model_builder + geometry (PointNet+DeepSDF checkpoints). Reports CD under
both metrics: ours (l2sq x1e3) and theirs (linear /2).
"""
import argparse, csv, os, json
import numpy as np, torch
from scipy.spatial import cKDTree
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import load_config
from utils.model_builder import build_model, load_checkpoint, encode as m_encode, decode_pc
from utils.geometry import query_sdf_grid, extract_mesh, sample_mesh_points, chamfer_l2sq

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CFG = "/scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset/configs"
CK  = "/scratch/09030/shngt/3d_joint_rep/hybrid-gen/vecset/output/ae"


def chamfer_linear(a, b):
    ta, tb = cKDTree(a), cKDTree(b)
    return float((tb.query(a, k=1)[0].mean() + ta.query(b, k=1)[0].mean()) / 2.0)

def load(cfg_name, ckpt):
    cfg = load_config(f"{CFG}/{cfg_name}.yaml")
    m = build_model(cfg, DEV); load_checkpoint(m, ckpt); m.eval()
    return m, cfg

def sdf_mesh(model, latent, res):
    vol = query_sdf_grid(model, latent, res, DEV)
    return extract_mesh(vol, res)

def stats(name, vals):
    v = np.array(vals)
    return dict(name=name, n=len(v), mean=float(v.mean()), median=float(np.median(v)),
                std=float(v.std()), p90=float(np.percentile(v, 90)), p95=float(np.percentile(v, 95)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--csv', required=True)
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--n_points', type=int, default=8192)
    p.add_argument('--max_shapes', type=int, default=None)
    p.add_argument('--out', required=True)
    args = p.parse_args()

    ids = [r[1] for r in csv.reader(open(args.csv)) if r]
    if args.max_shapes: ids = ids[:args.max_shapes]

    sdf_m, sdf_cfg = load('pointnet_full_sdf_spher', f"{CK}/pointnet_full_sdf_spher/checkpoint-best-sdf.pth")
    pc_m,  _       = load('pointnet_full_pc_spher',  f"{CK}/pointnet_full_pc_spher/checkpoint-best-pc.pth")
    both_m, _      = load('pointnet_full_both_spher', f"{CK}/pointnet_full_both_spher/checkpoint-best-sdf.pth")
    S = sdf_cfg.model.point_cloud_size
    print(f"{len(ids)} shapes | pc_size={S} res={args.resolution}")

    rng = np.random.default_rng(0)
    R = dict(recon_sdf=[], recon_joint=[], cons_sep=[], cons_joint=[])
    Rlin = dict(recon_sdf=[], recon_joint=[], cons_sep=[], cons_joint=[])
    n_skip_sdf = n_skip_joint = 0

    for k, mid in enumerate(ids):
        fp = os.path.join(args.data, mid + '.obj.npz')
        if not os.path.exists(fp): continue
        surf = np.load(fp)['surface_points'].astype(np.float32)
        sin = torch.from_numpy(surf[rng.choice(surf.shape[0], S, replace=surf.shape[0] < S)]).unsqueeze(0).to(DEV)
        gt = surf[rng.choice(surf.shape[0], args.n_points, replace=surf.shape[0] < args.n_points)]

        with torch.no_grad():
            sdf_lat = m_encode(sdf_m, sin, None, False)
            both_lat = m_encode(both_m, sin, None, False)
            pc_lat = m_encode(pc_m, sin, None, False)
            mesh_sdf = sdf_mesh(sdf_m, sdf_lat, args.resolution)
            mesh_both = sdf_mesh(both_m, both_lat, args.resolution)
            pc_sep = decode_pc(pc_m, pc_lat)[0, :, :3].cpu().numpy()
            pc_joint = decode_pc(both_m, both_lat)[0, :, :3].cpu().numpy()

        if mesh_sdf is not None and len(mesh_sdf.faces):
            ms = sample_mesh_points(mesh_sdf, args.n_points)
            R['recon_sdf'].append(chamfer_l2sq(ms, gt)); Rlin['recon_sdf'].append(chamfer_linear(ms, gt))
            R['cons_sep'].append(chamfer_l2sq(pc_sep, ms)); Rlin['cons_sep'].append(chamfer_linear(pc_sep, ms))
        else: n_skip_sdf += 1
        if mesh_both is not None and len(mesh_both.faces):
            mb = sample_mesh_points(mesh_both, args.n_points)
            R['recon_joint'].append(chamfer_l2sq(mb, gt)); Rlin['recon_joint'].append(chamfer_linear(mb, gt))
            R['cons_joint'].append(chamfer_l2sq(pc_joint, mb)); Rlin['cons_joint'].append(chamfer_linear(pc_joint, mb))
        else: n_skip_joint += 1

        if k % 20 == 0:
            print(f"  [{k}/{len(ids)}] {mid}: recon_sdf={R['recon_sdf'][-1] if R['recon_sdf'] else float('nan'):.2f} "
                  f"cons_sep={R['cons_sep'][-1] if R['cons_sep'] else float('nan'):.2f} "
                  f"cons_joint={R['cons_joint'][-1] if R['cons_joint'] else float('nan'):.2f}")

    out = dict(n=len(ids), n_skip_sdf=n_skip_sdf, n_skip_joint=n_skip_joint, resolution=args.resolution,
               ours={k: stats(k, v) for k, v in R.items() if v},
               linear={k: stats(k, v) for k, v in Rlin.items() if v})
    json.dump(out, open(args.out, 'w'), indent=2)

    print("\n===== POINTNET SUMMARY (median / mean) =====")
    for k in ['recon_sdf', 'recon_joint', 'cons_sep', 'cons_joint']:
        if k in out['ours']:
            s = out['ours'][k]; sl = out['linear'][k]
            print(f"  {k:12s}: ours med {s['median']:8.3f} mean {s['mean']:8.3f} | lin med {sl['median']:.4f}")
    print(f"  skipped: sdf {n_skip_sdf}  joint {n_skip_joint}")
    print(f"written {args.out}")


if __name__ == '__main__':
    main()
