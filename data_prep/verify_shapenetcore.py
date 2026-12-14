"""Verify pose frames against ShapeNetCore.v2 meshes (read straight from the HF zips).

For n models per synset:
  1. load models/model_normalized.obj from <zip_dir>/<synset>.zip, sample surface points,
     apply the sdf_gen sphere normalization (bbox-center, max-norm 1) — the same recipe
     that produced our npz;
  2. tallest-axis concentration of the canonical meshes (expect ~1.0 per category),
     and after applying the rotsync R as R@x and x@R (tells us R's convention and
     whether R is defined w.r.t. the canonical frame);
  3. for ids we also have in the LS6 npz: ICP the npz cloud onto the canonical cloud
     (24 axis-permutation inits) — a near-zero residual confirms the npz is a rigidly
     rotated copy of the canonical mesh and recovers that rotation Q (npz = Q @ canonical).

    python scripts/verify_shapenetcore.py --zip_dir data/shapenetcore --synsets 02876657,02691156 --n 40
"""

import argparse
import io
import itertools
import os
import sys
import zipfile
from collections import Counter

import numpy as np
import torch
import trimesh

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from rotsync.data import RotsyncPoses

SYNSET_NAME = {'02691156': 'airplane', '02876657': 'bottle', '03001627': 'chair', '02958343': 'car',
               '04379243': 'table', '03636649': 'lamp', '04256520': 'sofa', '02818832': 'bed'}


def sphere_normalize(v):
    v = v - (v.max(0) + v.min(0)) / 2
    return v / np.linalg.norm(v, axis=1).max()


def load_obj_from_zip(zf: zipfile.ZipFile, member: str):
    data = zf.read(member)
    # model_normalized.obj references an .mtl we don't need; force geometry-only load
    m = trimesh.load(io.BytesIO(data), file_type='obj', force='mesh', skip_materials=True, process=False)
    return m


def concentration(S):
    ext = np.stack([s.max(0) - s.min(0) for s in S])
    c = Counter(ext.argmax(1).tolist())
    return max(c.values()) / len(S), '/'.join(str(c.get(i, 0)) for i in range(3))


def axis_perms():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            T = np.zeros((3, 3), dtype=np.float32)
            for r, c in enumerate(perm):
                T[r, c] = signs[r]
            if np.linalg.det(T) > 0:
                out.append(T)
    return out


@torch.no_grad()
def icp(src, dst, R0, iters=30):
    """Rotation-only ICP (both clouds centred): find R minimising |R src - dst|. Returns (R, CD)."""
    src, dst = torch.from_numpy(src), torch.from_numpy(dst)
    R = torch.from_numpy(R0)
    for _ in range(iters):
        x = src @ R.T
        nn = dst[torch.cdist(x, dst).argmin(1)]
        H = src.T @ nn
        U, _, Vt = torch.linalg.svd(H)
        d = torch.sign(torch.det(Vt.T @ U.T))
        R = Vt.T @ torch.diag(torch.tensor([1., 1., d])) @ U.T
    x = src @ R.T
    dmat = torch.cdist(x, dst)
    cd = (dmat.min(1).values.pow(2).mean() + dmat.min(0).values.pow(2).mean()).item()
    return R.numpy(), cd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip_dir', default='data/shapenetcore')
    ap.add_argument('--synsets', default='02876657,02691156')
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--poses', default='data/poses_sn/shapenet2')
    ap.add_argument('--npz_dir', default='/scratch/09030/shngt/shapenet_sph_pts_npz')
    ap.add_argument('--n_icp', type=int, default=8)
    ap.add_argument('--dump', default='output/verify_shapenetcore')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    poses = RotsyncPoses(a.poses)
    perms = axis_perms()
    os.makedirs(a.dump, exist_ok=True)

    for syn in a.synsets.split(','):
        zpath = os.path.join(a.zip_dir, f'{syn}.zip')
        if not os.path.exists(zpath):
            print(f'[{syn}] missing {zpath}')
            continue
        zf = zipfile.ZipFile(zpath)
        members = [m for m in zf.namelist() if m.endswith('models/model_normalized.obj')]
        ids = [m.split('/')[-3] for m in members]
        print(f'[{syn} {SYNSET_NAME.get(syn, "?")}] {len(members)} models in zip')
        S, R, keep_ids = [], [], []
        for m, sid in zip(members, ids):
            if len(S) >= a.n:
                break
            if not poses.has(sid):
                continue
            try:
                mesh = load_obj_from_zip(zf, m)
                p, _ = trimesh.sample.sample_surface(mesh, 20000, seed=0)
            except Exception as e:
                print('  skip', sid, type(e).__name__)
                continue
            S.append(sphere_normalize(np.asarray(p, dtype=np.float32)))
            R.append(poses(sid))
            keep_ids.append(sid)
        raw = concentration(S)
        c1 = concentration([s @ Rm.T for s, Rm in zip(S, R)])
        c2 = concentration([s @ Rm for s, Rm in zip(S, R)])
        print(f'  tallest-axis concentration  canonical {raw[0]:.2f} ({raw[1]})   R@x {c1[0]:.2f} ({c1[1]})   x@R {c2[0]:.2f} ({c2[1]})')

        # ICP npz -> canonical
        res = []
        for sid, s in list(zip(keep_ids, S))[:a.n_icp]:
            f = os.path.join(a.npz_dir, sid + '.obj.npz')
            if not os.path.exists(f):
                continue
            with np.load(f) as d:
                npz = d['surface_points'][rng.choice(125000, 3000, replace=False)].astype(np.float32)
            can = s[rng.choice(len(s), 3000, replace=False)]
            best = min((icp(npz, can, T) for T in perms), key=lambda t: t[1])
            ident = icp(npz, can, np.eye(3, dtype=np.float32), iters=0)[1]
            ang = np.degrees(np.arccos(np.clip((np.trace(best[0]) - 1) / 2, -1, 1)))
            res.append((sid, ident * 1e3, best[1] * 1e3, ang))
            print(f'  {sid[:8]}  CD(npz, canonical) x1e3: as-is {ident * 1e3:7.2f}   after ICP {best[1] * 1e3:7.2f}   rotation {ang:5.1f}°')
            if len(res) <= 3:
                trimesh.PointCloud(can).export(os.path.join(a.dump, f'{syn}_{sid[:8]}_canonical.ply'))
                trimesh.PointCloud(npz).export(os.path.join(a.dump, f'{syn}_{sid[:8]}_npz.ply'))
                trimesh.PointCloud(s @ R[keep_ids.index(sid)].T).export(os.path.join(a.dump, f'{syn}_{sid[:8]}_canonical_Rx.ply'))
        if res:
            r = np.array([x[1:] for x in res])
            print(f'  ICP summary over {len(res)}: median as-is CD {np.median(r[:, 0]):.2f} -> after ICP {np.median(r[:, 1]):.2f}; '
                  f'median rotation {np.median(r[:, 2]):.1f}°  (near-zero ICP residual = npz is a rotated copy)')


if __name__ == '__main__':
    main()
