"""Regenerate ShapeNet SDF data from ShapeNetCore.v2 with 1zb/sdf_gen's CUDA recipe.

Recipe (README of https://github.com/1zb/sdf_gen, sphere normalization, no watertighting):
    mesh  = trimesh.load(obj, skip_materials=True, process=False, force='mesh')
    sphere-normalize (bbox centre, max-norm 1)
    surface_points : 125k via pcu.sample_mesh_random
    vol_points     : 250k uniform in the sqrt(3)-ball
    near_points    : 2 x 125k = surface + N(0, .005) and + N(0, .05)
    vol_sdf / near_sdf via mesh2sdf.mesh2sdf_gpu (ray stabbing, CUDA)

Identity safety — the reason this exists (the previous flat set was shuffled):
  * output path is <out>/<synset>/<id>.npz, built from the SAME (synset, id) tuple that
    selects the zip member; nothing is ever renamed or reordered in flight;
  * `synset`, `model_id` and `source` (zip member path) are stored INSIDE every npz;
  * each file is re-opened after writing and its model_id must equal the filename stem;
  * a manifest CSV (synset,id,n_verts,n_faces,status) is appended per finished item.
  Work items are dispatched with imap (ordered) and every result carries its own key,
  so worker ordering can never be zipped against an input list.

Usage (one process per GPU; shard the global list across processes/nodes):
    python scripts/preprocess_shapenetcore.py --zip_dir data/shapenetcore --out data/shapenet_v2_sdf \
        --shard 0/12 --workers 12 [--synsets 02876657] [--limit 20]
Resumable: existing, verified files are skipped.
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
import zipfile
import zlib
from multiprocessing import Pool

import numpy as np

N_VOL = 250_000
N_NEAR = 125_000


# ── CPU side: load, normalize, sample ────────────────────────────────────────

def cpu_prepare(item):
    """(zip_path, member, synset, mid) -> dict of arrays, or an error string."""
    zip_path, member, synset, mid = item
    try:
        import trimesh
        import point_cloud_utils as pcu
        with zipfile.ZipFile(zip_path) as zf:
            data = zf.read(member)
        mesh = trimesh.load(io.BytesIO(data), file_type='obj', skip_materials=True, process=False, force='mesh')
        v, f = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
        if len(f) == 0 or len(v) == 0:
            return dict(key=(synset, mid), error='empty mesh')
        shifts = (v.max(axis=0) + v.min(axis=0)) / 2
        v = v - shifts
        scale = 1.0 / np.max(np.linalg.norm(v, axis=1))
        v = v * scale

        seed = zlib.crc32(mid.encode())                        # per-shape deterministic sampling (ids may be UUIDs, not hex)
        rng = np.random.default_rng(seed)
        fid, bc = pcu.sample_mesh_random(v, f, N_NEAR, random_seed=seed % (2 ** 31))
        surface = pcu.interpolate_barycentric_coords(f, fid, bc, v)

        vol = rng.standard_normal((N_VOL, 3))
        vol = vol / np.linalg.norm(vol, axis=1)[:, None] * np.sqrt(3)
        vol = vol * np.power(rng.random(N_VOL), 1.0 / 3)[:, None]
        near = np.concatenate([surface + rng.normal(scale=0.005, size=(N_NEAR, 3)),
                               surface + rng.normal(scale=0.05, size=(N_NEAR, 3))])
        return dict(key=(synset, mid), source=member, shifts=shifts.astype(np.float32), scale=np.float32(scale),
                    v=v.astype(np.float32), f=f.astype(np.int64), surface=surface.astype(np.float32),
                    vol=vol.astype(np.float32), near=near.astype(np.float32))
    except Exception as e:  # noqa: BLE001
        return dict(key=(synset, mid), error=f'{type(e).__name__}: {e}')


# ── GPU side: signed distances ───────────────────────────────────────────────

def gpu_sdf(prep, device, chunk=250_000):
    import torch
    import mesh2sdf
    v = torch.from_numpy(prep['v']).to(device)
    f = torch.from_numpy(prep['f']).to(device)
    tri = v[f].contiguous()                                   # [F,3,3]
    out = {}
    for name in ('vol', 'near'):
        pts = torch.from_numpy(prep[name]).to(device)
        sdf = torch.cat([mesh2sdf.mesh2sdf_gpu(pts[i:i + chunk].contiguous(), tri)[0]
                         for i in range(0, pts.shape[0], chunk)])
        out[name + '_sdf'] = sdf.cpu().numpy().astype(np.float32)
    torch.cuda.synchronize()
    return out


# ── driver ───────────────────────────────────────────────────────────────────

def list_items(zip_dir, synsets=None):
    items = []
    for z in sorted(os.listdir(zip_dir)):
        if not z.endswith('.zip'):
            continue
        syn = z[:-4]
        if synsets and syn not in synsets:
            continue
        zp = os.path.join(zip_dir, z)
        with zipfile.ZipFile(zp) as zf:
            for m in zf.namelist():
                if m.endswith('models/model_normalized.obj'):
                    parts = m.split('/')
                    mid = parts[-3]
                    assert parts[-4] == syn or parts[0] == syn, f'unexpected member path {m}'
                    items.append((zp, m, syn, mid))
    items.sort(key=lambda t: (t[2], t[3]))
    return items


def verify_file(path, synset, mid, full=True):
    """Identity check (cheap: reads two scalar members) + optional array-shape check."""
    with np.load(path) as d:
        ok = str(d['model_id']) == mid and str(d['synset']) == synset
        if ok and full:
            ok = (d['surface_points'].shape == (N_NEAR, 3) and d['vol_sdf'].shape == (N_VOL,)
                  and d['near_sdf'].shape == (2 * N_NEAR,))
        return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip_dir', default='data/shapenetcore')
    ap.add_argument('--out', default='data/shapenet_v2_sdf')
    ap.add_argument('--shard', default='0/1', help='k/n: process items with index % n == k')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--synsets', default=None, help='comma-separated subset')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids', default=None, help='comma-separated model ids to (re)process')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args()
    import torch
    device = torch.device('cuda')
    k, n = map(int, a.shard.split('/'))

    items = list_items(a.zip_dir, set(a.synsets.split(',')) if a.synsets else None)
    items = items[k::n]
    if a.ids:
        want = set(a.ids.split(','))
        items = [it for it in items if it[3] in want]
    if a.limit:
        items = items[:a.limit]
    todo = []
    for it in items:
        p = os.path.join(a.out, it[2], it[3] + '.npz')
        if not a.overwrite and os.path.exists(p):
            try:
                if verify_file(p, it[2], it[3], full=False):   # cheap; full shapes were checked at write time
                    continue
            except Exception:  # noqa: BLE001
                pass
            os.remove(p)
        todo.append(it)
    print(f'shard {k}/{n}: {len(items)} items, {len(todo)} to do', flush=True)
    os.makedirs(a.out, exist_ok=True)
    manifest = os.path.join(a.out, f'manifest_shard{k}of{n}.csv')
    new_manifest = not os.path.exists(manifest)
    mf = open(manifest, 'a', newline='')
    mw = csv.writer(mf)
    if new_manifest:
        mw.writerow(['synset', 'id', 'n_verts', 'n_faces', 'status', 'seconds'])

    t0 = time.time()
    n_ok = n_err = 0
    with Pool(a.workers) as pool:
        for i, prep in enumerate(pool.imap(cpu_prepare, todo, chunksize=1)):
            synset, mid = prep['key']
            t1 = time.time()
            if 'error' in prep:
                n_err += 1
                mw.writerow([synset, mid, '', '', 'error: ' + prep['error'], 0]); mf.flush()
                print(f'  [{i + 1}/{len(todo)}] {synset}/{mid} ERROR {prep["error"]}', flush=True)
                continue
            try:
                sdf = gpu_sdf(prep, device)
            except Exception as e:  # noqa: BLE001
                n_err += 1
                mw.writerow([synset, mid, len(prep['v']), len(prep['f']), f'error: sdf {type(e).__name__}', 0]); mf.flush()
                print(f'  [{i + 1}/{len(todo)}] {synset}/{mid} SDF ERROR {e}', flush=True)
                torch.cuda.empty_cache()
                continue
            d = os.path.join(a.out, synset)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, mid + '.npz')
            tmp = path + '.tmp.npz'
            np.savez(tmp, synset=synset, model_id=mid, source=prep['source'],
                     shifts=prep['shifts'], scale=prep['scale'],
                     vol_points=prep['vol'], vol_sdf=sdf['vol_sdf'],
                     near_points=prep['near'], near_sdf=sdf['near_sdf'],
                     surface_points=prep['surface'])
            os.replace(tmp, path)
            assert verify_file(path, synset, mid), f'identity check failed for {path}'
            n_ok += 1
            dt = time.time() - t1
            mw.writerow([synset, mid, len(prep['v']), len(prep['f']), 'ok', f'{dt:.2f}']); mf.flush()
            if i % 20 == 0:
                el = time.time() - t0
                print(f'  [{i + 1}/{len(todo)}] {synset}/{mid}  faces {len(prep["f"])}  {dt:.1f}s  '
                      f'avg {el / (i + 1):.2f}s/item  eta {el / (i + 1) * (len(todo) - i - 1) / 3600:.2f}h', flush=True)
    mf.close()
    print(f'shard {k}/{n} done: ok {n_ok} err {n_err} in {(time.time() - t0) / 3600:.2f} h')


if __name__ == '__main__':
    main()
