"""Generate closest-surface-point targets for the 'pc' displacement decoder,
mesh-free (index method): for each vol/near query, nearest of the 125k
surface_points. Stores int32 indices into surface_points in a PARALLEL dir
(shapenet_v2_sdf_closest/<cat>/<id>.npz: vol_closest_idx, near_closest_idx).
Loader reconstructs closest = surface_points[idx].

Meshes are unavailable for ~90% of shapes so exact p2f isn't possible; the
index target is exact w.r.t. the surface samples (~sample-spacing accuracy).
CPU only, parallel over shapes. Resumable (skips existing outputs).
"""
import os, glob, sys
import numpy as np
from scipy.spatial import cKDTree
import multiprocessing as mp

SRC = "/scratch/09030/shngt/rotsync/shapenet_v2_sdf"
DST = "/scratch/09030/shngt/rotsync/shapenet_v2_sdf_closest"

def process(npz_path):
    rel = os.path.relpath(npz_path, SRC)
    out = os.path.join(DST, rel)
    if os.path.exists(out):
        return 'skip'
    try:
        d = np.load(npz_path)
        surf = d['surface_points'].astype(np.float32)      # [125000,3]
        tree = cKDTree(surf)
        vol_idx  = tree.query(d['vol_points'].astype(np.float32),  k=1, workers=1)[1].astype(np.int32)
        near_idx = tree.query(d['near_points'].astype(np.float32), k=1, workers=1)[1].astype(np.int32)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, vol_closest_idx=vol_idx, near_closest_idx=near_idx)
        return 'ok'
    except Exception as e:
        return f'FAIL {rel}: {e}'

def main():
    files = sorted(glob.glob(os.path.join(SRC, '**', '*.npz'), recursive=True))
    print(f"{len(files)} shapes -> {DST}", flush=True)
    nproc = int(os.environ.get('NPROC', min(64, mp.cpu_count())))
    ok = skip = fail = 0
    with mp.Pool(nproc) as p:
        for i, r in enumerate(p.imap_unordered(process, files, chunksize=16)):
            if r == 'ok': ok += 1
            elif r == 'skip': skip += 1
            else: fail += 1; print(r, flush=True)
            if (i+1) % 2000 == 0:
                print(f"  {i+1}/{len(files)}  ok={ok} skip={skip} fail={fail}", flush=True)
    print(f"DONE ok={ok} skip={skip} fail={fail}", flush=True)

if __name__ == '__main__':
    main()
