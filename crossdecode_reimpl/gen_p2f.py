"""Exact point-to-face closest targets for the 'pc' displacement decoder.

Reads model_normalized.obj straight from the per-synset ShapeNetCore.v2 zips
(no extraction), normalizes with the npz's stored shifts/scale, and computes the
exact closest point on the mesh for every vol/near query via igl (AABB tree).
Stores vol_closest_pt / near_closest_pt (xyz float32) in a PARALLEL dir
shapenet_v2_sdf_p2f/<cat>/<id>.npz. Loader prefers these over the index targets.

CPU only, parallel over shapes with a per-worker zip cache. Resumable.
"""
import os, glob, io, zipfile
import numpy as np, trimesh, igl

SRC  = "/scratch/09030/shngt/rotsync/shapenet_v2_sdf"
DST  = "/scratch/09030/shngt/rotsync/shapenet_v2_sdf_p2f"
ZIPD = "/scratch/09030/shngt/shapenetcore"

_zcache = {}   # per-worker: synset -> ZipFile
def get_zip(syn):
    z = _zcache.get(syn)
    if z is None:
        z = _zcache[syn] = zipfile.ZipFile(os.path.join(ZIPD, syn + '.zip'))
    return z

def process(npz_path):
    rel = os.path.relpath(npz_path, SRC)          # <syn>/<id>.npz
    out = os.path.join(DST, rel)
    if os.path.exists(out):
        return 'skip'
    syn = rel.split('/')[0]
    mid = os.path.basename(rel)[:-4]
    try:
        z = get_zip(syn)
        raw = z.read(f'{syn}/{mid}/models/model_normalized.obj')
        m = trimesh.load(io.BytesIO(raw), file_type='obj', skip_materials=True,
                         process=False, force='mesh')
        F = np.asarray(m.faces, np.int32)
        if len(F) == 0:
            return f'FAIL {rel}: no faces'
        d = np.load(npz_path)
        V = (np.asarray(m.vertices, np.float64) - d['shifts']) * float(d['scale'])
        vol_C  = igl.point_mesh_squared_distance(d['vol_points'].astype(np.float64),  V, F)[2].astype(np.float32)
        near_C = igl.point_mesh_squared_distance(d['near_points'].astype(np.float64), V, F)[2].astype(np.float32)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, vol_closest_pt=vol_C, near_closest_pt=near_C)
        return 'ok'
    except KeyError:
        return f'FAIL {rel}: obj not in zip'
    except Exception as e:
        return f'FAIL {rel}: {type(e).__name__} {str(e)[:60]}'

def main():
    import multiprocessing as mp
    files = sorted(glob.glob(os.path.join(SRC, '**', '*.npz'), recursive=True))
    print(f"{len(files)} shapes -> {DST}", flush=True)
    nproc = int(os.environ.get('NPROC', min(64, mp.cpu_count())))
    ok = skip = fail = 0
    with mp.Pool(nproc) as p:
        for i, r in enumerate(p.imap_unordered(process, files, chunksize=8)):
            if r == 'ok': ok += 1
            elif r == 'skip': skip += 1
            else: fail += 1; print(r, flush=True)
            if (i+1) % 2000 == 0:
                print(f"  {i+1}/{len(files)} ok={ok} skip={skip} fail={fail}", flush=True)
    print(f"DONE ok={ok} skip={skip} fail={fail}", flush=True)

if __name__ == '__main__':
    main()
