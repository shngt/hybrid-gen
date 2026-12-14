"""Per-shape "no-crossing fraction" of the sdf_gen CUDA SDF labels (val split).

The labels' sign comes from 13-direction ray stabbing on the raw mesh (inside only if all 26 half-rays
hit). Single-sided sheets and interior parts then have no sign change across the surface: |sdf| goes to
zero there but both sides read outside. For each shape, sample surface points on the raw mesh (same
shifts/scale as the npz), step +-delta along the face normal, and count the samples whose SDF sign is
the same on both sides. High fraction = shapes where the SDF target is self-contradictory at the
surface and the point head's closest-point target is not.

Output CSV: synset, id, n_faces, and per delta: frac_nocross, frac_both_out, frac_both_in.
    python data_prep/no_crossing_frac.py --shard 0/4 --out <dir>
"""
import argparse
import csv
import io
import os
import time
import zipfile
from multiprocessing import Pool

import numpy as np

SDF = os.path.join(os.environ.get('SCRATCH', ''), 'rotsync/shapenet_v2_sdf')
ZIP_DIR = os.path.join(os.environ.get('SCRATCH', ''), 'shapenetcore')
SPLIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'split_val.txt')
DELTAS = (0.0025, 0.005, 0.01)
NS = 20000


def cpu_prepare(rel):
    try:
        import trimesh
        import point_cloud_utils as pcu
        with np.load(os.path.join(SDF, rel)) as d:
            shifts, scale, src, syn = d['shifts'], float(d['scale']), str(d['source']), str(d['synset'])
        with zipfile.ZipFile(os.path.join(ZIP_DIR, syn + '.zip')) as zf:
            raw = zf.read(src)
        m = trimesh.load(io.BytesIO(raw), file_type='obj', skip_materials=True, process=False, force='mesh')
        v = (np.asarray(m.vertices, np.float64) - shifts) * scale
        f = np.asarray(m.faces, np.int64)
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        area = np.linalg.norm(fn, axis=1)
        keep = area > 1e-12                                     # degenerate faces have no normal
        fid, bc = pcu.sample_mesh_random(v, f[keep], NS, random_seed=0)
        p = pcu.interpolate_barycentric_coords(f[keep], fid, bc, v)
        n = fn[keep][fid] / area[keep][fid, None]
        return dict(rel=rel, v=v.astype(np.float32), f=f, p=p.astype(np.float32), n=n.astype(np.float32))
    except Exception as e:  # noqa: BLE001
        return dict(rel=rel, error=f'{type(e).__name__}: {e}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import torch
    import mesh2sdf
    k, nsh = map(int, a.shard.split('/'))
    ids = [l.strip() for l in open(SPLIT) if l.strip()]
    rels = []
    for i in ids:                                              # split ids are "<synset>/<id>" or bare ids
        r = i if i.endswith('.npz') else i + '.npz'
        rels.append(r)
    rels = rels[k::nsh][:a.limit or None]
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f'no_crossing_shard{k}of{nsh}.csv')
    w = csv.writer(open(path, 'w', newline=''))
    w.writerow(['synset', 'id', 'n_faces'] + [f'{c}_{d}' for d in DELTAS for c in ('nocross', 'both_out', 'both_in')])
    t0 = time.time(); ok = err = 0
    with Pool(a.workers) as pool:
        for j, r in enumerate(pool.imap(cpu_prepare, rels, chunksize=1)):
            if 'error' in r:
                err += 1; print(r['rel'], 'ERROR', r['error'], flush=True); continue
            tri = torch.from_numpy(r['v']).cuda()[torch.from_numpy(r['f']).cuda()].contiguous()
            p = torch.from_numpy(r['p']).cuda(); n = torch.from_numpy(r['n']).cuda()
            row = []
            for d in DELTAS:
                s = mesh2sdf.mesh2sdf_gpu(torch.cat([p + d * n, p - d * n]).contiguous(), tri)[0]
                sp, sm = s[:NS] >= 0, s[NS:] >= 0
                row += [float((sp == sm).float().mean()), float((sp & sm).float().mean()), float((~sp & ~sm).float().mean())]
            syn, mid = r['rel'][:-4].split('/')
            w.writerow([syn, mid, len(r['f'])] + [f'{x:.4f}' for x in row]); ok += 1
            if j % 200 == 0:
                print(f'[{j + 1}/{len(rels)}] {r["rel"]} nocross@0.005 {row[3]:.3f}  {(time.time() - t0) / (j + 1):.2f}s/shape', flush=True)
    print(f'shard {k}/{nsh} done: ok {ok} err {err} in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
