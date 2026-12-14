"""Signed-distance labels at the NVF query points, for the matched-query control (mode sdf_nvfq).

joint_nvf trains its pc head on extra near-surface queries (shapenet_v2_sdf_nvf: nvf_query_points,
nvf_closest_pt). The control trains SDF-only on those same queries, which needs SDF targets there.
They are computed exactly like the main labels (preprocess_shapenetcore.py): mesh2sdf_gpu ray
stabbing on the raw model_normalized.obj, normalized with the npz's own shifts/scale.

Output: parallel dir <sdf>_nvfsdf/<synset>/<id>.npz with nvf_sdf [100000] float32, aligned
index-for-index with nvf_query_points. A new dir, so files read by running jobs are never touched.
Sanity per shape (manifest column): median | |nvf_sdf| - ||q - closest|| |, which should be ~0
(same mesh, exact closest point vs ray-stabbing distance).

    python data_prep/gen_nvf_sdf.py --shard 0/4 --workers 32        # one process per GPU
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


def cpu_prepare(item):
    """(sdf_npz, nvf_npz, zip_dir) -> mesh (normalized as in the npz) + NVF queries, or error."""
    sdf_npz, nvf_npz, zip_dir = item
    rel = os.path.relpath(sdf_npz, SDF)
    try:
        import trimesh
        with np.load(sdf_npz) as d:
            shifts, scale, src, syn = d['shifts'], float(d['scale']), str(d['source']), str(d['synset'])
        with zipfile.ZipFile(os.path.join(zip_dir, syn + '.zip')) as zf:
            raw = zf.read(src)
        m = trimesh.load(io.BytesIO(raw), file_type='obj', skip_materials=True, process=False, force='mesh')
        v = (np.asarray(m.vertices, np.float64) - shifts) * scale
        f = np.asarray(m.faces, np.int64)
        with np.load(nvf_npz) as nd:
            q, c = nd['nvf_query_points'], nd['nvf_closest_pt']
        return dict(rel=rel, v=v.astype(np.float32), f=f, q=q, udf=np.linalg.norm(q - c, axis=1))
    except Exception as e:  # noqa: BLE001
        return dict(rel=rel, error=f'{type(e).__name__}: {e}')


def gpu_sdf(v, f, q, device, chunk=250_000):
    import torch
    import mesh2sdf
    tri = torch.from_numpy(v).to(device)[torch.from_numpy(f).to(device)].contiguous()
    pts = torch.from_numpy(q).to(device)
    return torch.cat([mesh2sdf.mesh2sdf_gpu(pts[i:i + chunk].contiguous(), tri)[0]
                      for i in range(0, pts.shape[0], chunk)]).cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sdf', default=SDF)
    ap.add_argument('--zip_dir', default=ZIP_DIR)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=None, help='default: <sdf>_nvfsdf')
    a = ap.parse_args()
    import torch
    device = torch.device('cuda')
    nvf_dir, out_dir = a.sdf.rstrip('/') + '_nvf', a.out or a.sdf.rstrip('/') + '_nvfsdf'
    k, n = map(int, a.shard.split('/'))

    rels = sorted(os.path.join(s, x) for s in os.listdir(nvf_dir) if os.path.isdir(os.path.join(nvf_dir, s))
                  for x in os.listdir(os.path.join(nvf_dir, s)) if x.endswith('.npz'))[k::n]
    if a.limit:
        rels = rels[:a.limit]
    todo = [(os.path.join(a.sdf, r), os.path.join(nvf_dir, r), a.zip_dir) for r in rels
            if not os.path.exists(os.path.join(out_dir, r))]
    print(f'shard {k}/{n}: {len(rels)} shapes, {len(todo)} to do -> {out_dir}', flush=True)
    os.makedirs(out_dir, exist_ok=True)
    mf = open(os.path.join(out_dir, f'manifest_shard{k}of{n}.csv'), 'a', newline='')
    mw = csv.writer(mf)

    t0 = time.time(); n_ok = n_err = 0; devs = []
    with Pool(a.workers) as pool:
        for i, p in enumerate(pool.imap(cpu_prepare, todo, chunksize=1)):
            if 'error' in p:
                n_err += 1; mw.writerow([p['rel'], 'error: ' + p['error'], '']); mf.flush()
                print(f'  {p["rel"]} ERROR {p["error"]}', flush=True); continue
            try:
                sdf = gpu_sdf(p['v'], p['f'], p['q'], device)
            except Exception as e:  # noqa: BLE001
                n_err += 1; mw.writerow([p['rel'], f'error: sdf {type(e).__name__}', '']); mf.flush()
                torch.cuda.empty_cache(); continue
            dev = float(np.median(np.abs(np.abs(sdf) - p['udf'])))
            devs.append(dev)
            path = os.path.join(out_dir, p['rel']); os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + '.tmp.npz'
            np.savez(tmp, nvf_sdf=sdf)
            os.replace(tmp, path)
            n_ok += 1; mw.writerow([p['rel'], 'ok', f'{dev:.2e}']); mf.flush()
            if i % 200 == 0:
                el = time.time() - t0
                print(f'  [{i + 1}/{len(todo)}] {p["rel"]}  |sdf|-udf median {dev:.1e}  neg {np.mean(sdf < 0):.2f}  '
                      f'{el / (i + 1):.2f}s/shape  eta {el / (i + 1) * (len(todo) - i - 1) / 3600:.2f}h', flush=True)
    mf.close()
    print(f'shard {k}/{n} done: ok {n_ok} err {n_err} in {(time.time() - t0) / 3600:.2f} h; '
          f'|sdf|-udf median over shapes {np.median(devs) if devs else float("nan"):.2e}', flush=True)


if __name__ == '__main__':
    main()
