"""Is joint_nvf's point head also bad next to interior parts (and sheets)?

Companion to gain_nocross_points.py. At NVF queries (the point head's own query distribution, with exact
mesh closest points from shapenet_v2_sdf_nvf) every query is tagged by the type of the surface sample
nearest to its GT closest point: crossing, both_out (single-sided sheet) or both_in (interior / overlapping
part), sign test at +-DELTA along the normal as in data_prep/no_crossing_frac.py.

Errors are distances to the GT closest point, for
  pc     : joint model's point head, q + pc(q)
  proj_s : SDF-only model's surface projection, q - s(q) * grad s / |grad s|
  proj_j : joint model's SDF head, same projection
  zero   : predicting q itself (= distance to the surface; the trivial baseline)
binned by GT distance |q - c|. Per shape and (tag, band) it stores n and the error sums.
  run:       python pc_nocross_points.py run --shard 0/4 --out <dir>
  summarize: python pc_nocross_points.py summarize --out <dir>
"""
import argparse
import glob
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'data_prep'))
from gain_nocross import DB, SPLIT, MODELS, NQ  # noqa: E402

TAGS = ('cross', 'both_out', 'both_in')
BANDS = (0, 0.0025, 0.005, 0.01, 0.02, 0.05, 1e9)
DELTA = 0.0025
ERRS = ('zero', 'pc', 'proj_s', 'proj_j')


def run(a):
    import torch
    import mesh2sdf
    from multiprocessing import Pool
    from scipy.spatial import cKDTree
    from no_crossing_frac import cpu_prepare
    from models import autoencoder as A
    k, n = map(int, a.shard.split('/'))
    rels = [l.strip() + '.npz' for l in open(SPLIT) if l.strip()][k::n][:a.limit or None]
    ms = {}
    for nm, fac, pth in MODELS:
        m = A.__dict__[fac](pc_size=8192).cuda().eval()
        m.load_state_dict(torch.load(pth, map_location='cpu', weights_only=False)['model'], strict=True)
        ms[nm] = m

    def proj(m, x, qt):
        q = qt.clone().requires_grad_(True)
        with torch.enable_grad():
            s = m.decode('sdf', x, q).squeeze(-1)
            g, = torch.autograd.grad(s.sum(), q)
        g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return (q - s[..., None] * g).detach()

    nb = len(BANDS) - 1
    out = np.zeros((len(rels), len(TAGS), nb, 1 + len(ERRS)))   # n, then error sums
    ok = np.zeros(len(rels), bool)
    with Pool(a.workers) as pool:
        for j, r in enumerate(pool.imap(cpu_prepare, rels, chunksize=1)):
            if 'error' in r:
                print(r['rel'], 'ERROR', r['error'], flush=True); continue
            nvfp = os.path.join(DB + '_nvf', r['rel'])
            if not os.path.exists(nvfp):
                print(r['rel'], 'no nvf file', flush=True); continue
            tri = torch.from_numpy(r['v']).cuda()[torch.from_numpy(r['f']).cuda()].contiguous()
            p = torch.from_numpy(r['p']).cuda(); nrm = torch.from_numpy(r['n']).cuda()
            s2 = mesh2sdf.mesh2sdf_gpu(torch.cat([p + DELTA * nrm, p - DELTA * nrm]).contiguous(), tri)[0].cpu().numpy()
            sp, sm = s2[:len(p)] >= 0, s2[len(p):] >= 0
            tag_s = np.where(sp != sm, 0, np.where(sp, 1, 2))
            rng = np.random.default_rng(j * n + k)
            with np.load(nvfp) as nd:
                i = rng.choice(len(nd['nvf_query_points']), NQ, replace=False)
                q, c = nd['nvf_query_points'][i].astype(np.float32), nd['nvf_closest_pt'][i].astype(np.float32)
            tag_q = tag_s[cKDTree(r['p']).query(c)[1]]
            dist = np.linalg.norm(q - c, axis=1)
            band = np.digitize(dist, BANDS) - 1
            surf = np.load(os.path.join(DB, r['rel']))['surface_points']
            sin = torch.from_numpy(surf[rng.choice(len(surf), 8192, replace=False)]).float()[None].cuda()
            qt = torch.from_numpy(q)[None].cuda()
            with torch.no_grad():
                xs = ms['sdf'].learn(ms['sdf'].encode(sin)['x'])
                xj = ms['joint'].learn(ms['joint'].encode(sin)['x'])
                pc = qt + ms['joint'].decode('pc', xj, qt)
            preds = {'pc': pc, 'proj_s': proj(ms['sdf'], xs, qt), 'proj_j': proj(ms['joint'], xj, qt)}
            err = {'zero': dist}
            for kk, v in preds.items():
                err[kk] = np.linalg.norm(v[0].cpu().numpy() - c, axis=1)
            for t in range(3):
                for b in range(nb):
                    cm = (tag_q == t) & (band == b)
                    out[j, t, b] = [cm.sum()] + [err[e][cm].sum() for e in ERRS]
            ok[j] = True
            if j % 100 == 0:
                print(f'[{j + 1}/{len(rels)}] {r["rel"]}', flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, f'pc_shard{k}of{n}.npz'), sums=out[ok], rels=np.array(rels)[ok])
    print(f'shard {k}/{n} done: {ok.sum()} shapes', flush=True)


def summarize(a):
    fs = sorted(glob.glob(os.path.join(a.out, 'pc_shard*.npz')))
    S = np.concatenate([np.load(f)['sums'] for f in fs])
    nb = len(BANDS) - 1
    bl = [f'{BANDS[b]}-{BANDS[b + 1] if BANDS[b + 1] < 1 else "inf"}' for b in range(nb)]
    print(f'{len(S)} shapes. Mean distance to the GT closest point (x1e-3), pooled:')
    for b in list(range(nb)) + ['all']:
        sl = S[:, :, b] if b != 'all' else S.sum(2)
        print(f'\n|q-c| band {bl[b] if b != "all" else "all"}')
        print(f'  {"tag":9s} {"n":>10s} ' + ' '.join(f'{e:>8s}' for e in ERRS))
        for t in range(3):
            tot = sl[:, t].sum(0); nn = tot[0]
            print(f'  {TAGS[t]:9s} {int(nn):10d} ' + ' '.join(f'{1e3 * tot[1 + e] / max(nn, 1):8.3f}' for e in range(len(ERRS))))
    # within shape and band: mean error at flagged minus at crossing queries
    print('\nWithin shape and band, mean error at no-crossing minus at crossing queries (x1e-3),')
    print('cells with >=30 of each kind, weighted by the smaller count, bootstrap 95% CI over shapes:')
    rng = np.random.default_rng(0)
    for t in (1, 2):
        for ei, e in enumerate(ERRS):
            if e == 'zero':
                continue
            diffs, ws, sid = [], [], []
            for si in range(len(S)):
                for b in range(nb):
                    n0, n1 = S[si, 0, b, 0], S[si, t, b, 0]
                    if n0 >= 30 and n1 >= 30:
                        diffs.append(S[si, t, b, 1 + ei] / n1 - S[si, 0, b, 1 + ei] / n0)
                        ws.append(min(n0, n1)); sid.append(si)
            diffs, ws, sid = map(np.array, (diffs, ws, sid))
            est = np.average(diffs, weights=ws)
            us = np.unique(sid); idx = {u: np.where(sid == u)[0] for u in us}; bs = []
            for _ in range(500):
                m = np.concatenate([idx[u] for u in rng.choice(us, len(us))])
                bs.append(np.average(diffs[m], weights=ws[m]))
            print(f'  {TAGS[t]:9s} {e:7s} {1e3 * est:+.3f}  [{1e3 * np.quantile(bs, .025):+.3f}, '
                  f'{1e3 * np.quantile(bs, .975):+.3f}]  ({len(us)} shapes)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'summarize'])
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--out', default=os.path.join(REPO, 'crossdecode_reimpl/output/analysis/pc_nocross_points'))
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else summarize(a)
