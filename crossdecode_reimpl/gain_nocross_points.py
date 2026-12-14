"""Within-shape test: does joint_nvf's near-occupancy gain sit at queries next to no-crossing surface?

The shape-level split (gain_nocross.py) is confounded with difficulty and category. Here every near
query is tagged by the type of its nearest surface sample: crossing (sign flips across the surface at
+-delta), both_out (single-sided sheet) or both_in (interior / overlapping part). Comparing the two
models' accuracy between tags *within the same shape and |sdf| band* removes between-shape confounds.

Per shape it stores, for each (tag, |sdf| band) cell: n, correct_sdf, correct_joint.
  run:       python gain_nocross_points.py run --shard 0/4 --out <dir>
  summarize: python gain_nocross_points.py summarize --out <dir>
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


def run(a):
    import torch
    import mesh2sdf
    from multiprocessing import Pool
    from scipy.spatial import cKDTree
    from no_crossing_frac import cpu_prepare
    from models import autoencoder as A
    k, n = map(int, a.shard.split('/'))
    rels = [l.strip() + '.npz' for l in open(SPLIT) if l.strip()][k::n][:a.limit or None]
    ms = []
    for nm, fac, pth in MODELS:
        m = A.__dict__[fac](pc_size=8192).cuda().eval()
        m.load_state_dict(torch.load(pth, map_location='cpu', weights_only=False)['model'], strict=True)
        ms.append((nm, m))
    nb = len(BANDS) - 1
    out = np.zeros((len(rels), len(TAGS), nb, 3), np.int64)   # n, correct_sdf, correct_joint
    ok = np.zeros(len(rels), bool)
    with Pool(a.workers) as pool:
        for j, r in enumerate(pool.imap(cpu_prepare, rels, chunksize=1)):
            if 'error' in r:
                print(r['rel'], 'ERROR', r['error'], flush=True); continue
            tri = torch.from_numpy(r['v']).cuda()[torch.from_numpy(r['f']).cuda()].contiguous()
            p = torch.from_numpy(r['p']).cuda(); nrm = torch.from_numpy(r['n']).cuda()
            s2 = mesh2sdf.mesh2sdf_gpu(torch.cat([p + DELTA * nrm, p - DELTA * nrm]).contiguous(), tri)[0].cpu().numpy()
            sp, sm = s2[:len(p)] >= 0, s2[len(p):] >= 0
            tag_s = np.where(sp != sm, 0, np.where(sp, 1, 2))          # per surface sample
            d = np.load(os.path.join(DB, r['rel']))
            rng = np.random.default_rng(j * n + k)
            near, nsdf, surf = d['near_points'], d['near_sdf'], d['surface_points']
            i = rng.choice(len(near), NQ, replace=False); q, s = near[i], nsdf[i]
            tag_q = tag_s[cKDTree(r['p']).query(q)[1]]
            band = np.digitize(np.abs(s), BANDS) - 1
            gt = s < 0
            sin = torch.from_numpy(surf[rng.choice(len(surf), 8192, replace=False)]).float()[None].cuda()
            qt = torch.from_numpy(q).float()[None].cuda()
            corr = []
            with torch.no_grad():
                for nm, m in ms:
                    x = m.learn(m.encode(sin)['x'])
                    corr.append((m.decode('sdf', x, qt).squeeze(-1).squeeze(0).cpu().numpy() < 0) == gt)
            for t in range(3):
                for b in range(nb):
                    c = (tag_q == t) & (band == b)
                    out[j, t, b] = (c.sum(), corr[0][c].sum(), corr[1][c].sum())
            ok[j] = True
            if j % 100 == 0:
                print(f'[{j + 1}/{len(rels)}] {r["rel"]}', flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, f'points_shard{k}of{n}.npz'), counts=out[ok], rels=np.array(rels)[ok])
    print(f'shard {k}/{n} done: {ok.sum()} shapes', flush=True)


def summarize(a):
    C = np.concatenate([np.load(f)['counts'] for f in sorted(glob.glob(os.path.join(a.out, 'points_shard*.npz')))])
    rels = np.concatenate([np.load(f)['rels'] for f in sorted(glob.glob(os.path.join(a.out, 'points_shard*.npz')))])
    nb = len(BANDS) - 1
    bl = [f'{BANDS[b]}-{BANDS[b + 1] if BANDS[b + 1] < 1 else "inf"}' for b in range(nb)]
    print(f'{len(C)} shapes. Error rate (1 - occupancy accuracy) and the joint model\'s reduction of it, pooled:')
    print(f'{"|sdf| band":14s} ' + ' '.join(f'{t:>27s}' for t in TAGS))
    for b in range(nb):
        cells = []
        for t in range(3):
            nn, cs, cj = C[:, t, b].sum(0)
            cells.append(f'{nn:9d} {1 - cs / max(nn, 1):.3f}->{1 - cj / max(nn, 1):.3f} ({100 * (cj - cs) / max(nn, 1):+.2f})')
        print(f'{bl[b]:14s} ' + ' '.join(f'{c:>27s}' for c in cells))
    print('\nShare of all queries / of the joint gain (correct-count change) by tag:')
    tot = C[..., 2].sum() - C[..., 1].sum()
    for t in range(3):
        g = C[:, t, :, 2].sum() - C[:, t, :, 1].sum()
        print(f'  {TAGS[t]:9s} queries {100 * C[:, t, :, 0].sum() / C[..., 0].sum():5.1f}%   gain {100 * g / tot:6.1f}%')
    # paired within-shape, within-band: gain(flagged) - gain(crossing), weighted by min count
    print('\nWithin shape and band, accuracy gain at no-crossing minus at crossing queries')
    print('(per (shape, band) cell with >=50 queries of each kind; weighted by the smaller count; bootstrap 95% CI over shapes):')
    rng = np.random.default_rng(0)
    for t in (1, 2, 'any'):
        diffs, ws, sid = [], [], []
        for si in range(len(C)):
            for b in range(nb):
                n0, c0s, c0j = C[si, 0, b]
                if t == 'any':
                    n1, c1s, c1j = C[si, 1, b] + C[si, 2, b]
                else:
                    n1, c1s, c1j = C[si, t, b]
                if n0 >= 50 and n1 >= 50:
                    diffs.append((c1j - c1s) / n1 - (c0j - c0s) / n0); ws.append(min(n0, n1)); sid.append(si)
        diffs, ws, sid = map(np.array, (diffs, ws, sid))
        est = np.average(diffs, weights=ws)
        us = np.unique(sid); bs = []
        for _ in range(1000):
            pick = rng.choice(us, len(us)); m = np.concatenate([np.where(sid == u)[0] for u in pick])
            bs.append(np.average(diffs[m], weights=ws[m]))
        name = TAGS[t] if t != 'any' else 'any no-cross'
        print(f'  {name:13s} {100 * est:+.3f} pts  [{100 * np.quantile(bs, .025):+.3f}, {100 * np.quantile(bs, .975):+.3f}]  '
              f'({len(us)} shapes, {len(diffs)} cells)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'summarize'])
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--out', default=os.path.join(REPO, 'crossdecode_reimpl/output/analysis/gain_nocross_points'))
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else summarize(a)
