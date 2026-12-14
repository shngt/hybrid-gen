"""Split joint_nvf's near-occupancy gain over sdf-only by the per-shape no-crossing fraction.

Third explanation for the gain (besides gradient supervision and query density): where the sdf_gen
labels have no sign change across the surface (single-sided sheets, interior parts; see
data_prep/no_crossing_frac.py), the SDF target is self-contradictory and the point head's closest-point
target is not. If so, the gain should concentrate in high no-crossing shapes.

Inference only. Same metric as gain_decomp.py: occupancy (sdf<0) at near_points vs the GT sign, pooled
IoU. Per shape it stores tp/fp/fn for each model (all near queries, and |sdf|<0.01 only), so any binning
can be pooled afterwards.

  run:       python gain_nocross.py run --shard 0/4 --out <dir>          (one process per GPU)
  summarize: python gain_nocross.py summarize --out <dir> [--delta 0.0025]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

DB = os.path.join(os.environ.get('SCRATCH', ''), 'rotsync/shapenet_v2_sdf')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(REPO, 'data_prep/split_val.txt')
NOCROSS = os.path.join(REPO, 'crossdecode_reimpl/output/analysis/no_crossing')
OUTD = os.path.join(REPO, 'crossdecode_reimpl/output')
MODELS = [('sdf', 'point_vec1024x32_dim1024_depth24_nb', f'{OUTD}/shp_v2_sdf1/checkpoint-999.pth'),
          ('joint', 'point_vec1024x32_dim1024_depth24_nb_joint_pc', f'{OUTD}/joint_nvf_v1/checkpoint-999.pth')]
NQ = 16000
NEAR_BAND = 0.01


def run(a):
    import torch
    from models import autoencoder as A
    k, n = map(int, a.shard.split('/'))
    rels = [l.strip() + '.npz' for l in open(SPLIT) if l.strip()][k::n][:a.limit or None]
    ms = []
    for nm, fac, pth in MODELS:
        m = A.__dict__[fac](pc_size=8192).cuda().eval()
        ck = torch.load(pth, map_location='cpu', weights_only=False)
        missing, unexpected = m.load_state_dict(ck.get('model', ck), strict=False)
        assert not [x for x in missing if 'decoder' not in x and 'pc' not in x], f'{nm}: missing {missing[:5]}'
        print(f'loaded {nm} {pth} (missing {len(missing)}, unexpected {len(unexpected)})', flush=True)
        ms.append((nm, m))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for j, rel in enumerate(rels):
        d = np.load(os.path.join(DB, rel))
        rng = np.random.default_rng(j * n + k)                    # deterministic per shape
        near, nsdf, surf = d['near_points'], d['near_sdf'], d['surface_points']
        i = rng.choice(len(near), NQ, replace=False); p, s = near[i], nsdf[i]
        sin = torch.from_numpy(surf[rng.choice(len(surf), 8192, replace=False)]).float()[None].cuda()
        q = torch.from_numpy(p).float()[None].cuda()
        gt = s < 0; band = np.abs(s) < NEAR_BAND
        row = dict(synset=rel.split('/')[0], id=rel.split('/')[1][:-4])
        with torch.no_grad():
            for nm, m in ms:
                x = m.learn(m.encode(sin)['x'])
                pr = (m.decode('sdf', x, q).squeeze(-1).squeeze(0).cpu().numpy() < 0)
                for tag, mask in (('all', slice(None)), ('band', band)):
                    g, r = gt[mask], pr[mask]
                    row[f'{nm}_{tag}_tp'] = int(np.sum(g & r)); row[f'{nm}_{tag}_fp'] = int(np.sum(~g & r))
                    row[f'{nm}_{tag}_fn'] = int(np.sum(g & ~r))
        rows.append(row)
        if j % 100 == 0:
            print(f'[{j + 1}/{len(rels)}] {rel}', flush=True)
    with open(os.path.join(a.out, f'gain_shard{k}of{n}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'shard {k}/{n} done: {len(rows)} shapes', flush=True)


def summarize(a):
    def load(pattern):
        out = {}
        for f in glob.glob(pattern):
            for r in csv.DictReader(open(f)):
                out[(r['synset'], r['id'])] = r
        return out
    g = load(os.path.join(a.out, 'gain_shard*.csv')); nc = load(os.path.join(NOCROSS, 'no_crossing_shard*.csv'))
    keys = sorted(set(g) & set(nc))
    col = f'nocross_{a.delta}'
    frac = np.array([float(nc[k][col]) for k in keys])
    both_out = np.array([float(nc[k][f'both_out_{a.delta}']) for k in keys])
    both_in = np.array([float(nc[k][f'both_in_{a.delta}']) for k in keys])

    def counts(model, tag):
        return np.array([[int(g[k][f'{model}_{tag}_{c}']) for c in ('tp', 'fp', 'fn')] for k in keys])

    def iou(c):
        c = c.sum(0); return c[0] / max(c.sum(), 1)

    res = dict(n_shapes=len(keys), delta=a.delta, bins={})
    print(f'{len(keys)} shapes, no-crossing at delta={a.delta}: median {np.median(frac):.3f}, '
          f'mean {frac.mean():.3f} (both_out {both_out.mean():.3f}, both_in {both_in.mean():.3f})')
    for tag in ('all', 'band'):
        cs, cj = counts('sdf', tag), counts('joint', tag)
        si, ji = iou(cs), iou(cj)
        print(f'\n[{tag} near queries{"" if tag == "all" else f", |sdf|<{NEAR_BAND}"}]  overall: sdf {si:.4f}  joint {ji:.4f}  gain {ji - si:+.4f}')
        ps = cs[:, 0] / np.maximum(cs.sum(1), 1); pj = cj[:, 0] / np.maximum(cj.sum(1), 1)
        rho = np.corrcoef(np.argsort(np.argsort(frac)), np.argsort(np.argsort(pj - ps)))[0, 1]
        print(f'  Spearman(no-crossing frac, per-shape IoU gain) = {rho:+.3f}')
        edges = np.quantile(frac, np.linspace(0, 1, 6))
        print('  quintile  frac range        sdf_IoU  joint_IoU   gain    share_of_gain  n')
        tot_gain_counts = None
        bins = []
        for b in range(5):
            m = (frac >= edges[b]) & ((frac < edges[b + 1]) if b < 4 else (frac <= edges[b + 1]))
            bs, bj = iou(cs[m]), iou(cj[m])
            # share of the total gain in correct predictions: sum of (tp_j - fn_j - fp_j) - (tp_s - ...)
            score = lambda c: c[:, 0].sum() - c[:, 1].sum() - c[:, 2].sum()
            bins.append(dict(q=b + 1, lo=float(edges[b]), hi=float(edges[b + 1]), sdf=bs, joint=bj, gain=bj - bs,
                             dscore=float(score(cj[m]) - score(cs[m])), n=int(m.sum())))
        tot = sum(x['dscore'] for x in bins)
        for x in bins:
            x['share'] = x['dscore'] / tot if tot else float('nan')
            print(f'  Q{x["q"]}       {x["lo"]:.3f}-{x["hi"]:.3f}     {x["sdf"]:.4f}   {x["joint"]:.4f}   {x["gain"]:+.4f}   '
                  f'{100 * x["share"]:+6.1f}%        {x["n"]}')
        res['bins'][tag] = dict(sdf=si, joint=ji, gain=ji - si, spearman=rho, quintiles=bins)
    json.dump(res, open(os.path.join(a.out, f'gain_nocross_summary_{a.delta}.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'summarize'])
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default=os.path.join(OUTD, 'analysis/gain_nocross'))
    ap.add_argument('--delta', default='0.0025')
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else summarize(a)
