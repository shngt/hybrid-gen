"""Mesh metrics (Chamfer, F-score) averaged over the last 50 evaluated checkpoints of each run.

For every (run, checkpoint) it reconstructs a FIXED subset of val shapes (same shapes, same 8192-point
input sample and same GT sample for every run/checkpoint, so comparisons are paired), extracts the
SDF zero level set with marching cubes, samples 8192 points and compares with 8192 GT surface points.
All mesh components are kept (no largest-component filtering: thin/multi-part shapes would be unfairly hurt).

Averaged weights (no EMA was kept during training): an --epochs token 'swa50' is the uniform average of the
last-50 checkpoints, 'emaN' an exponentially weighted average of them with half-life N epochs
(weight 0.5**((999-e)/N)): post-hoc approximations of EMA from 5-epoch snapshots.

Metrics per shape: chamfer_l2sq (squared L2, summed both ways, x1e3: utils/geometry.py convention),
chamfer_lin (L2, mean each way /2), F-score at tau in TAUS (precision = pred pts within tau of GT,
recall = GT pts within tau of pred). Empty meshes are recorded as failures (NaN).
Also occupancy (sdf<0) tp/fp/fn at 20k fixed vol_points and 20k fixed near_points per shape (pooled IoU).
  run:       python eval_last50.py run --shard 0/4 --out <dir>
  summarize: python eval_last50.py summarize --out <dir>
"""
import argparse, glob, json, os
import numpy as np

DB = os.path.join(os.environ.get('SCRATCH', ''), 'rotsync/shapenet_v2_sdf')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(REPO, 'data_prep/split_val.txt')
OUTD = os.path.join(REPO, 'crossdecode_reimpl/output')
RUNS = {f'{m}_adamw_s{s}': ('point_vec1024x32_dim1024_depth24_nb' + ('_joint_pc' if m == 'joint_nvf' else ''))
        for m in ('sdf', 'joint_nvf') for s in (0, 1, 2)}
EPOCHS = list(range(755, 1000, 5)) + [999]          # the last 50 evaluations
TAUS = (0.01, 0.02)
NPTS = 8192


def shapes(n):
    rels = [l.strip() + '.npz' for l in open(SPLIT) if l.strip()]
    return [rels[i] for i in sorted(np.random.default_rng(0).choice(len(rels), n, replace=False))]


def state(rn, e):
    import torch
    ld = lambda ep: torch.load(os.path.join(OUTD, rn, f'checkpoint-{ep}.pth'), map_location='cpu', weights_only=False, mmap=True)['model']
    if isinstance(e, int):
        return ld(e)
    w = np.ones(len(EPOCHS)) if e == 'swa50' else 0.5 ** ((999 - np.array(EPOCHS)) / float(e[3:]))
    w = w / w.sum(); avg = None
    for wi, ep in zip(w, EPOCHS):
        sd = ld(ep)
        if avg is None:
            avg = {k: v.float() * wi for k, v in sd.items()}
        else:
            for k, v in sd.items(): avg[k] += v.float() * wi
    return avg


def run(a):
    import torch, trimesh
    from skimage.measure import marching_cubes
    from models import autoencoder as A
    k, n = map(int, a.shard.split('/'))
    rels = shapes(a.n_shapes)
    data = []
    for i, r in enumerate(rels):                      # fixed inputs/GT per shape
        rng = np.random.default_rng(1000 + i)
        d = np.load(os.path.join(DB, r))
        surf = d['surface_points'].astype(np.float32)
        iv = rng.choice(len(d['vol_points']), 20000, replace=False); inr = rng.choice(len(d['near_points']), 20000, replace=False)
        data.append((surf[rng.choice(len(surf), 8192, replace=False)], surf[rng.choice(len(surf), NPTS, replace=False)],
                     d['vol_points'][iv].astype(np.float32), d['vol_sdf'][iv] < 0, d['near_points'][inr].astype(np.float32), d['near_sdf'][inr] < 0))
    lin = torch.linspace(-1., 1., a.res, device='cuda')
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), -1).reshape(1, -1, 3)
    eps = [int(e) if e.isdigit() else e for e in a.epochs.split(',')] if a.epochs else EPOCHS
    tasks = [(rn, e) for rn in (a.runs.split(',') if a.runs else RUNS) for e in eps][k::n]
    os.makedirs(a.out, exist_ok=True)
    for rn, e in tasks:
        fo = os.path.join(a.out, f'{rn}_ep{e}.json')
        if os.path.exists(fo):
            continue
        m = A.__dict__[RUNS[rn]](pc_size=8192).cuda().eval()
        m.load_state_dict(state(rn, e), strict=True)
        res = {'cd_l2sq': [], 'cd_lin': []} | {f'f@{t}': [] for t in TAUS} | {'vol_tpfpfn': [], 'near_tpfpfn': []}
        for i, (sin, gt, vq, vg, nq, ng) in enumerate(data):
            with torch.no_grad():
                x = m.learn(m.encode(torch.from_numpy(sin)[None].cuda())['x'])
                for q, g, key in ((vq, vg, 'vol_tpfpfn'), (nq, ng, 'near_tpfpfn')):
                    pr = (m.decode('sdf', x, torch.from_numpy(q)[None].cuda()).squeeze(-1)[0] < 0).cpu().numpy()
                    res[key].append([int((pr & g).sum()), int((pr & ~g).sum()), int((~pr & g).sum())])
                vol = torch.cat([m.decode('sdf', x, grid[:, j:j + 64 ** 3]).squeeze(-1) for j in range(0, grid.shape[1], 64 ** 3)], 1)
            vol = vol[0].reshape(a.res, a.res, a.res).float().cpu().numpy()
            if vol.min() >= 0 or vol.max() <= 0:
                for kk in res: res[kk].append(float('nan'))
                continue
            v, f, _, _ = marching_cubes(vol, 0.0)
            v = v / (a.res - 1) * 2 - 1
            pts, _ = trimesh.sample.sample_surface(trimesh.Trimesh(v, f, process=False), NPTS, seed=i)
            P = torch.from_numpy(np.asarray(pts, np.float32)).cuda(); G = torch.from_numpy(gt).cuda()
            d = torch.cdist(P, G); dp = d.min(1)[0]; dg = d.min(0)[0]
            res['cd_l2sq'].append(float((dp.pow(2).mean() + dg.pow(2).mean()) * 1e3))
            res['cd_lin'].append(float((dp.mean() + dg.mean()) / 2))
            for t in TAUS:
                pr = float((dp < t).float().mean()); rc = float((dg < t).float().mean())
                res[f'f@{t}'].append(2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0)
        json.dump(dict(run=rn, epoch=e, res=a.res, shapes=rels, **res), open(fo, 'w'))
        print(f'{rn} {e}: cd_l2sq med {np.nanmedian(res["cd_l2sq"]):.3f}  f@0.01 {np.nanmean(res["f@0.01"]):.3f}', flush=True)
        del m; torch.cuda.empty_cache()


def summarize(a):
    R = {}
    for f in glob.glob(os.path.join(a.out, '*_ep*.json')):
        d = json.load(open(f)); R.setdefault(d['run'], {})[d['epoch']] = d
    keys = ['cd_l2sq', 'cd_lin'] + [f'f@{t}' for t in TAUS]
    def iou(d, key):
        if key not in d: return float('nan')
        tp, fp, fn = np.array(d[key]).sum(0); return tp / (tp + fp + fn)
    print('Per named checkpoint (ep999 and averaged weights):')
    for rn in sorted(R):
        for e in [x for x in R[rn] if not isinstance(x, int) or x == 999]:
            d = R[rn][e]
            print(f'  {rn:20s} {str(e):7s} vol IoU {iou(d, "vol_tpfpfn"):.4f}  near IoU {iou(d, "near_tpfpfn"):.4f}  '
                  f'cd_l2sq mean {np.nanmean(d["cd_l2sq"]):.4f} med {np.nanmedian(d["cd_l2sq"]):.4f}  '
                  + ' '.join(f'{k} {np.nanmean(d[k]):.4f}' for k in keys[2:]) + f'  fails {int(np.isnan(np.array(d["cd_l2sq"], float)).sum())}')
    print('\nLast-50 checkpoint means:')
    print(f'{"run":20s} {"n_ckpt":>6s} ' + ' '.join(f'{k + " mean":>13s} {k + " med":>12s}' for k in keys[:2]) + ' ' + ' '.join(f'{k:>8s}' for k in keys[2:]) + '  fails/ckpt')
    for rn in sorted(R):
        eps = sorted(x for x in R[rn] if isinstance(x, int)); per = {k: [] for k in keys}; fails = []
        for e in eps:
            d = R[rn][e]
            for k in keys:
                arr = np.array(d[k], float)
                per[k].append((np.nanmean(arr), np.nanmedian(arr)))
            fails.append(int(np.isnan(np.array(d['cd_l2sq'], float)).sum()))
        cell = lambda k, j: np.mean([p[j] for p in per[k]])
        vi = np.nanmean([iou(R[rn][e], 'vol_tpfpfn') for e in eps]); ni = np.nanmean([iou(R[rn][e], 'near_tpfpfn') for e in eps])
        print(f'{rn:20s} {len(eps):6d} ' + ' '.join(f'{cell(k, 0):13.4f} {cell(k, 1):12.4f}' for k in keys[:2]) + ' '
              + ' '.join(f'{cell(k, 0):8.4f}' for k in keys[2:]) + f'  {np.mean(fails):.2f}   vol IoU {vi:.4f} near IoU {ni:.4f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'summarize'])
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--n_shapes', type=int, default=200)
    ap.add_argument('--res', type=int, default=128)
    ap.add_argument('--runs', default='')
    ap.add_argument('--epochs', default='', help="comma list: ints and/or swa50, ema25, ema100 (default: last-50 epochs)")
    ap.add_argument('--out', default=os.path.join(REPO, 'crossdecode_reimpl/output/analysis/eval_last50'))
    a = ap.parse_args()
    run(a) if a.cmd == 'run' else summarize(a)
