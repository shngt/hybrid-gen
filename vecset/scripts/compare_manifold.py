"""Effect of interpolated-latent (manifold) cross-consistency at 1x/2x/4x.

Baseline = calibrated joint with NO consistency (failure_bins_joint_wbce15).
Variants = same joint + manifold cross-cons (SDF<->PC) on interpolated latents,
           at interp_multiplier 1x / 2x / 4x.

All share the calibrated-joint recipe (occ_pos_weight=15, shared encoder). Reports
per-rep val error and the SDF<->PC / SDF<->occ / PC<->occ error correlations, so
the effect of adding (and scaling) interpolated-latent consistency is visible.
"""
import json, itertools
import numpy as np
from scipy.stats import spearmanr

REPS = ['sdf', 'pc', 'occ']
MODELS = {
    'baseline (no cons)': 'output/ae/analysis/failure_bins_joint_wbce15',
    'manifold 1x':        'output/ae/analysis/failure_bins_manifold1x',
    'manifold 2x':        'output/ae/analysis/failure_bins_manifold2x',
    'manifold 4x':        'output/ae/analysis/failure_bins_manifold4x',
}

def load(root):
    try:
        return {r: {x['shape_id']: x for x in json.load(open(f'{root}/{r}/all_shapes.json'))} for r in REPS}
    except FileNotFoundError:
        return None

data = {name: load(root) for name, root in MODELS.items()}
avail = {n: d for n, d in data.items() if d is not None}
ids = None
for d in avail.values():
    s = set.intersection(*[set(d[r]) for r in REPS])
    ids = s if ids is None else (ids & s)
ids = sorted(ids)
print(f'N={len(ids)} common shapes.  Models available: {list(avail)}\n')

def err(d, r): return np.array([d[r][s]['error'] for s in ids])

print('Per-rep val error (mean / median):  sdf,pc = CDx1e3 ; occ = 1-IoU  (lower=better)')
hdr = '  {:22}'.format('model') + ''.join(f'{r:>16}' for r in REPS)
print(hdr)
for name, d in avail.items():
    row = '  {:22}'.format(name)
    for r in REPS:
        e = err(d, r); row += f'  {e.mean():6.2f}/{np.median(e):6.2f}'
    print(row)

print('\nCross-rep error correlation (Spearman):')
print('  {:22}{:>12}{:>12}{:>12}'.format('model', 'sdf-pc', 'sdf-occ', 'pc-occ'))
for name, d in avail.items():
    vals = {f'{a}-{b}': spearmanr(err(d, a), err(d, b)).statistic for a, b in itertools.combinations(REPS, 2)}
    print('  {:22}{:>12.3f}{:>12.3f}{:>12.3f}'.format(name, vals['sdf-pc'], vals['sdf-occ'], vals['pc-occ']))

# vs baseline: per-shape improvement counts
if 'baseline (no cons)' in avail:
    base = avail['baseline (no cons)']
    print('\nvs baseline — per-shape #improved / #worsened (median Δ):')
    for name, d in avail.items():
        if name == 'baseline (no cons)':
            continue
        line = f'  {name:22}'
        for r in REPS:
            b, v = err(base, r), err(d, r)
            line += f'  {r}:{int((v<b).sum())}/{int((v>b).sum())} (Δ{np.median(v)-np.median(b):+.3f})'
        print(line)
