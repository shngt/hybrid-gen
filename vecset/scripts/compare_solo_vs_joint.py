"""Shared-encoder effect: solo (own encoder per rep) vs joint (one shared encoder).

Solo  = failure_bins/{sdf,pc,occ}          (exp_sdf_only_1k, exp_pc_only_1k, chairs_occ_only_dcgan; all plain BCE)
Joint = failure_bins_joint/{sdf,pc,occ}    (chairs_both_dcgan, shared encoder, plain BCE occ)

Reports: (1) per-rep aggregate solo vs joint, (2) per-shape solo->joint change +
rank correlation (does sharing preserve which shapes are hard?), (3) cross-rep
error correlation in solo vs joint (does the shared latent make reps agree more?),
(4) strong-contrast counts (one rep excellent / another fails) solo vs joint.
"""

import json, itertools
import numpy as np
from scipy.stats import spearmanr

REPS = ['sdf', 'pc', 'occ']
SOLO = 'output/ae/analysis/failure_bins'
JOINT = 'output/ae/analysis/failure_bins_joint'

def load(root, rep):
    return {r['shape_id']: r for r in json.load(open(f'{root}/{rep}/all_shapes.json'))}

solo = {r: load(SOLO, r) for r in REPS}
joint = {r: load(JOINT, r) for r in REPS}
ids = [s for s in solo['sdf'] if all(s in solo[r] and s in joint[r] for r in REPS)]
N = len(ids)

def arr(d, rep): return np.array([d[rep][s]['error'] for s in ids])
def pcts(d, rep):
    e = arr(d, rep); o = e.argsort(); rk = np.empty(N); rk[o] = np.arange(N)
    return {ids[i]: 100*rk[i]/(N-1) for i in range(N)}

print(f'N={N} shapes.  SOLO=own-encoder-per-rep,  JOINT=chairs_both_dcgan shared encoder\n')

print('(1) Per-rep aggregate error (mean / median):   [sdf/pc = CDx1e3 lower better; occ = 1-IoU lower better]')
for rep in REPS:
    s, j = arr(solo, rep), arr(joint, rep)
    print(f'  {rep:4}  solo {s.mean():7.3f} / {np.median(s):6.3f}   joint {j.mean():7.3f} / {np.median(j):6.3f}'
          f'   Δmedian {np.median(j)-np.median(s):+.3f}')

print('\n(2) Per-shape solo->joint (does sharing preserve which shapes are hard?):')
for rep in REPS:
    s, j = arr(solo, rep), arr(joint, rep)
    rho = spearmanr(s, j).statistic
    better = int((j < s).sum()); worse = int((j > s).sum())
    print(f'  {rep:4}  rank-corr(solo,joint) ρ={rho:+.3f}   #improved={better} #worsened={worse}')

def xcorr(d, tag):
    print(f'\n(3{tag}) Cross-rep error correlation ({"JOINT shared enc" if tag=="b" else "SOLO own enc"}):')
    for a, b in itertools.combinations(REPS, 2):
        print(f'   {a}-{b}: {spearmanr(arr(d,a),arr(d,b)).statistic:+.3f}')
xcorr(solo, 'a'); xcorr(joint, 'b')

print('\n(4) Strong contrasts (one rep worst-quartile pct>=75 while another best-quartile pct<=25):')
for d, tag in [(solo, 'SOLO'), (joint, 'JOINT')]:
    P = {rep: pcts(d, rep) for rep in REPS}
    print(f'  -- {tag} --')
    tot = set()
    for a, b in itertools.permutations(REPS, 2):
        sel = [s for s in ids if P[a][s] >= 75 and P[b][s] <= 25]
        if sel:
            tot |= set(sel)
            print(f'     {a} fails / {b} excellent : {len(sel)}')
    print(f'     => unique: {len(tot)}')
