"""Shared-encoder effect with CALIBRATED occ (weighted BCE, occ_pos_weight=15).

Solo  : sdf=failure_bins/sdf, pc=failure_bins/pc, occ=failure_bins_wbce15/occ
        (exp_sdf_only_1k, exp_pc_only_1k, chairs_occ_only_dcgan_wbce15)
Joint : failure_bins_joint_wbce15/{sdf,pc,occ}  (chairs_both_dcgan_wbce15, shared enc)

Same report as compare_solo_vs_joint.py. Also prints the plain-occ joint numbers
inline for reference so the calibration effect on the shared-encoder story is visible.
"""
import json, itertools
import numpy as np
from scipy.stats import spearmanr

REPS = ['sdf', 'pc', 'occ']
SOLO = {'sdf': 'output/ae/analysis/failure_bins/sdf',
        'pc':  'output/ae/analysis/failure_bins/pc',
        'occ': 'output/ae/analysis/failure_bins_wbce15/occ'}
JOINT = {r: f'output/ae/analysis/failure_bins_joint_wbce15/{r}' for r in REPS}

def load(pathmap):
    return {r: {x['shape_id']: x for x in json.load(open(f'{pathmap[r]}/all_shapes.json'))} for r in REPS}

solo, joint = load(SOLO), load(JOINT)
ids = [s for s in solo['sdf'] if all(s in solo[r] and s in joint[r] for r in REPS)]
N = len(ids)
def arr(d, r): return np.array([d[r][s]['error'] for s in ids])
def pcts(d, r):
    e = arr(d, r); o = e.argsort(); rk = np.empty(N); rk[o] = np.arange(N)
    return {ids[i]: 100*rk[i]/(N-1) for i in range(N)}

print(f'N={N}.  CALIBRATED occ (wbce15).  SOLO=own-encoder,  JOINT=chairs_both_dcgan_wbce15 shared encoder\n')
print('(1) Per-rep aggregate error (mean / median):')
for r in REPS:
    s, j = arr(solo, r), arr(joint, r)
    print(f'  {r:4} solo {s.mean():7.3f}/{np.median(s):6.3f}  joint {j.mean():7.3f}/{np.median(j):6.3f}  Δmed {np.median(j)-np.median(s):+.3f}')
print('\n(2) Per-shape solo->joint:')
for r in REPS:
    s, j = arr(solo, r), arr(joint, r)
    print(f'  {r:4} rank-corr ρ={spearmanr(s,j).statistic:+.3f}  #improved={int((j<s).sum())} #worsened={int((j>s).sum())}')
print('\n(3) Cross-rep error correlation:')
for tag, d in [('SOLO ', solo), ('JOINT', joint)]:
    row = '  '.join(f'{a}-{b} {spearmanr(arr(d,a),arr(d,b)).statistic:+.3f}' for a, b in itertools.combinations(REPS, 2))
    print(f'  {tag}: {row}')
print('\n(4) Strong contrasts (worst-quartile pct>=75 vs best-quartile pct<=25):')
for tag, d in [('SOLO', solo), ('JOINT', joint)]:
    P = {r: pcts(d, r) for r in REPS}; tot = set()
    print(f'  -- {tag} --')
    for a, b in itertools.permutations(REPS, 2):
        sel = [s for s in ids if P[a][s] >= 75 and P[b][s] <= 25]
        if sel: tot |= set(sel); print(f'     {a} fails / {b} excellent : {len(sel)}')
    print(f'     => unique: {len(tot)}')
