"""Cross-rep complementary-failure analysis using the wbce15 occ model.

SDF / PC from output/ae/analysis/failure_bins/, occ from the weighted-BCE
re-binning (failure_bins_wbce15/). Reports cross-rep error correlations, the
occ_frac axis, and per-pair / per-direction complementary example shapes
(one fails, the other succeeds). Also diffs the occ<->PC and occ<->SDF example
sets against the OLD (plain dcgan) occ so we can see what changed.
"""

import json
import numpy as np
from scipy.stats import spearmanr

BINS = 'output/ae/analysis/failure_bins'
OCC_NEW = 'output/ae/analysis/failure_bins_wbce15/occ/all_shapes.json'

def load(p):
    return {r['shape_id']: r for r in json.load(open(p))}

sdf = load(f'{BINS}/sdf/all_shapes.json')
pc  = load(f'{BINS}/pc/all_shapes.json')
occ_new = load(OCC_NEW)
occ_old = load(f'{BINS}/occ/all_shapes.json')

ids = [s for s in sdf if s in pc and s in occ_new]
N = len(ids)

def pcts(table):
    e = np.array([table[s]['error'] for s in ids])
    o = e.argsort(); r = np.empty(N); r[o] = np.arange(N)
    return {ids[i]: 100*r[i]/(N-1) for i in range(N)}

P = {'sdf': pcts(sdf), 'pc': pcts(pc), 'occ': pcts(occ_new)}
P_occ_old = pcts(occ_old)
err = {'sdf': np.array([sdf[s]['error'] for s in ids]),
       'pc':  np.array([pc[s]['error'] for s in ids]),
       'occ': np.array([occ_new[s]['error'] for s in ids])}
occ_frac = np.array([sdf[s]['occ_frac'] for s in ids])

print('=== occ model = wbce15 (occ_pos_weight=15); sdf/pc unchanged ===\n')
print('Cross-rep ERROR rank correlation (Spearman):')
print(f"  SDF<->PC  {spearmanr(err['sdf'],err['pc']).statistic:+.3f}")
print(f"  SDF<->OCC {spearmanr(err['sdf'],err['occ']).statistic:+.3f}  (old occ: was +0.47)")
print(f"  OCC<->PC  {spearmanr(err['occ'],err['pc']).statistic:+.3f}  (old occ: was +0.23)")
print('\nError vs occ_frac (bulkiness axis):')
for r in ['sdf','pc','occ']:
    print(f"  {r.upper():4} {spearmanr(err[r],occ_frac).statistic:+.3f}")

def show(title, a, b, n=6):
    """shapes where a fails (pct>85) and b succeeds (pct<30)."""
    sel = [s for s in ids if P[a][s] > 85 and P[b][s] < 30]
    sel.sort(key=lambda s: P[a][s] - P[b][s], reverse=True)
    print(f'\n{title}   (n={len(sel)})')
    print(f"  {'shape':12}{'sdfP':>5}{'pcP':>5}{'occP':>5}{'occ_frac':>9}{'ncomp':>6}{'thin':>5}")
    for s in sel[:n]:
        d = sdf[s]
        print(f"  {s[:12]:12}{P['sdf'][s]:5.0f}{P['pc'][s]:5.0f}{P['occ'][s]:5.0f}"
              f"{d['occ_frac']:9.3f}{d['n_components']:6d}{d['thinness']:5.2f}")
    return set(s[:12] for s in sel)

print('\n' + '='*70)
print('PER-PAIR COMPLEMENTARY EXAMPLES (one fails pct>85, other succeeds pct<30)')
print('='*70)
occ_fail_pc_ok_new = show('occ FAILS / PC fine', 'occ', 'pc')
show('PC FAILS / occ fine', 'pc', 'occ')
show('occ FAILS / SDF fine', 'occ', 'sdf')
show('SDF FAILS / occ fine', 'sdf', 'occ')
show('SDF FAILS / PC fine', 'sdf', 'pc')
show('PC FAILS / SDF fine', 'pc', 'sdf')

# What changed for occ<->PC vs old occ
print('\n' + '='*70)
print('WHAT CHANGED: occ-FAILS/PC-fine, old(plain) vs new(wbce15)')
print('='*70)
old_sel = set(s for s in ids if P_occ_old[s] > 85 and P['pc'][s] < 30)
new_sel = set(s for s in ids if P['occ'][s] > 85 and P['pc'][s] < 30)
dropped = old_sel - new_sel
print(f'old count={len(old_sel)}  new count={len(new_sel)}')
print(f'no-longer occ-fail (occ improved enough to leave the set): {len(dropped)}')
for s in sorted(dropped, key=lambda s: P_occ_old[s], reverse=True)[:8]:
    print(f"  {s[:12]:12} occP: {P_occ_old[s]:3.0f}(old)->{P['occ'][s]:3.0f}(new)  "
          f"IoU {1-occ_old[s]['error']:.2f}->{1-occ_new[s]['error']:.2f}  occ_frac={sdf[s]['occ_frac']:.3f}")
