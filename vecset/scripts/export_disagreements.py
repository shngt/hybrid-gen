"""Label-free export isolating shapes where ONE rep does very well and ANOTHER fails.

Criterion (per ordered pair, "A fails / B excellent"): A's per-shape error is in
the WORST quartile of rep A (percentile >= BAD) while B's is in the BEST quartile
of rep B (percentile <= GOOD). Folders are named only by this factual percentile
ordering — no interpretive labels ("thin"/"bulky"). Each shape folder has GT + all
three reconstructions + raw metrics. A summary.csv lists ALL 413 shapes (sorted by
max pairwise gap) for context so you can pick your own threshold.

occ = wbce15 (occ_pos_weight=15); sdf/pc unchanged.
"""

import csv, json, shutil, tarfile, itertools
from pathlib import Path
import numpy as np

BAD, GOOD = 75, 25   # fails = worst quartile; excellent = best quartile
BINS = Path('output/ae/analysis/failure_bins')
OCC_BINS = Path('output/ae/analysis/failure_bins_wbce15')
OUT = Path('output/ae/analysis/disagreements_export')
RECON = {'sdf': 'recon_mesh.obj', 'pc': 'recon_pc.ply', 'occ': 'recon_mesh.obj'}
REPS = ['sdf', 'pc', 'occ']

sdf = {r['shape_id']: r for r in json.load(open(BINS / 'sdf/all_shapes.json'))}
pc  = {r['shape_id']: r for r in json.load(open(BINS / 'pc/all_shapes.json'))}
occ = {r['shape_id']: r for r in json.load(open(OCC_BINS / 'occ/all_shapes.json'))}
data = {'sdf': sdf, 'pc': pc, 'occ': occ}

ids = [s for s in sdf if s in pc and s in occ]
N = len(ids)
pct = {}
for rep, t in data.items():
    e = np.array([t[s]['error'] for s in ids]); o = e.argsort(); rk = np.empty(N); rk[o] = np.arange(N)
    pct[rep] = {ids[i]: 100*rk[i]/(N-1) for i in range(N)}

def find(rep, sid):
    base = OCC_BINS if rep == 'occ' else BINS
    h = list((base / rep).glob(f'bin*/{sid}/{RECON[rep]}'))
    return h[0] if h else None
def find_gt(sid):
    h = list(BINS.glob(f'*/bin*/{sid}/gt.ply'))
    return h[0] if h else None

def write_shape(dst, s):
    dst.mkdir(parents=True, exist_ok=True)
    gt = find_gt(s)
    if gt: shutil.copy(gt, dst / 'gt.ply')
    for rep in REPS:
        f = find(rep, s)
        if f: shutil.copy(f, dst / f'{rep}_{f.name}')
    d = sdf[s]
    json.dump({
        'shape_id': s,
        'occ_model': 'wbce15 (occ_pos_weight=15)',
        'per_rep': {rep: {
            'error': round(data[rep][s]['error'], 4),
            'error_unit': '1-IoU' if rep == 'occ' else 'CD_L2sq_x1e3',
            'percentile': round(pct[rep][s], 1),   # 100 = worst within that rep
        } for rep in REPS},
        'gt_descriptors': {k: d[k] for k in
                           ['bbox_diag', 'thinness', 'occ_frac', 'surf_to_vol', 'n_components',
                            'ext_x', 'ext_y', 'ext_z']},
    }, open(dst / 'metrics.json', 'w'), indent=2)

if OUT.exists(): shutil.rmtree(OUT)
OUT.mkdir(parents=True)

# ── directional strong-contrast folders ─────────────────────────────────────
counts = {}
exported = set()
for a, b in itertools.permutations(REPS, 2):       # a fails, b excellent
    sel = sorted([s for s in ids if pct[a][s] >= BAD and pct[b][s] <= GOOD],
                 key=lambda s: pct[a][s] - pct[b][s], reverse=True)
    counts[f'{a}_fails__{b}_excellent'] = len(sel)
    for s in sel:
        write_shape(OUT / 'contrasts' / f'{a}_fails__{b}_excellent' / s, s)
        exported.add(s)

# ── summary.csv: ALL 413 shapes for context (sorted by max pairwise gap) ─────
PAIRS = list(itertools.combinations(REPS, 2))
def maxgap(s): return max(abs(pct[a][s] - pct[b][s]) for a, b in PAIRS)
with open(OUT / 'summary.csv', 'w', newline='') as f:
    cols = ['shape_id', 'max_gap', 'sdf_pct', 'pc_pct', 'occ_pct',
            'sdf_err_CDx1e3', 'pc_err_CDx1e3', 'occ_err_1-IoU',
            'occ_frac', 'thinness', 'n_components', 'bbox_diag', 'strong_contrast']
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for s in sorted(ids, key=maxgap, reverse=True):
        d = sdf[s]
        w.writerow({'shape_id': s, 'max_gap': round(maxgap(s), 1),
                    'sdf_pct': round(pct['sdf'][s]), 'pc_pct': round(pct['pc'][s]), 'occ_pct': round(pct['occ'][s]),
                    'sdf_err_CDx1e3': round(sdf[s]['error'], 3), 'pc_err_CDx1e3': round(pc[s]['error'], 3),
                    'occ_err_1-IoU': round(occ[s]['error'], 3),
                    'occ_frac': round(d['occ_frac'], 4), 'thinness': round(d['thinness'], 3),
                    'n_components': d['n_components'], 'bbox_diag': round(d['bbox_diag'], 3),
                    'strong_contrast': int(s in exported)})

(OUT / 'README.md').write_text(
    f"# Decoder strong-contrast shapes (one rep excellent, another fails) — label-free\n\n"
    f"occ = wbce15 (occ_pos_weight=15); sdf/pc unchanged. {len(exported)} unique shapes.\n"
    f"Criterion per direction: failing rep in WORST quartile (percentile >= {BAD}),\n"
    f"excellent rep in BEST quartile (percentile <= {GOOD}). Percentile is rank within\n"
    f"that rep over 413 shapes (100 = worst). No interpretive labels — numbers only.\n\n"
    "contrasts/<A_fails__B_excellent>/<shape_id>/:\n"
    "    gt.ply, sdf_recon_mesh.obj, pc_recon_pc.ply, occ_recon_mesh.obj, metrics.json\n"
    "    error: CDx1e3 (sdf/pc, lower=better); 1-IoU (occ, lower=better).\n\n"
    "Counts per direction:\n" +
    '\n'.join(f"    {k}: {v}" for k, v in counts.items() if v) + "\n\n"
    "summary.csv: ALL 413 shapes sorted by max pairwise percentile gap "
    "(strong_contrast=1 if exported) — pick your own threshold.\n")

tar = OUT.with_suffix('.tar.gz')
with tarfile.open(tar, 'w:gz') as t: t.add(OUT, arcname=OUT.name)
print(f'BAD>={BAD} & GOOD<={GOOD}: {len(exported)} unique shapes')
for k, v in counts.items():
    if v: print(f'  {k}: {v}')
print(f'tar: {tar} ({tar.stat().st_size/1e6:.0f} MB)')
