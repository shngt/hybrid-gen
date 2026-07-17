"""Bundle the cited complementary-failure example shapes into a shareable export.

For each example shape we collect, side by side, the GT cloud and ALL three reps'
reconstructions (so you can see how SDF / PC / occ each did on the same shape),
plus a metrics.json with each rep's error, percentile rank, decile bin, and the GT
descriptors. Includes the full ANALYSIS.md and a flat summary.csv, then tars it.

Run:  python scripts/export_failure_examples.py
"""

import csv
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np

BINS = Path('output/ae/analysis/failure_bins')
OUT = Path('output/ae/analysis/failure_examples_export')
REPS = ['sdf', 'pc', 'occ']
RECON = {'sdf': 'recon_mesh.obj', 'pc': 'recon_pc.ply', 'occ': 'recon_mesh.obj'}

# Curated example sets cited in ANALYSIS.md, keyed by id PREFIX (resolved below).
GROUPS = {
    'occ_vs_pc/thin__occ-fail_pc-fine':       ['66a36dfe1c', '8ac2d831eb'],
    'occ_vs_pc/bulky__pc-fail_occ-fine':      ['94464e51e6', '288837a47f'],
    'sdf_vs_occ/thin__occ-fail_sdf-fine':     ['8ac2d831eb', '4a89aad97f', '66a36dfe1c'],
    'sdf_vs_occ/large__sdf-fail_occ-fine':    ['69e35c579a', '7212bdfab3'],
    'sdf_vs_pc/fragmented__sdf-fail_pc-fine': ['541746ddb4', '67e6503e7a', '8b54af871a'],
    'sdf_vs_pc/bulky__pc-fail_sdf-fine':      ['103b75dfd1'],
    'shared__sdf_and_occ_fail':               ['695a02a5', '2d204f50f3'],
}
REASON = {
    'occ_vs_pc/thin__occ-fail_pc-fine':       'thin/low-volume: occ voxel grid cannot resolve; PC samples it fine',
    'occ_vs_pc/bulky__pc-fail_occ-fine':      'bulky/solid: PC 8192-pt budget starves; occ has easy interior voxels',
    'sdf_vs_occ/thin__occ-fail_sdf-fine':     'thin (esp. smooth): occ quantizes away; SDF continuous MLP resolves it',
    'sdf_vs_occ/large__sdf-fail_occ-fine':    'large/bulky/smooth: SDF marching-cubes blow-up; occ solid grid trivial',
    'sdf_vs_pc/fragmented__sdf-fail_pc-fine': 'many thin separated parts: SDF MC topology failure; PC immune',
    'sdf_vs_pc/bulky__pc-fail_sdf-fine':      'bulky: PC starves; SDF only middling (asymmetric — weakest complement)',
    'shared__sdf_and_occ_fail':               'fragmented-thin: hard for BOTH SDF and occ (shared failure)',
}

# ── Load per-rep tables, compute percentile rank within each rep ─────────────
data = {}
for rep in REPS:
    recs = json.load(open(BINS / rep / 'all_shapes.json'))
    data[rep] = {r['shape_id']: r for r in recs}

ids_all = list(data['sdf'])
N = len(ids_all)
pct = {}
for rep in REPS:
    errs = np.array([data[rep][s]['error'] for s in ids_all])
    order = errs.argsort()
    rank = np.empty(N)
    rank[order] = np.arange(N)
    pct[rep] = {ids_all[i]: 100.0 * rank[i] / (N - 1) for i in range(N)}


def resolve(prefix):
    matches = [s for s in ids_all if s.startswith(prefix)]
    if len(matches) != 1:
        raise SystemExit(f'prefix {prefix!r} -> {len(matches)} matches: {matches}')
    return matches[0]


def find_recon(rep, sid):
    hits = list((BINS / rep).glob(f'bin*/{sid}/{RECON[rep]}'))
    return hits[0] if hits else None


def find_gt(sid):
    hits = list(BINS.glob(f'*/bin*/{sid}/gt.ply'))
    return hits[0] if hits else None


# ── Build export tree ───────────────────────────────────────────────────────
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

summary_rows = []
for group, prefixes in GROUPS.items():
    for prefix in prefixes:
        sid = resolve(prefix)
        dst = OUT / 'examples' / group / sid
        dst.mkdir(parents=True, exist_ok=True)

        gt = find_gt(sid)
        if gt:
            shutil.copy(gt, dst / 'gt.ply')
        for rep in REPS:
            r = find_recon(rep, sid)
            if r:
                shutil.copy(r, dst / f'{rep}_{r.name}')

        d = data['sdf'][sid]   # descriptors are rep-independent
        metrics = {
            'shape_id': sid,
            'group': group,
            'why': REASON[group],
            'per_rep': {rep: {
                'error': round(data[rep][sid]['error'], 4),
                'error_unit': '1-IoU' if rep == 'occ' else 'CD_L2sq_x1e3',
                'percentile': round(pct[rep][sid], 1),   # 100 = worst
                'decile_bin': data[rep][sid]['bin'],
            } for rep in REPS},
            'gt_descriptors': {k: d[k] for k in
                               ['bbox_diag', 'thinness', 'aspect_midmax', 'occ_frac',
                                'surf_to_vol', 'n_components', 'ext_x', 'ext_y', 'ext_z']},
        }
        json.dump(metrics, open(dst / 'metrics.json', 'w'), indent=2)

        summary_rows.append({
            'group': group, 'shape_id': sid,
            'sdf_err': round(data['sdf'][sid]['error'], 3), 'sdf_pct': round(pct['sdf'][sid]),
            'pc_err': round(data['pc'][sid]['error'], 3),  'pc_pct': round(pct['pc'][sid]),
            'occ_err': round(data['occ'][sid]['error'], 3), 'occ_pct': round(pct['occ'][sid]),
            'occ_frac': round(d['occ_frac'], 4), 'n_components': d['n_components'],
            'thinness': round(d['thinness'], 3), 'bbox_diag': round(d['bbox_diag'], 3),
            'why': REASON[group],
        })

# ── Top-level docs ──────────────────────────────────────────────────────────
shutil.copy(BINS / 'ANALYSIS.md', OUT / 'ANALYSIS.md')

with open(OUT / 'summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
    w.writeheader()
    w.writerows(summary_rows)

readme = """# Complementary failure-mode examples (ShapeNet chairs, val split)

Curated shapes where one single-rep model fails and another succeeds, illustrating
each pair's failure axis. See `ANALYSIS.md` for the full analysis and correlations.

## Layout
examples/<pair>/<failure-direction>/<shape_id>/
    gt.ply                 GT surface point cloud (shared reference)
    sdf_recon_mesh.obj     SDF-only reconstruction (marching cubes, 256^3)
    pc_recon_pc.ply        PC-only reconstruction (8192 points)
    occ_recon_mesh.obj     Occ-only reconstruction (marching cubes on 64^3 grid)
    metrics.json           per-rep error + percentile (100=worst) + decile + GT descriptors

summary.csv  — all example shapes in one flat table with the key numbers.
ANALYSIS.md  — full cross-rep correlations, per-rep failure drivers, example tables.

## Reading the numbers
- Percentile: rank within that rep over 413 val shapes; 100 = worst, 0 = best.
- Error: CD-L2sq x1e3 for sdf/pc (lower=better); 1-IoU for occ (lower=better).
- occ_frac = solid-volume fraction (low=thin); n_components = separated parts at 64^3.
"""
(OUT / 'README.md').write_text(readme)

# ── Tar it ──────────────────────────────────────────────────────────────────
tar_path = OUT.with_suffix('.tar.gz')
with tarfile.open(tar_path, 'w:gz') as tar:
    tar.add(OUT, arcname=OUT.name)

n_shapes = len({r['shape_id'] for r in summary_rows})
print(f'Exported {len(summary_rows)} example entries ({n_shapes} unique shapes) '
      f'across {len(GROUPS)} groups')
print(f'Tree : {OUT}')
print(f'Tar  : {tar_path}  ({tar_path.stat().st_size/1e6:.1f} MB)')
