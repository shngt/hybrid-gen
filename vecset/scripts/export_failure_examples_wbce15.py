"""Shareable export of complementary-failure examples, occ = wbce15 (occ_pos_weight=15).

Same idea as export_failure_examples.py but occ reconstructions + metrics come
from the weighted-BCE re-binning (failure_bins_wbce15/), the example sets are
refreshed from the wbce15 complementary analysis, and a dedicated
`occ_rescued_by_wbce15/` group shows chairs the calibration fix pulled out of
occ's worst decile (metrics carry both old/plain and new/wbce15 occ IoU).
"""

import csv, json, shutil, tarfile
from pathlib import Path
import numpy as np

BINS = Path('output/ae/analysis/failure_bins')          # sdf, pc
OCC_BINS = Path('output/ae/analysis/failure_bins_wbce15')  # occ (wbce15)
OUT = Path('output/ae/analysis/failure_examples_export_wbce15')
RECON = {'sdf': 'recon_mesh.obj', 'pc': 'recon_pc.ply', 'occ': 'recon_mesh.obj'}

GROUPS = {
    'occ_vs_pc/thin__occ-fail_pc-fine':       ['66a36dfe1c', '2c67f62020', '8ac2d831eb'],
    'occ_vs_pc/bulky__pc-fail_occ-fine':      ['94464e51e6', '3cff2db42b', '288837a47f', '3df44d3026', '5158aa43b7'],
    'sdf_vs_occ/thin__occ-fail_sdf-fine':     ['2c67f62020', '66a36dfe1c', '774b94fd95', '4a89aad97f', '978ab0578d'],
    'sdf_vs_occ/large__sdf-fail_occ-fine':    ['69e35c579a'],
    'sdf_vs_pc/fragmented__sdf-fail_pc-fine': ['541746ddb4', '67e6503e7a', '8b54af871a', '6b95ac6189'],
    'sdf_vs_pc/bulky__pc-fail_sdf-fine':      ['103b75dfd1'],
    'shared__sdf_and_occ_fail':               ['695a02a5', '2d204f50f3'],
    'occ_rescued_by_wbce15':                  ['44c25bfcff', '7ad1348268', '5a60c649a2', '2874134048'],
}
REASON = {
    'occ_vs_pc/thin__occ-fail_pc-fine':       'thin/low-volume: occ still fails even with wbce15; PC fine',
    'occ_vs_pc/bulky__pc-fail_occ-fine':      'bulky/solid: PC point budget starves; occ trivial',
    'sdf_vs_occ/thin__occ-fail_sdf-fine':     'thin: occ fails (wbce15), SDF continuous field resolves it',
    'sdf_vs_occ/large__sdf-fail_occ-fine':    'large/bulky/smooth: SDF MC blow-up; occ solid grid trivial',
    'sdf_vs_pc/fragmented__sdf-fail_pc-fine': 'many thin separated parts: SDF MC topology failure; PC immune',
    'sdf_vs_pc/bulky__pc-fail_sdf-fine':      'bulky: PC starves; SDF only middling (asymmetric pair)',
    'shared__sdf_and_occ_fail':               'fragmented-thin: hard for BOTH SDF and occ',
    'occ_rescued_by_wbce15':                  'thin chairs wbce15 lifted out of occ worst decile (IoU ~0.2 -> ~0.4)',
}

sdf = {r['shape_id']: r for r in json.load(open(BINS / 'sdf/all_shapes.json'))}
pc  = {r['shape_id']: r for r in json.load(open(BINS / 'pc/all_shapes.json'))}
occ = {r['shape_id']: r for r in json.load(open(OCC_BINS / 'occ/all_shapes.json'))}
occ_old = {r['shape_id']: r for r in json.load(open(BINS / 'occ/all_shapes.json'))}
data = {'sdf': sdf, 'pc': pc, 'occ': occ}

ids_all = list(sdf)
N = len(ids_all)
pct = {}
for rep, tbl in data.items():
    e = np.array([tbl[s]['error'] for s in ids_all]); o = e.argsort(); r = np.empty(N); r[o] = np.arange(N)
    pct[rep] = {ids_all[i]: 100*r[i]/(N-1) for i in range(N)}

def resolve(pre):
    m = [s for s in ids_all if s.startswith(pre)]
    assert len(m) == 1, (pre, m); return m[0]

def find(rep, sid):
    base = OCC_BINS if rep == 'occ' else BINS
    h = list((base / rep).glob(f'bin*/{sid}/{RECON[rep]}'))
    return h[0] if h else None

def find_gt(sid):
    h = list(BINS.glob(f'*/bin*/{sid}/gt.ply'))
    return h[0] if h else None

if OUT.exists(): shutil.rmtree(OUT)
OUT.mkdir(parents=True)

rows = []
for group, prefixes in GROUPS.items():
    for pre in prefixes:
        sid = resolve(pre)
        dst = OUT / 'examples' / group / sid; dst.mkdir(parents=True, exist_ok=True)
        gt = find_gt(sid)
        if gt: shutil.copy(gt, dst / 'gt.ply')
        for rep in ('sdf', 'pc', 'occ'):
            f = find(rep, sid)
            if f: shutil.copy(f, dst / f'{rep}_{f.name}')
        d = sdf[sid]
        metrics = {
            'shape_id': sid, 'group': group, 'why': REASON[group],
            'occ_model': 'wbce15 (occ_pos_weight=15)',
            'per_rep': {rep: {
                'error': round(data[rep][sid]['error'], 4),
                'error_unit': '1-IoU' if rep == 'occ' else 'CD_L2sq_x1e3',
                'percentile': round(pct[rep][sid], 1), 'decile_bin': data[rep][sid]['bin'],
            } for rep in ('sdf', 'pc', 'occ')},
            'occ_IoU_plain_vs_wbce15': [round(1 - occ_old[sid]['error'], 3), round(1 - occ[sid]['error'], 3)],
            'gt_descriptors': {k: d[k] for k in
                               ['bbox_diag', 'thinness', 'occ_frac', 'surf_to_vol', 'n_components']},
        }
        json.dump(metrics, open(dst / 'metrics.json', 'w'), indent=2)
        rows.append({'group': group, 'shape_id': sid,
                     'sdf_pct': round(pct['sdf'][sid]), 'pc_pct': round(pct['pc'][sid]),
                     'occ_pct': round(pct['occ'][sid]),
                     'occ_IoU_plain': round(1 - occ_old[sid]['error'], 3),
                     'occ_IoU_wbce15': round(1 - occ[sid]['error'], 3),
                     'occ_frac': round(d['occ_frac'], 4), 'n_components': d['n_components'],
                     'thinness': round(d['thinness'], 3), 'why': REASON[group]})

shutil.copy(BINS / 'ANALYSIS.md', OUT / 'ANALYSIS.md')
with open(OUT / 'summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

(OUT / 'README.md').write_text(
    "# Complementary failure examples (occ = wbce15, occ_pos_weight=15)\n\n"
    "occ reconstructions/metrics from the weighted-BCE model; sdf/pc unchanged.\n"
    "Each shape folder: gt.ply, sdf_recon_mesh.obj, pc_recon_pc.ply, occ_recon_mesh.obj,\n"
    "metrics.json (per-rep error+percentile[100=worst]+decile, plain-vs-wbce15 occ IoU, GT descriptors).\n"
    "summary.csv = flat table. ANALYSIS.md = full writeup incl. the wbce15 re-binning.\n\n"
    "Groups: <pair>/<direction>/<shape_id>; `occ_rescued_by_wbce15/` = thin chairs the\n"
    "calibration fix pulled out of occ's worst decile (IoU ~0.2 -> ~0.4).\n")

tar = OUT.with_suffix('.tar.gz')
with tarfile.open(tar, 'w:gz') as t: t.add(OUT, arcname=OUT.name)
print(f'{len(rows)} entries ({len({r["shape_id"] for r in rows})} unique) across {len(GROUPS)} groups')
print(f'tar: {tar} ({tar.stat().st_size/1e6:.1f} MB)')
