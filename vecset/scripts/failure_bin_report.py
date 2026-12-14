"""Cross-rep failure analysis from failure_bin_analysis.py outputs.

Reads {root}/{sdf,pc,occ}/all_shapes.json and reports, per rep:
  - error distribution + decile thresholds
  - Spearman correlation of each GT descriptor with error
  - worst-decile vs best-decile mean descriptor contrast (with effect size)
And across reps:
  - how much the worst-decile shape sets overlap (are the same shapes hard
    for everyone, or rep-specific?)

Writes a markdown report to {root}/ANALYSIS.md and prints it.
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path('output/ae/analysis/failure_bins')
REPS = ['sdf', 'pc', 'occ']
DESCS = ['bbox_diag', 'thinness', 'aspect_midmax', 'pca_s1', 'pca_s2',
         'occ_frac', 'surf_to_vol', 'n_components']
DESC_MEAN = {  # human-readable direction notes
    'bbox_diag': 'overall size',
    'thinness': 'min/max extent (1=cube-like, low=flat/elongated)',
    'aspect_midmax': 'mid/max extent (low=plank-like)',
    'pca_s1': '2nd PCA singular val (low=planar)',
    'pca_s2': '3rd PCA singular val (low=flat sheet)',
    'occ_frac': 'solid volume fraction (low=thin/openwork)',
    'surf_to_vol': 'boundary/occupied voxels (high=thin shell)',
    'n_components': 'separated parts at 64^3 (high=thin/fragmented)',
}


def load(rep):
    p = ROOT / rep / 'all_shapes.json'
    if not p.exists():
        return None
    return json.load(open(p))


def fmt(x, n=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return 'inf' if (isinstance(x, float) and x == float('inf')) else 'nan'
    return f'{x:.{n}f}'


def main():
    lines = []
    P = lines.append
    P('# Single-rep failure-mode analysis (ShapeNet chairs, val/"test" split)\n')
    P('Per-shape reconstruction error on 413 val shapes, binned into deciles '
      '(bin00 = worst 10%). Error = Chamfer-L2sq×10³ for SDF/PC, (1−IoU) for occ.\n')

    rep_data = {}
    worst_sets = {}
    for rep in REPS:
        recs = load(rep)
        if recs is None:
            P(f'## {rep.upper()}: (not finished yet)\n'); continue
        rep_data[rep] = recs
        errs = np.array([r['error'] for r in recs], float)
        finite = errs[np.isfinite(errs)]
        n = len(recs)
        n_inf = int((~np.isfinite(errs)).sum())
        # deciles
        recs_sorted = sorted(recs, key=lambda r: r['error'], reverse=True)
        worst = recs_sorted[:n // 10]
        best = recs_sorted[-(n // 10):]
        worst_sets[rep] = set(r['shape_id'] for r in worst)

        P(f'## {rep.upper()}  (n={n})\n')
        unit = 'CD×10³' if rep != 'occ' else '1−IoU'
        P(f'- error ({unit}): mean **{fmt(finite.mean())}**, '
          f'median {fmt(np.median(finite))}, p90 {fmt(np.percentile(finite,90))}, '
          f'max {fmt(finite.max())}'
          + (f', failed-MC(no surface)={n_inf}' if n_inf else '') + '\n')
        # worst vs best descriptor contrast
        P('| descriptor | worst-10% mean | best-10% mean | ratio W/B | '
          'Spearman ρ(err) |')
        P('|---|---|---|---|---|')
        for d in DESCS:
            wv = np.array([r[d] for r in worst], float)
            bv = np.array([r[d] for r in best], float)
            allv = np.array([r[d] for r in recs], float)
            mask = np.isfinite(errs) & np.isfinite(allv)
            rho = spearmanr(allv[mask], errs[mask]).statistic if mask.sum() > 5 else float('nan')
            wm, bm = np.nanmean(wv), np.nanmean(bv)
            ratio = wm / bm if abs(bm) > 1e-9 else float('nan')
            P(f'| {d} ({DESC_MEAN[d]}) | {fmt(wm,4)} | {fmt(bm,4)} | '
              f'{fmt(ratio,2)} | {fmt(rho,2)} |')
        P('')
        # name a few worst exemplars
        ex = ', '.join(r['shape_id'][:8] for r in worst[:6])
        P(f'- worst exemplars: {ex}\n')

    # cross-rep overlap of worst deciles
    if len(worst_sets) >= 2:
        P('## Cross-rep overlap of worst-decile shapes\n')
        P('Jaccard overlap of the worst-10% shape sets (are failures shared?):\n')
        P('| | ' + ' | '.join(worst_sets) + ' |')
        P('|---|' + '---|' * len(worst_sets))
        for a in worst_sets:
            row = [a]
            for b in worst_sets:
                inter = len(worst_sets[a] & worst_sets[b])
                union = len(worst_sets[a] | worst_sets[b])
                row.append(fmt(inter / union, 2) if union else 'nan')
            P('| ' + ' | '.join(row) + ' |')
        P('')
        common = set.intersection(*worst_sets.values())
        P(f'- shapes in ALL three worst-deciles: {len(common)} '
          f'({sorted(s[:8] for s in common)})\n')

    out = ROOT / 'ANALYSIS.md'
    out.write_text('\n'.join(lines))
    print('\n'.join(lines))
    print(f'\nWrote {out}')


if __name__ == '__main__':
    main()
