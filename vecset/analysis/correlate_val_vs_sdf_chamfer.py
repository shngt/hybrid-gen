"""Correlate training-time val stats with SDF Chamfer distance (marching cubes).

For each (run, epoch) pair that has both an eval_mesh_r256_val*.json and a
matching log.txt row, collects all val_* stats and the SDF Chamfer mean/median,
then reports Pearson and Spearman correlations at three levels:

  1. ALL pairs         — every (run, epoch) point in the dataset
  2. FINAL only        — only ep999 (or the last available epoch) per run
  3. WITHIN-RUN        — per-run Spearman r across epochs, then averaged

Usage:
    python analysis/correlate_val_vs_sdf_chamfer.py [--ae-dir output/ae] [--save-csv results.csv]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

# ── helpers ───────────────────────────────────────────────────────────────────

EXCLUDE_PATTERNS = [
    'backup', 'prebugfix', 'probe_bcons', 'bak', 'gradnorms',
    'diag_', 'intv_', 'sweeps', 'final_results', 'chairs_both_film',
    'chairs_occ_only', 'occ_only_latent',
    'vecset_',  # different architecture
]

def _exclude(run_dir: Path) -> bool:
    s = str(run_dir)
    return any(p in s for p in EXCLUDE_PATTERNS)


def _epoch_from_json(path: Path) -> int:
    """Extract epoch from eval json filename or the json content."""
    # e.g. eval_mesh_r256_val_ep600.json → 600
    m = re.search(r'_ep(\d+)\.json$', path.name)
    if m:
        return int(m.group(1))
    # No suffix → ep999 (final)
    with open(path) as f:
        d = json.load(f)
    ep = d.get('epoch')
    return int(ep) if ep is not None else 999


def _load_log(log_path: Path) -> dict:
    """Return dict mapping epoch → val_stats dict."""
    ep_map = {}
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ep = row.get('epoch')
            if ep is None:
                continue
            ep_map[int(ep)] = {k[4:]: v for k, v in row.items() if k.startswith('val_')}
    return ep_map


def collect(ae_dir: Path):
    """Return list of dicts, one per (run, epoch) pair."""
    records = []

    for eval_json in sorted(ae_dir.rglob('eval_mesh_r256_val*.json')):
        run_dir = eval_json.parent
        if _exclude(run_dir):
            continue
        # Skip nested backup dirs
        if any(p in EXCLUDE_PATTERNS for p in run_dir.parts):
            continue

        log_path = run_dir / 'log.txt'
        if not log_path.exists():
            continue

        try:
            with open(eval_json) as f:
                eval_data = json.load(f)
        except Exception:
            continue

        chamfer_mean   = eval_data.get('chamfer_mean')
        chamfer_median = eval_data.get('chamfer_median')
        n_skipped      = eval_data.get('n_skipped', 0)
        if chamfer_mean is None:
            continue

        epoch = _epoch_from_json(eval_json)

        ep_map = _load_log(log_path)
        if epoch not in ep_map:
            # Try ep999 alias for un-suffixed files
            alt = max(ep_map) if ep_map else None
            if alt is None or abs(alt - epoch) > 5:
                continue
            epoch = alt

        val = ep_map[epoch]

        rec = {
            'run':            run_dir.name,
            'epoch':          epoch,
            'chamfer_mean':   chamfer_mean,
            'chamfer_median': chamfer_median,
            'n_skipped':      n_skipped,
            **{f'val_{k}': v for k, v in val.items()},
        }
        records.append(rec)

    return records


# ── correlation helpers ───────────────────────────────────────────────────────

def _pearson(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float('nan'), float('nan')
    xm, ym = x[mask] - x[mask].mean(), y[mask] - y[mask].mean()
    denom = np.sqrt((xm**2).sum() * (ym**2).sum())
    if denom == 0:
        return float('nan'), float('nan')
    r = (xm * ym).sum() / denom
    n = mask.sum()
    # t-stat approx p-value
    t = r * np.sqrt((n - 2) / max(1 - r**2, 1e-12))
    from scipy.stats import t as tdist
    p = 2 * tdist.sf(abs(t), df=n - 2)
    return float(r), float(p)


def _spearman(x, y):
    from scipy.stats import spearmanr
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float('nan'), float('nan')
    r, p = spearmanr(x[mask], y[mask])
    return float(r), float(p)


def correlate_all(records, target='chamfer_mean'):
    """Compute correlations for all (run, epoch) pairs."""
    val_keys = sorted({k for r in records for k in r if k.startswith('val_')})
    y = np.array([r[target] for r in records], dtype=float)

    rows = []
    for k in val_keys:
        x = np.array([r.get(k, float('nan')) for r in records], dtype=float)
        n = int(np.isfinite(x).sum())
        pr, pp = _pearson(x, y)
        sr, sp = _spearman(x, y)
        rows.append({'stat': k, 'n': n, 'pearson_r': pr, 'pearson_p': pp,
                     'spearman_r': sr, 'spearman_p': sp})
    rows.sort(key=lambda r: abs(r['spearman_r'] if np.isfinite(r['spearman_r']) else 0),
              reverse=True)
    return rows


def correlate_final(records, target='chamfer_mean'):
    """Only use the last epoch per run."""
    by_run = {}
    for r in records:
        run = r['run']
        if run not in by_run or r['epoch'] > by_run[run]['epoch']:
            by_run[run] = r
    return correlate_all(list(by_run.values()), target=target)


def correlate_within(records, target='chamfer_mean'):
    """Per-run Spearman r across epochs, then report mean/median."""
    from scipy.stats import spearmanr

    by_run: dict[str, list] = {}
    for r in records:
        by_run.setdefault(r['run'], []).append(r)

    val_keys = sorted({k for r in records for k in r if k.startswith('val_')})
    per_stat: dict[str, list] = {k: [] for k in val_keys}

    for run, recs in by_run.items():
        if len(recs) < 3:
            continue
        recs_sorted = sorted(recs, key=lambda r: r['epoch'])
        y = np.array([r[target] for r in recs_sorted], dtype=float)
        for k in val_keys:
            x = np.array([r.get(k, float('nan')) for r in recs_sorted], dtype=float)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() < 3:
                continue
            r_val, _ = spearmanr(x[mask], y[mask])
            per_stat[k].append(float(r_val))

    rows = []
    for k in val_keys:
        vals = per_stat[k]
        if not vals:
            rows.append({'stat': k, 'n_runs': 0,
                         'mean_spearman_r': float('nan'),
                         'median_spearman_r': float('nan')})
        else:
            rows.append({'stat': k, 'n_runs': len(vals),
                         'mean_spearman_r': float(np.mean(vals)),
                         'median_spearman_r': float(np.median(vals))})
    rows.sort(key=lambda r: abs(r['mean_spearman_r']
                                if np.isfinite(r['mean_spearman_r']) else 0), reverse=True)
    return rows


# ── printing ──────────────────────────────────────────────────────────────────

def _sig(p):
    if not np.isfinite(p): return ''
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return ''


def print_table(rows, title, cols):
    print(f'\n{"="*70}')
    print(f'  {title}')
    print(f'{"="*70}')
    header = f'  {"stat":<30}' + ''.join(f'  {c:<12}' for c in cols)
    print(header)
    print('  ' + '-' * (len(header) - 2))
    for row in rows:
        line = f'  {row["stat"]:<30}'
        for c in cols:
            v = row.get(c, float('nan'))
            if isinstance(v, int):
                line += f'  {v:<12d}'
            elif np.isfinite(v):
                line += f'  {v:<+.4f}     '
            else:
                line += f'  {"nan":<12}'
        # Append significance for spearman_p if present
        sp = row.get('spearman_p', float('nan'))
        line += _sig(sp)
        print(line)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ae-dir',   default='output/ae')
    parser.add_argument('--save-csv', default=None)
    parser.add_argument('--target',   default='chamfer_mean',
                        choices=['chamfer_mean', 'chamfer_median'])
    args = parser.parse_args()

    ae_dir = Path(args.ae_dir)
    print(f'Collecting data from {ae_dir} ...')
    records = collect(ae_dir)
    print(f'Found {len(records)} (run, epoch) pairs from '
          f'{len(set(r["run"] for r in records))} runs.')

    if len(records) < 5:
        print('[ERROR] Not enough data to correlate.'); sys.exit(1)

    # Show dataset summary
    runs = sorted(set(r['run'] for r in records))
    print(f'\nRuns included ({len(runs)}):')
    for run in runs:
        eps = sorted(r['epoch'] for r in records if r['run'] == run)
        cds = [r[args.target] for r in records if r['run'] == run]
        print(f'  {run:<55}  epochs={eps}  cd={[round(c,2) for c in cds]}')

    target = args.target

    # ── Level 1: all pairs ────────────────────────────────────────────────────
    rows_all = correlate_all(records, target)
    print_table(rows_all,
                f'ALL pairs (n={len(records)}) — Spearman r vs {target}',
                ['n', 'spearman_r', 'spearman_p', 'pearson_r', 'pearson_p'])

    # ── Level 2: final epoch per run ─────────────────────────────────────────
    by_run = {}
    for r in records:
        if r['run'] not in by_run or r['epoch'] > by_run[r['run']]['epoch']:
            by_run[r['run']] = r
    final_records = list(by_run.values())
    rows_final = correlate_final(records, target)
    print_table(rows_final,
                f'FINAL epoch per run (n={len(final_records)}) — Spearman r vs {target}',
                ['n', 'spearman_r', 'spearman_p', 'pearson_r', 'pearson_p'])

    # ── Level 3: within-run across epochs ────────────────────────────────────
    rows_within = correlate_within(records, target)
    print_table(rows_within,
                f'WITHIN-RUN across epochs — mean Spearman r vs {target}',
                ['n_runs', 'mean_spearman_r', 'median_spearman_r'])

    # ── Summary: best proxy candidates ───────────────────────────────────────
    print(f'\n{"="*70}')
    print('  SUMMARY — top proxy candidates for SDF Chamfer')
    print(f'{"="*70}')
    print(f'  {"stat":<30}  all_ρ   final_ρ  within_ρ  coverage')

    # Build lookup
    all_map    = {r['stat']: r for r in rows_all}
    final_map  = {r['stat']: r for r in rows_final}
    within_map = {r['stat']: r for r in rows_within}

    val_keys = sorted(all_map.keys())
    summary = []
    for k in val_keys:
        a  = all_map[k].get('spearman_r', float('nan'))
        f  = final_map[k].get('spearman_r', float('nan'))
        w  = within_map[k].get('mean_spearman_r', float('nan'))
        n  = all_map[k].get('n', 0)
        n_total = len(records)
        summary.append((k, a, f, w, n, n_total))
    # Sort by mean of abs values across levels
    summary.sort(key=lambda x: np.nanmean([abs(v) for v in x[1:4]]), reverse=True)
    for k, a, f, w, n, n_total in summary:
        cov = f'{n}/{n_total}'
        print(f'  {k:<30}  {a:+.3f}   {f:+.3f}    {w:+.3f}     {cov}')

    # ── Optionally save CSV ───────────────────────────────────────────────────
    if args.save_csv:
        import csv
        fieldnames = sorted({k for r in records for k in r})
        with open(args.save_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in records:
                w.writerow({k: r.get(k, '') for k in fieldnames})
        print(f'\nCSV saved to {args.save_csv}')


if __name__ == '__main__':
    main()
