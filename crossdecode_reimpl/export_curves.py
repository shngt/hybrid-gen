"""Export training curves to notes/curves/<run>.json for the research-story page.

Schema: {"run", "phase", "label", "epoch": [...], "metrics": {name: [...]}}. Source: output/<run>/log.txt
(one JSON dict per line; duplicate epochs from resumes keep the last line). The epoch axis is the
epochs where validation was logged (every 5 epochs), downsampled to <= 200 points; every metric is
read at those same epochs (null where not logged). Values rounded to 4 significant figures.
  python crossdecode_reimpl/export_curves.py          # from the repo root
"""
import json, os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(REPO, 'crossdecode_reimpl/output')
DEST = os.path.join(REPO, 'notes/curves')
# metric name in the JSON -> key in log.txt
METRICS = {'near_iou': 'val_near_iou', 'vol_iou': 'val_vol_iou', 'val_loss': 'val_loss', 'loss_vol': 'val_loss_vol',
           'loss_near': 'val_loss_near', 'loss_near_p99': 'val_loss_near_p99', 'pred_neg_frac': 'val_pred_neg_frac',
           'loss_pc': 'val_loss_pc', 'train_loss': 'train_loss'}
MAXPTS = 200


def runs():
    R = []
    for opt, on in (('adamw', 'AdamW'), ('muon', 'Muon')):
        for s in range(3):
            R += [(f'sdf_{opt}_s{s}', 3, f'SDF-only, {on}, seed {s}'),
                  (f'joint_nvf_{opt}_s{s}', 3, f'Joint SDF + point head, {on}, seed {s}')]
    R += [(f'joint_nvf_muon_pcw10_s{s}', 3, f'Joint, point-head weight 10, Muon, seed {s}') for s in range(3)]
    R += [(f'sdf_nvfq_adamw_nvfw{w}_s{s}', 3, f'Matched-query control (SDF on NVF points, weight {w}), AdamW, seed {s}')
          for w in (1, 10) for s in range(3)]
    R += [('shp_v2_sdf1', 2, 'SDF-only (Vista)'), ('joint_nvf_v1', 2, 'Joint SDF + point head on NVF queries (Vista)')]
    return R


def sig4(x):
    return None if x is None or not np.isfinite(x) else float(f'{x:.4g}')


def export(run, phase, label):
    by_ep = {}
    for line in open(os.path.join(OUTD, run, 'log.txt')):
        if line.strip().startswith('{'):
            d = json.loads(line); by_ep[d['epoch']] = d          # last line per epoch wins
    eps = sorted(e for e, d in by_ep.items() if 'val_loss' in d)
    if len(eps) > MAXPTS:
        eps = [eps[i] for i in sorted(set(np.linspace(0, len(eps) - 1, MAXPTS).round().astype(int)))]
    metrics = {}
    for name, key in METRICS.items():
        vals = [sig4(by_ep[e].get(key)) for e in eps]
        if any(v is not None for v in vals):
            metrics[name] = vals
    out = dict(run=run, phase=phase, label=label, epoch=eps, metrics=metrics)
    json.dump(out, open(os.path.join(DEST, run + '.json'), 'w'), separators=(',', ':'))
    return len(eps), eps[-1], list(metrics)


if __name__ == '__main__':
    os.makedirs(DEST, exist_ok=True)
    for run, phase, label in runs():
        if not os.path.exists(os.path.join(OUTD, run, 'log.txt')):
            print(f'MISSING {run}'); continue
        n, last, ms = export(run, phase, label)
        print(f'{run:28s} phase {phase}  {n:3d} pts  last ep {last:4d}  {",".join(ms)}')
