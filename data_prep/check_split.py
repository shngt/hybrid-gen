"""Check a regenerated shapenet_v2_sdf against the exact Vista split (MIGRATION_horizon.md, split caveat).

Rebuilds the split exactly as crossdecode_reimpl/utils/objaverse.py does (sorted recursive glob,
Random(1234).shuffle, last 10% = val) and compares it, as synset/id sets, to split_{train,val}.txt.
Also reports leftover *.tmp.npz files and per-shard manifest errors. Exit code 0 only if all pass.

    python data_prep/check_split.py [--data $SCRATCH/rotsync/shapenet_v2_sdf]
"""
import argparse
import csv
import glob
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def ids(paths, root):
    return [os.path.relpath(p, root)[:-4] for p in paths]          # '<synset>/<id>'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(os.environ.get('SCRATCH', ''), 'rotsync/shapenet_v2_sdf'))
    a = ap.parse_args()
    ok = True

    tmp = glob.glob(os.path.join(a.data, '**', '*.tmp.npz'), recursive=True)
    print(f'leftover .tmp.npz files: {len(tmp)}')
    ok &= not tmp

    errs = []
    for m in sorted(glob.glob(os.path.join(a.data, 'manifest_shard*.csv'))):
        with open(m) as f:
            errs += [r for r in csv.DictReader(f) if r['status'] != 'ok']
    print(f'manifest rows with errors: {len(errs)}')
    for r in errs[:20]:
        print(f"  {r['synset']}/{r['id']}: {r['status']}")

    # exactly the loader's recipe (utils/objaverse.py)
    all_files = sorted(glob.glob(os.path.join(a.data, '**', '*.npz'), recursive=True))
    random.Random(1234).shuffle(all_files)
    n_val = max(1, int(0.1 * len(all_files)))
    got = {'train': ids(all_files[:-n_val], a.data), 'val': ids(all_files[-n_val:], a.data)}

    for split in ('train', 'val'):
        with open(os.path.join(HERE, f'split_{split}.txt')) as f:
            want = [line.strip() for line in f if line.strip()]
        g, w = set(got[split]), set(want)
        print(f'{split}: loader {len(g)} vs split file {len(w)} | missing {len(w - g)} | extra {len(g - w)}')
        for x in sorted(w - g)[:10]:
            print(f'  missing {x}')
        for x in sorted(g - w)[:10]:
            print(f'  extra   {x}')
        ok &= g == w

    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
