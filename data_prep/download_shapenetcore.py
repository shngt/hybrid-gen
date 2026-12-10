"""Download ShapeNetCore.v2 synset zips from the gated HF mirror (needs an accepted-terms token).

    export HF_TOKEN=$(cat ~/.secrets/hf_token)   # or huggingface-cli login
    python scripts/download_shapenetcore.py --synsets 02876657,02691156        # a few
    python scripts/download_shapenetcore.py --all                               # all 55 (~90 GB)
"""
import argparse, os, sys
from huggingface_hub import hf_hub_download, list_repo_files

ap = argparse.ArgumentParser()
ap.add_argument('--synsets', default='02876657,02691156')
ap.add_argument('--all', action='store_true')
ap.add_argument('--out', default='data/shapenetcore')
a = ap.parse_args()
files = [f for f in list_repo_files('ShapeNet/ShapeNetCore', repo_type='dataset') if f.endswith('.zip')]
want = files if a.all else [f'{s}.zip' for s in a.synsets.split(',')]
os.makedirs(a.out, exist_ok=True)
for f in want:
    p = hf_hub_download('ShapeNet/ShapeNetCore', f, repo_type='dataset', local_dir=a.out)
    print('ok', p, f'{os.path.getsize(p) / 1e9:.2f} GB', flush=True)
