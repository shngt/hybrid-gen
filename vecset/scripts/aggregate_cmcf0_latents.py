"""Aggregate cmcf.0 latents from vecset/1499/ into train/val .pt for train_flow.py.

Usage:
    python scripts/aggregate_cmcf0_latents.py \
        --src 1499 \
        --out output/latents/cmcf0_1499 \
        --val_frac 0.05 \
        --seed 0
"""

import argparse
import glob
import os

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', default='1499')
    p.add_argument('--out', default='output/latents/cmcf0_1499')
    p.add_argument('--val_frac', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, '*.cmcf.0_latent.npy')))
    assert files, f"No cmcf.0 latents found in {args.src}"
    print(f"Found {len(files)} cmcf.0 latent files")

    arrs = []
    for f in files:
        a = np.load(f)
        if a.ndim == 2 and a.shape[0] == 1:
            a = a[0]
        arrs.append(a)
    latents = torch.from_numpy(np.stack(arrs, axis=0)).float()
    print(f"Stacked latents: {tuple(latents.shape)}  dtype={latents.dtype}")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(files))
    n_val = max(1, int(round(len(files) * args.val_frac)))
    val_idx = np.sort(perm[:n_val])
    train_idx = np.sort(perm[n_val:])

    train = {
        'latents': latents[train_idx],
        'paths': [files[i] for i in train_idx],
    }
    val = {
        'latents': latents[val_idx],
        'paths': [files[i] for i in val_idx],
    }

    os.makedirs(args.out, exist_ok=True)
    torch.save(train, os.path.join(args.out, 'train_latents.pt'))
    torch.save(val, os.path.join(args.out, 'val_latents.pt'))

    print(f"Train: {tuple(train['latents'].shape)} -> {args.out}/train_latents.pt")
    print(f"Val:   {tuple(val['latents'].shape)} -> {args.out}/val_latents.pt")
    mu = latents.mean(0)
    sd = latents.std(0)
    print(f"Latent stats - per-dim mean: {mu.mean():.4f} +/- {mu.std():.4f}, "
          f"per-dim std: {sd.mean():.4f} +/- {sd.std():.4f}")


if __name__ == '__main__':
    main()
