"""Sample latents from a trained rectified flow checkpoint and save.

Usage:
    python scripts/sample_latents.py \
        --flow_ckpt output/flow/cmcf0_1499_2k/checkpoint-best.pth \
        --n_samples 50 --n_steps 100 --seed 42 \
        --out output/flow/cmcf0_1499_2k/samples
"""

import argparse
import json
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from models.rectified_flow import RectifiedFlow


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--flow_ckpt', required=True)
    p.add_argument('--n_samples', type=int, default=50)
    p.add_argument('--n_steps', type=int, default=100)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--use_midpoint', action='store_true')
    p.add_argument('--out', required=True)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.flow_ckpt, map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(ckpt['cfg'])

    latent_dim = ckpt['model']['velocity_net.input_proj.weight'].shape[1] - int(cfg.flow.time_dim)
    print(f"Loaded flow ckpt: epoch={ckpt['epoch']}  latent_dim={latent_dim}")

    model = RectifiedFlow(
        latent_dim=latent_dim,
        hidden_dim=cfg.flow.hidden_dim,
        n_layers=cfg.flow.n_layers,
        time_dim=cfg.flow.time_dim,
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    print(f"Sampling {args.n_samples} latents, n_steps={args.n_steps}, "
          f"solver={'midpoint' if args.use_midpoint else 'euler'}, seed={args.seed}")
    with torch.no_grad():
        if args.use_midpoint:
            latents = model.sample_midpoint(args.n_samples, args.n_steps, device)
        else:
            latents = model.sample(args.n_samples, args.n_steps, device)
    latents = latents.cpu().float()
    print(f"Sampled latents: {tuple(latents.shape)}  "
          f"per-dim mean {latents.mean(0).mean():.4f}+/-{latents.mean(0).std():.4f}, "
          f"per-dim std {latents.std(0).mean():.4f}+/-{latents.std(0).std():.4f}")

    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, f'samples_{args.n_samples}.npy'), latents.numpy())
    torch.save({'latents': latents,
                'flow_ckpt': os.path.abspath(args.flow_ckpt),
                'flow_epoch': int(ckpt['epoch']),
                'n_steps': args.n_steps,
                'solver': 'midpoint' if args.use_midpoint else 'euler',
                'seed': args.seed},
               os.path.join(args.out, f'samples_{args.n_samples}.pt'))
    meta = {
        'flow_ckpt': os.path.abspath(args.flow_ckpt),
        'flow_epoch': int(ckpt['epoch']),
        'n_samples': args.n_samples,
        'n_steps': args.n_steps,
        'solver': 'midpoint' if args.use_midpoint else 'euler',
        'seed': args.seed,
        'latent_dim': latent_dim,
    }
    with open(os.path.join(args.out, f'samples_{args.n_samples}.meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"Saved to {args.out}/samples_{args.n_samples}.{{npy,pt,meta.json}}")


if __name__ == '__main__':
    main()
