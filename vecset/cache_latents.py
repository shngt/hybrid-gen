"""Cache encoder latents from a trained autoencoder.

Usage:
    python cache_latents.py configs/pointnet_both_surfel.yaml \
        --checkpoint output/ae/pointnet_both_surfel/checkpoint-499.pth \
        --output_dir output/latents/pointnet_both_surfel \
        --batch_size 64

Produces:
    output_dir/
        train_latents.pt   — {'latents': [N_train, D], 'paths': [N_train]}
        val_latents.pt     — {'latents': [N_val, D],   'paths': [N_val]}

For VecSet models, latents are [B, M, D] per shape and get flattened to [B, M*D].
"""

import argparse
import os
import sys

import torch
import numpy as np
from tqdm import tqdm

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, is_vecset, encode as model_encode


def cache_split(model, dataset, batch_size, device, use_normals, vecset_mode):
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True, drop_last=False,
    )

    all_latents = []
    all_paths = []

    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc='Encoding'):
            surface = batch[2].to(device)          # [B, 8192, 3]
            surface_normals = batch[4].to(device)   # [B, 8192, 3]
            npz_paths = batch[7]                    # tuple of strings

            latent = model_encode(model, surface, surface_normals, use_normals)
            if vecset_mode:
                # Flatten [B, M, D] → [B, M*D]
                latent = latent.reshape(latent.shape[0], -1)
            all_latents.append(latent.cpu())
            all_paths.extend(npz_paths)

    return torch.cat(all_latents, dim=0), all_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', help='Autoencoder config YAML')
    parser.add_argument('--checkpoint', required=True, help='Model checkpoint path')
    parser.add_argument('--output_dir', required=True, help='Where to save cached latents')
    parser.add_argument('--batch_size', type=int, default=64)
    args, extra = parser.parse_known_args()

    # Pass extra args as OmegaConf dot-notation overrides (e.g. data.folder=...)
    cfg = load_config(args.config, overrides=extra if extra else None)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_normals = cfg.model.use_normals

    model = build_model(cfg, device)
    load_checkpoint(model, args.checkpoint)
    model.eval()
    vecset_mode = is_vecset(model)
    print(f"Loaded checkpoint from {args.checkpoint} ({'VecSet' if vecset_mode else 'PointNet'})")

    if vecset_mode:
        # VecSet: batch_size=1 due to memory, latents will be flattened
        args.batch_size = 1
        print(f"VecSet mode: batch_size=1, latents will be flattened to [B, M*D]")

    # Build datasets (no SDF sampling needed, just surface for encoding)
    ds_kwargs = dict(
        sdf_sampling=True, sdf_size=cfg.decoder.sdf_size,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cfg.decoder.gt_pc_size,
        dataset_folder=cfg.data.folder,
        augment=False,
    )
    dataset_train = ShapeNet(split='train', csv_path=cfg.data.train_csv, **ds_kwargs)
    dataset_val = ShapeNet(split='val', csv_path=cfg.data.val_csv, **ds_kwargs)

    print(f"Train: {len(dataset_train)}  Val: {len(dataset_val)}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Cache train
    train_latents, train_paths = cache_split(
        model, dataset_train, args.batch_size, device, use_normals, vecset_mode)
    torch.save({'latents': train_latents, 'paths': train_paths},
               os.path.join(args.output_dir, 'train_latents.pt'))
    print(f"Train latents: {train_latents.shape} → {args.output_dir}/train_latents.pt")

    # Cache val
    val_latents, val_paths = cache_split(
        model, dataset_val, args.batch_size, device, use_normals, vecset_mode)
    torch.save({'latents': val_latents, 'paths': val_paths},
               os.path.join(args.output_dir, 'val_latents.pt'))
    print(f"Val latents: {val_latents.shape} → {args.output_dir}/val_latents.pt")

    # Print stats
    mean = train_latents.mean(dim=0)
    std = train_latents.std(dim=0)
    print(f"Latent stats — mean: {mean.mean():.4f} ± {mean.std():.4f}, "
          f"std: {std.mean():.4f} ± {std.std():.4f}")


if __name__ == '__main__':
    main()
