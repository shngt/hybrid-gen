"""Train a rectified flow model on cached encoder latents.

Usage:
    python train_flow.py configs/flow_pointnet.yaml
    python train_flow.py configs/flow_pointnet.yaml flow.hidden_dim=2048 train.epochs=2000

Expects cached latents from cache_latents.py:
    flow.latent_dir/train_latents.pt  — {'latents': [N, D], 'paths': [...]}
    flow.latent_dir/val_latents.pt    — {'latents': [N, D], 'paths': [...]}
"""

import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf

torch.set_num_threads(8)

from models.rectified_flow import RectifiedFlow
from utils.config import load_config, save_config
from utils.misc import ACCEL_TYPE


# ── Latent Dataset ───────────────────────────────────────────────────────────

class LatentDataset(torch.utils.data.Dataset):
    """Dataset wrapping cached latent tensors with optional PCA whitening."""
    def __init__(self, pt_path: str, whiten: str = 'none',
                 pca_stats: dict = None):
        """
        Args:
            pt_path: path to cached latents .pt file
            whiten: 'none' | 'zscore' | 'pca'
            pca_stats: pre-computed {'mean', 'components', 'singular_values'}
                       from training set (required for val set with pca)
        """
        data = torch.load(pt_path, map_location='cpu', weights_only=False)
        self.latents = data['latents'].float()  # [N, D]
        self.paths = data.get('paths', [None] * len(self.latents))
        self.pca_stats = None

        if whiten == 'zscore':
            if pca_stats is not None:
                mean, std = pca_stats['mean'], pca_stats['std']
            else:
                mean = self.latents.mean(dim=0)
                std = self.latents.std(dim=0).clamp(min=1e-6)
            self.latents = (self.latents - mean) / std
            self.pca_stats = {'mode': 'zscore', 'mean': mean, 'std': std}

        elif whiten == 'pca':
            if pca_stats is not None:
                stats = pca_stats
            else:
                stats = self._compute_pca(self.latents)
            self.latents = self._apply_pca(self.latents, stats)
            self.pca_stats = stats

    @staticmethod
    def _compute_pca(z: torch.Tensor) -> dict:
        """Compute PCA whitening transform from data."""
        mean = z.mean(dim=0)
        z_c = z - mean
        # SVD on centered data
        U, S, Vt = torch.linalg.svd(z_c, full_matrices=False)
        # Vt rows are principal components; S are singular values
        # Whitened = (z - mean) @ V @ diag(1/s) * sqrt(N-1)
        # We scale so each component has unit variance
        return {
            'mode': 'pca',
            'mean': mean,
            'components': Vt,          # [D, D] — rows are PCs
            'singular_values': S,      # [D]
            'n_samples': z.shape[0],
        }

    @staticmethod
    def _apply_pca(z: torch.Tensor, stats: dict) -> torch.Tensor:
        """Apply PCA whitening: center, rotate, scale to unit variance."""
        z_c = z - stats['mean']
        # Project onto PCs and whiten
        scale = stats['singular_values'] / float(stats['n_samples'] - 1) ** 0.5
        z_white = (z_c @ stats['components'].T) / scale.clamp(min=1e-8)
        return z_white

    def __len__(self):
        return len(self.latents)

    def __getitem__(self, idx):
        return self.latents[idx]


# ── Training ─────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, scaler, device, epoch, log_writer, cfg):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch_idx, latents in enumerate(loader):
        latents = latents.to(device)

        with torch.amp.autocast('cuda', enabled=cfg.flow.use_amp):
            out = model(latents)
            loss = out['loss']

        optimizer.zero_grad()
        if cfg.flow.use_amp:
            scaler.scale(loss).backward()
            if cfg.train.clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.train.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.clip_grad)
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)

    if log_writer is not None:
        log_writer.add_scalar('flow/train_loss', avg_loss, epoch)
        log_writer.add_scalar('flow/v_norm', out['v_norm'].item(), epoch)

    return {'loss': avg_loss}


@torch.no_grad()
def val_one_epoch(model, loader, device, epoch, log_writer):
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for latents in loader:
        latents = latents.to(device)
        out = model(latents)
        total_loss += out['loss'].item()
        n_batches += 1

    avg_loss = total_loss / max(n_batches, 1)

    if log_writer is not None:
        log_writer.add_scalar('flow/val_loss', avg_loss, epoch)

    return {'loss': avg_loss}


# ── Learning rate schedule ───────────────────────────────────────────────────

def get_lr(epoch, cfg):
    """Cosine decay with linear warmup."""
    warmup = cfg.train.warmup_epochs
    if epoch < warmup:
        return cfg.flow.lr * epoch / max(warmup, 1)
    progress = (epoch - warmup) / max(cfg.train.epochs - warmup, 1)
    return cfg.flow.min_lr + 0.5 * (cfg.flow.lr - cfg.flow.min_lr) * (1 + np.cos(np.pi * progress))


# ── Main ─────────────────────────────────────────────────────────────────────

def main(cfg):
    device = torch.device(ACCEL_TYPE if cfg.device == 'auto' else cfg.device)

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    cudnn.benchmark = True

    # Load cached latents
    latent_dir = cfg.flow.latent_dir
    train_pt = os.path.join(latent_dir, 'train_latents.pt')
    val_pt = os.path.join(latent_dir, 'val_latents.pt')

    assert os.path.exists(train_pt), f"Missing {train_pt} — run cache_latents.py first"

    # Whitening: compute from train set, apply to both
    whiten = getattr(cfg.flow, 'whiten', 'none')
    # Backward compat: normalize_latents=true → zscore
    if whiten == 'none' and getattr(cfg.flow, 'normalize_latents', False):
        whiten = 'zscore'

    dataset_train = LatentDataset(train_pt, whiten=whiten)
    dataset_val = LatentDataset(
        val_pt, whiten=whiten,
        pca_stats=dataset_train.pca_stats,
    ) if os.path.exists(val_pt) else None

    latent_dim = dataset_train.latents.shape[1]
    print(f"Latent dim: {latent_dim}  Train: {len(dataset_train)}  Whiten: {whiten}"
          + (f"  Val: {len(dataset_val)}" if dataset_val else ""))

    if dataset_train.pca_stats is not None:
        os.makedirs(cfg.output_dir, exist_ok=True)
        torch.save(dataset_train.pca_stats,
                    os.path.join(cfg.output_dir, 'latent_stats.pt'))
        print(f"Saved latent whitening stats to {cfg.output_dir}/latent_stats.pt")
        # Print whitened data stats for sanity check
        z = dataset_train.latents
        print(f"  Whitened data — mean: {z.mean():.4f}, std: {z.std():.4f}, "
              f"per-dim std range: [{z.std(0).min():.3f}, {z.std(0).max():.3f}]")

    loader_train = torch.utils.data.DataLoader(
        dataset_train, batch_size=cfg.train.batch_size,
        shuffle=True, num_workers=4, pin_memory=True, drop_last=True,
    )
    loader_val = torch.utils.data.DataLoader(
        dataset_val, batch_size=cfg.train.batch_size,
        shuffle=False, num_workers=2, pin_memory=True,
    ) if dataset_val else None

    # Build model
    model = RectifiedFlow(
        latent_dim=latent_dim,
        hidden_dim=cfg.flow.hidden_dim,
        n_layers=cfg.flow.n_layers,
        time_dim=cfg.flow.time_dim,
        dropout=cfg.flow.dropout,
        logit_normal=getattr(cfg.flow, 'logit_normal', True),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Flow model parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.flow.lr,
        weight_decay=cfg.flow.weight_decay,
    )
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.flow.use_amp)

    # Resume
    start_epoch = 0
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
        if 'epoch' in ckpt:
            start_epoch = ckpt['epoch'] + 1
        print(f"Resumed from {cfg.resume} (epoch {start_epoch})")

    # Logging
    os.makedirs(cfg.output_dir, exist_ok=True)
    log_writer = SummaryWriter(log_dir=cfg.log_dir) if cfg.log_dir else None
    save_config(cfg, cfg.output_dir)

    print(f"Training rectified flow for {cfg.train.epochs} epochs")
    start_time = time.time()
    best_val_loss = float('inf')

    for epoch in range(start_epoch, cfg.train.epochs):
        # Update LR
        lr = get_lr(epoch, cfg)
        for pg in optimizer.param_groups:
            pg['lr'] = lr
        if log_writer:
            log_writer.add_scalar('flow/lr', lr, epoch)

        train_stats = train_one_epoch(
            model, loader_train, optimizer, scaler, device, epoch, log_writer, cfg)

        val_stats = {}
        if loader_val is not None:
            val_stats = val_one_epoch(model, loader_val, device, epoch, log_writer)

        # Save best checkpoint by val loss
        if val_stats and val_stats['loss'] < best_val_loss:
            best_val_loss = val_stats['loss']
            ckpt = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'cfg': OmegaConf.to_container(cfg),
            }
            torch.save(ckpt, os.path.join(cfg.output_dir, 'checkpoint-best.pth'))

        # Save periodic checkpoint
        if epoch % cfg.flow.save_every == 0 or epoch + 1 == cfg.train.epochs:
            ckpt = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'cfg': OmegaConf.to_container(cfg),
            }
            path = os.path.join(cfg.output_dir, f'checkpoint-{epoch}.pth')
            torch.save(ckpt, path)

        # Log
        log_stats = {
            'epoch': epoch, 'lr': lr,
            **{f'train_{k}': v for k, v in train_stats.items()},
            **{f'val_{k}': v for k, v in val_stats.items()},
        }

        if cfg.output_dir:
            if log_writer:
                log_writer.flush()
            with open(os.path.join(cfg.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps(log_stats) + '\n')

        if epoch % 100 == 0:
            print(f"Epoch {epoch:4d} | train_loss {train_stats['loss']:.6f}"
                  + (f" | val_loss {val_stats['loss']:.6f}" if val_stats else "")
                  + f" | lr {lr:.2e}")

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f'Training time: {total_time}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <config.yaml> [key=value ...]")
        sys.exit(1)

    config_path = sys.argv[1]
    overrides = sys.argv[2:] if len(sys.argv) > 2 else None
    cfg = load_config(config_path, overrides)

    if cfg.output_dir:
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    main(cfg)
