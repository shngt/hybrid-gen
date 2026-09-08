"""Smoke-test for all three training modes using mock data and a tiny model."""

import argparse
import torch
import torch.nn as nn

from models.autoencoder import create_autoencoder
from models.bottleneck import NormalizedBottleneck
from engines.engine_ae import train_one_epoch, evaluate
from utils.misc import NativeScalerWithGradNormCount as NativeScaler

# ---------------------------------------------------------------------------
# Sizes: N_QUERY must be >=2048 to match engine's hard-coded [:1024]/[1024:2048]/[2048:]
# Keep PC_SIZE small for speed; model dims tiny.
# ---------------------------------------------------------------------------
B          = 2
PC_SIZE    = 64    # surface point cloud  (normally 8192)
N_QUERY    = 2048  # vol+near query points (engine hard-codes 1024+1024)
DIM        = 128   # must be >= dim_head (64) so heads = dim//dim_head >= 1
DEPTH      = 2
N_LATENTS  = 8
LATENT_DIM = 4


def make_model(decoders):
    return create_autoencoder(
        depth=DEPTH, dim=DIM, M=N_LATENTS, N=PC_SIZE,
        query_type='learnable',
        bottleneck=NormalizedBottleneck,
        bottleneck_args={'dim': DIM, 'latent_dim': LATENT_DIM},
        decoders=decoders,
    )


def make_batch(device, with_closest):
    points  = torch.randn(B, N_QUERY, 3, device=device)
    labels  = torch.randn(B, N_QUERY,    device=device)
    surface = torch.randn(B, PC_SIZE, 3, device=device)
    closest = torch.randn(B, N_QUERY, 3, device=device) if with_closest else None
    return points, labels, surface, closest, 'fake_cat', 'fake_path'


def make_loader(device, with_closest):
    batches = [make_batch(device, with_closest) for _ in range(2)]

    class FakeLoader:
        def __len__(self): return len(batches)
        def __iter__(self): return iter(batches)

    return FakeLoader()


def make_args(mode):
    return argparse.Namespace(
        mode=mode, accum_iter=1,
        pc_weight=1.0, consistency_weight=1.0,
        clip_grad=None, lr=1e-4, blr=1e-4,
        min_lr=1e-6, warmup_epochs=1, epochs=10,
    )


def run_mode(mode, device):
    print(f"\n{'='*55}\n  Mode: {mode.upper()}\n{'='*55}")

    with_closest = mode in ('pc', 'joint')
    decoders = {'sdf': {'sdf': 1}, 'pc': {'pc': 3}, 'joint': {'sdf': 1, 'pc': 3}}[mode]

    model     = make_model(decoders).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler    = NativeScaler()
    criterion = nn.L1Loss()
    args      = make_args(mode)

    train_loader = make_loader(device, with_closest)
    val_loader   = make_loader(device, with_closest)

    print("  [train]")
    train_stats = train_one_epoch(
        model, criterion, train_loader, optimizer,
        device, epoch=0, loss_scaler=scaler,
        max_norm=None, log_writer=None, args=args,
    )
    print("  train:", {k: f"{v:.4f}" for k, v in train_stats.items()})

    print("  [val]")
    val_stats = evaluate(model, criterion, val_loader, device, args=args)
    print("  val:  ", {k: f"{v:.4f}" for k, v in val_stats.items()})

    print("  PASSED")


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    failed = []
    for mode in ('sdf', 'pc', 'joint'):
        try:
            run_mode(mode, device)
        except Exception as e:
            import traceback
            print(f"  FAILED: {e}")
            traceback.print_exc()
            failed.append(mode)

    print(f"\n{'='*55}")
    print("All three modes PASSED." if not failed else f"FAILED modes: {failed}")
