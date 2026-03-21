"""Unified training entry point for VecSetX ablation study.

Usage:
    python train.py configs/chairs_sdf.yaml
    python train.py configs/chairs_both.yaml lambda_pc=2.0 batch_size=16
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

torch.set_num_threads(8)

import utils.misc as misc
from utils.config import load_config, save_config
from utils.shapenet import ShapeNet
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
from models import autoencoder
from engines.engine_ae import train_one_epoch, val_one_epoch


def main(cfg):
    misc.init_distributed_mode(cfg)

    print('job dir:', os.path.dirname(os.path.realpath(__file__)))
    print(cfg)

    device = torch.device(cfg.device)

    seed = cfg.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dataset_train = ShapeNet(
        split='train',
        sdf_sampling=True, sdf_size=1024,
        surface_sampling=True, surface_size=cfg.point_cloud_size,
        gt_pc_size=cfg.gt_pc_size,
        dataset_folder=cfg.dataset_folder,
        csv_path=cfg.train_csv,
    )
    dataset_val = ShapeNet(
        split='val',
        sdf_sampling=True, sdf_size=1024,
        surface_sampling=True, surface_size=cfg.point_cloud_size,
        gt_pc_size=cfg.gt_pc_size,
        dataset_folder=cfg.dataset_folder,
        csv_path=cfg.val_csv,
    )
    print(f"Train: {len(dataset_train)}  Val: {len(dataset_val)}")

    num_tasks   = misc.get_world_size()
    global_rank = misc.get_rank()

    sampler_train = torch.utils.data.DistributedSampler(
        dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True)
    sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    if global_rank == 0 and cfg.log_dir:
        os.makedirs(cfg.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=cfg.log_dir)
    else:
        log_writer = None

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_mem,
        drop_last=True,
        prefetch_factor=2,
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_mem,
        drop_last=False,
    )

    model = autoencoder.__dict__[cfg.model](
        pc_size=cfg.point_cloud_size,
        num_pc_points=cfg.num_pc_points,
        use_checkpoint=getattr(cfg, 'use_checkpoint', False),
    )
    model.to(device)

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Parameters: {n_parameters / 1e6:.2f}M')

    eff_batch_size = cfg.batch_size * cfg.accum_iter * misc.get_world_size()
    cfg.lr = cfg.blr * eff_batch_size / 256
    print(f"base lr: {cfg.blr:.2e}  actual lr: {cfg.lr:.2e}  eff batch: {eff_batch_size}")
    print(f"decoder_mode={cfg.decoder_mode}  lambda_pc={cfg.lambda_pc}")

    if cfg.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[cfg.gpu], find_unused_parameters=False)
    model_without_ddp = model.module if cfg.distributed else model

    optimizer  = torch.optim.AdamW(model_without_ddp.parameters(), lr=cfg.lr)
    loss_scaler = NativeScaler()
    criterion  = torch.nn.L1Loss()

    misc.load_model(args=cfg, model_without_ddp=model_without_ddp,
                    optimizer=optimizer, loss_scaler=loss_scaler)

    if global_rank == 0:
        save_config(cfg, cfg.output_dir)

    print(f"Training for {cfg.epochs} epochs")
    start_time = time.time()

    for epoch in range(cfg.start_epoch, cfg.epochs):
        if cfg.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            cfg.clip_grad,
            log_writer=log_writer,
            args=cfg,
        )

        val_stats = val_one_epoch(
            model, criterion, data_loader_val,
            device, epoch,
            log_writer=log_writer,
            args=cfg,
        )

        if cfg.output_dir and (epoch % 5 == 0 or epoch + 1 == cfg.epochs):
            misc.save_model(
                args=cfg, epoch=epoch,
                model=model, model_without_ddp=model_without_ddp,
                optimizer=optimizer, loss_scaler=loss_scaler,
            )

        # Per-epoch log entry (train + val together for easy inspection)
        log_stats = {
            'epoch': epoch,
            'n_parameters': n_parameters,
            **{f'train_{k}': v for k, v in train_stats.items()},
            **{f'val_{k}':   v for k, v in val_stats.items()},
        }

        if cfg.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(cfg.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps(log_stats) + '\n')

    total_time = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f'Training time: {total_time}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(f"Usage: python {sys.argv[0]} <config.yaml> [key=value ...]")
        sys.exit(1)

    config_path = sys.argv[1]
    overrides   = sys.argv[2:] if len(sys.argv) > 2 else None

    cfg = load_config(config_path, overrides)

    if cfg.output_dir:
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    main(cfg)
