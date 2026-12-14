"""Unified training entry point for VecSetX ablation study.

Usage:
    python train.py configs/chairs_sdf.yaml
    python train.py configs/chairs_both.yaml optimizer.blr=2e-4 train.batch_size=8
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

import utils.misc as misc
from utils.config import load_config, save_config
from utils.shapenet import ShapeNet
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
import models as model_registry
from engines.engine_ae import train_one_epoch, val_one_epoch, load_flow_sampler


def main(cfg, epoch_callback=None):
    misc.init_distributed_mode(cfg)

    print('job dir:', os.path.dirname(os.path.realpath(__file__)))
    print(OmegaConf.to_yaml(cfg))

    device = torch.device(cfg.device)

    seed = cfg.train.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    augment = getattr(cfg.data, 'augment', False)
    occ_res = getattr(cfg.decoder, 'voxel_resolution', 0)
    categories = getattr(cfg.data, 'categories', None)
    cn_cfg = getattr(cfg.decoder, 'convonet', None)
    use_convonet = bool(cn_cfg is not None and getattr(cn_cfg, 'enabled', False))
    cn_ds_kwargs = dict(
        convonet_mode=use_convonet,
        convonet_n_input=int(getattr(cn_cfg, 'n_input', 3000)) if use_convonet else 3000,
        convonet_input_noise=float(getattr(cn_cfg, 'input_noise', 0.005)) if use_convonet else 0.005,
        convonet_n_query=int(getattr(cn_cfg, 'n_query', 2048)) if use_convonet else 2048,
        convonet_query_extent=float(getattr(cn_cfg, 'query_extent', 1.0)) if use_convonet else 1.0,
    )
    if use_convonet and augment:
        raise ValueError(
            "convonet_mode requires augment=False — rotation breaks the "
            "sdf_grid label frame used to label query points.")
    dataset_train = ShapeNet(
        split='train',
        sdf_sampling=True, sdf_size=cfg.decoder.sdf_size,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cfg.decoder.gt_pc_size,
        dataset_folder=cfg.data.folder,
        csv_path=cfg.data.train_csv,
        augment=augment,
        occ_resolution=occ_res,
        categories=categories,
        **cn_ds_kwargs,
    )
    dataset_val = ShapeNet(
        split='val',
        sdf_sampling=True, sdf_size=cfg.decoder.sdf_size,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cfg.decoder.gt_pc_size,
        dataset_folder=cfg.data.folder,
        csv_path=cfg.data.val_csv,
        augment=False,   # never augment val
        occ_resolution=occ_res,
        categories=categories,
        **cn_ds_kwargs,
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
        batch_size=cfg.train.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_mem,
        drop_last=True,
        prefetch_factor=2,
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_mem,
        drop_last=False,
    )

    model_kwargs = dict(
        pc_size=cfg.model.point_cloud_size,
        num_pc_points=cfg.decoder.num_pc_points,
        use_checkpoint=cfg.model.use_checkpoint,
        use_normals=cfg.model.use_normals,
        latent_dim=cfg.model.latent_dim,
        enc_dims=list(cfg.model.enc_dims),
        enc_fc_dim=cfg.model.enc_fc_dim,
        sdf_hidden_dim=cfg.model.sdf_hidden_dim,
        n_sdf_layers=cfg.model.n_sdf_layers,
        sdf_dropout=cfg.model.sdf_dropout,
        sdf_skip_layer=cfg.model.sdf_skip_layer,
        pc_hidden_dim=cfg.model.pc_hidden_dim,
        pc_head_sizes=(list(cfg.decoder.pc_head_sizes)
                       if getattr(cfg.decoder, 'pc_head_sizes', None) else None),
        voxel_resolution=getattr(cfg.decoder, 'voxel_resolution', 0),
        voxel_base_channels=getattr(cfg.decoder, 'voxel_base_channels', 256),
        voxel_bottleneck_channels=getattr(cfg.decoder, 'voxel_bottleneck_channels', 4),
        occ_decoder_type=getattr(cfg.decoder, 'occ_decoder_type', 'none'),
        use_dec_projections=getattr(cfg.model, 'use_dec_projections', False),
        qk_norm=getattr(cfg.model, 'qk_norm', False),
    )
    # ConvONet tri-plane head kwargs (PointNet arch only for now).
    if use_convonet:
        model_kwargs.update(
            use_convonet=True,
            convonet_c_dim=int(getattr(cn_cfg, 'c_dim', 32)),
            convonet_plane_resolution=int(getattr(cn_cfg, 'plane_resolution', 64)),
            convonet_encoder_hidden_dim=int(getattr(cn_cfg, 'encoder_hidden_dim', 32)),
            convonet_encoder_n_blocks=int(getattr(cn_cfg, 'encoder_n_blocks', 5)),
            convonet_unet_depth=int(getattr(cn_cfg, 'unet_depth', 4)),
            convonet_unet_start_filts=int(getattr(cn_cfg, 'unet_start_filts', 32)),
            convonet_unet_merge_mode=str(getattr(cn_cfg, 'unet_merge_mode', 'concat')),
            convonet_decoder_hidden_size=int(getattr(cn_cfg, 'decoder_hidden_size', 32)),
            convonet_decoder_n_blocks=int(getattr(cn_cfg, 'decoder_n_blocks', 5)),
            convonet_decoder_sample_mode=str(getattr(cn_cfg, 'decoder_sample_mode', 'bilinear')),
            convonet_padding=float(getattr(cn_cfg, 'padding', 0.1)),
            convonet_coord_scale=float(getattr(cn_cfg, 'coord_scale', 0.5)),
            convonet_scatter_type=str(getattr(cn_cfg, 'scatter_type', 'max')),
        )
    # pc_decoder_layers only used by VecSet cross-attn PC decoder
    # if 'xattn_pc' in cfg.model.arch:
    #     model_kwargs['pc_decoder_layers'] = getattr(cfg.decoder, 'pc_decoder_layers', 4)
    model = model_registry.__dict__[cfg.model.arch](**model_kwargs)
    model.to(device)

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Parameters: {n_parameters / 1e6:.2f}M')

    eff_batch_size = cfg.train.batch_size * cfg.train.accum_iter * misc.get_world_size()
    OmegaConf.update(cfg, 'lr', cfg.optimizer.blr * eff_batch_size / 256)
    print(f"base lr: {cfg.optimizer.blr:.2e}  actual lr: {cfg.lr:.2e}  eff batch: {eff_batch_size}")
    print(f"decoder.active={list(cfg.decoder.active)}  decoder.lambda_pc={cfg.decoder.lambda_pc}")

    if cfg.distributed:
        active = set(cfg.decoder.active)
        # SDF head is always instantiated; PC head is present for xattn_pc/patch_pc arches.
        # DDP needs find_unused_parameters=True whenever an instantiated head is inactive.
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[cfg.gpu],
            find_unused_parameters=not {'sdf', 'pc'}.issubset(active))
    model_without_ddp = model.module if cfg.distributed else model

    loss_scaler = NativeScaler()
    criterion   = torch.nn.L1Loss()

    if getattr(cfg.optimizer, 'separate_decoders', False):
        m = model_without_ddp
        _make_opt = lambda params: torch.optim.AdamW(
            params, lr=cfg.lr, weight_decay=cfg.optimizer.weight_decay)
        optimizer = [
            _make_opt(list(m.encoder.parameters())),
            _make_opt(list(m.sdf_decoder.parameters())),
            _make_opt(list(m.pc_decoder.parameters())),
            _make_opt(list(m.occ_decoder.parameters())),
        ]
        print("Using separate AdamW optimizers: encoder / sdf / pc / occ")
    else:
        optimizer = torch.optim.AdamW(model_without_ddp.parameters(),
                                      lr=cfg.lr, weight_decay=cfg.optimizer.weight_decay)

    misc.load_model(args=cfg, model_without_ddp=model_without_ddp,
                    optimizer=optimizer, loss_scaler=loss_scaler)

    # Optionally freeze the encoder after loading (for freeze-encoder probes).
    # train.freeze_encoder: true  → encoder weights fixed, only decoders train.
    # train.freeze_encoder_ckpt: path → load only encoder weights from this ckpt
    #   (use when the resume ckpt is a single-decoder model and you want to graft
    #   fresh decoders on top of a pretrained encoder without resuming training state).
    freeze_enc = getattr(cfg.train, 'freeze_encoder', False)
    freeze_enc_ckpt = getattr(cfg.train, 'freeze_encoder_ckpt', None)
    if freeze_enc_ckpt:
        enc_state = torch.load(freeze_enc_ckpt, map_location='cpu', weights_only=False)
        enc_sd = enc_state.get('model', enc_state)
        enc_only = {k.replace('module.', ''): v for k, v in enc_sd.items()
                    if k.replace('module.', '').startswith('encoder.')}
        missing, unexpected = model_without_ddp.load_state_dict(enc_only, strict=False)
        print(f'Loaded encoder-only weights from {freeze_enc_ckpt}: '
              f'{len(enc_only)} keys, missing={len(missing)}, unexpected={len(unexpected)}')
    if freeze_enc:
        for p in model_without_ddp.encoder.parameters():
            p.requires_grad_(False)
        n_frozen = sum(p.numel() for p in model_without_ddp.encoder.parameters())
        n_trainable = sum(p.numel() for p in model_without_ddp.parameters() if p.requires_grad)
        print(f'Encoder FROZEN ({n_frozen/1e6:.2f}M params). '
              f'Trainable: {n_trainable/1e6:.2f}M params.')
        # Rebuild optimizer over trainable params only
        if isinstance(optimizer, list):
            # Separate-optimizer mode: drop the encoder optimizer, keep decoder ones
            optimizer = optimizer[1:]  # [sdf, pc, occ]
        else:
            optimizer = torch.optim.AdamW(
                [p for p in model_without_ddp.parameters() if p.requires_grad],
                lr=cfg.lr, weight_decay=cfg.optimizer.weight_decay)

    if global_rank == 0:
        save_config(cfg, cfg.output_dir)

    # Load flow sampler for manifold consistency if configured
    flow_sampler = None
    flow_ckpt = getattr(cfg.decoder, 'flow_manifold_ckpt', None)
    if flow_ckpt:
        flow_n_steps = getattr(cfg.decoder, 'flow_manifold_n_steps', 10)
        flow_sampler = load_flow_sampler(flow_ckpt, device, n_steps=flow_n_steps)

    print(f"Training for {cfg.train.epochs} epochs")
    start_time = time.time()

    # Per-decoder best-score tracking. Scores are stored as "lower is better";
    # occ_iou is negated so the same comparison works everywhere.
    save_best = bool(getattr(cfg.train, 'save_best', True))
    best_save_start_epoch = int(getattr(cfg.train, 'best_save_start_epoch', 0))
    best_scores = {'sdf': float('inf'), 'pc': float('inf'), 'occ': float('inf')}
    active_decoders = set(cfg.decoder.active)

    for epoch in range(cfg.start_epoch, cfg.train.epochs):
        if cfg.distributed:
            data_loader_train.sampler.set_epoch(epoch)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            cfg.train.clip_grad,
            log_writer=log_writer,
            args=cfg,
            flow_sampler=flow_sampler,
        )

        val_stats = val_one_epoch(
            model, criterion, data_loader_val,
            device, epoch,
            log_writer=log_writer,
            args=cfg,
        )

        save_every = getattr(cfg.train, 'save_every', 50)
        if cfg.output_dir and (epoch % save_every == 0 or epoch + 1 == cfg.train.epochs):
            misc.save_model(
                args=cfg, epoch=epoch,
                model=model, model_without_ddp=model_without_ddp,
                optimizer=optimizer, loss_scaler=loss_scaler,
            )

        # Per-decoder best-metric checkpoints. See notes/eval_sweep_ep500-900.md
        # for why we need separate ones: SDF and Occ best epochs can diverge by
        # 300+ epochs under unstable training (both-chamfer triplets).
        # `sdf_sign_err` (preferred) / `mc_cd_subset` (if enabled) are sensitive
        # to the topology collapse that `loss_near` hides.
        if (cfg.output_dir and save_best and epoch >= best_save_start_epoch
                and misc.is_main_process()):
            candidates = []
            if 'sdf' in active_decoders:
                sdf_score = val_stats.get('mc_cd_subset',
                            val_stats.get('sdf_sign_err',
                            val_stats.get('loss_near', float('inf'))))
                candidates.append(('sdf', sdf_score))
            if 'pc' in active_decoders and 'loss_chamfer' in val_stats:
                candidates.append(('pc', val_stats['loss_chamfer']))
            if 'occ' in active_decoders and 'occ_iou' in val_stats:
                candidates.append(('occ', -val_stats['occ_iou']))  # negate: lower is better
            for tag, score in candidates:
                if score < best_scores[tag]:
                    best_scores[tag] = score
                    misc.save_best_model(
                        args=cfg, epoch=epoch,
                        model=model, model_without_ddp=model_without_ddp,
                        optimizer=optimizer, loss_scaler=loss_scaler,
                        tag=tag, score=score,
                    )

        if epoch_callback is not None:
            epoch_callback(epoch, val_stats)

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
