"""Cross-decoding probe for the shared VecSet latent.

Loads a trunk trained on ONE objective (source checkpoint), freezes everything
except a fresh decoder head for the OTHER objective, and trains only that head.
If the head converges close to a run where the whole trunk trained for that task,
the latent genuinely shares information across objectives (fusion). If it plateaus
far worse, each objective carved out its own subspace (partition).

Directions:
  --target_mode patch  --source_ckpt .../shp1/checkpoint-765.pth
      freeze SDF-trained trunk, train a PC (patch/Chamfer) head.
      Reference: patch1 (whole trunk trained for PC).
  --target_mode sdf    --source_ckpt .../patch1/checkpoint-235.pth
      freeze PC-trained trunk, train an SDF head.
      Reference: shp1 (whole trunk trained for SDF).

The joint model (both heads) is the vehicle: loading the source fills the trunk +
its own head; the target head stays randomly initialised and is the only thing trained.
"""

import argparse
import datetime
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

torch.set_num_threads(8)

import utils.misc as misc
from utils.objaverse import Objaverse, collate_fn
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
from models import autoencoder
from engines.engine_ae import train_one_epoch, evaluate


def get_args_parser():
    p = argparse.ArgumentParser('CrossDecode', add_help=False)
    p.add_argument('--source_ckpt', required=True, help='checkpoint whose trunk is frozen')
    p.add_argument('--target_mode', required=True, choices=['sdf', 'patch'],
                   help='which fresh head to train on the frozen trunk')
    p.add_argument('--model', default='point_vec1024x32_dim1024_depth24_nb_joint',
                   help='joint model (has both sdf + patch heads)')
    p.add_argument('--batch_size', default=16, type=int)
    p.add_argument('--epochs', default=200, type=int)
    p.add_argument('--accum_iter', default=1, type=int)
    p.add_argument('--point_cloud_size', default=8192, type=int)
    p.add_argument('--patch_weight', default=1.0, type=float)
    p.add_argument('--consistency_weight', default=0.0, type=float)  # off: pure single-head
    p.add_argument('--chamfer_subsample', default=2048, type=int)
    p.add_argument('--pc_weight', default=1.0, type=float)

    p.add_argument('--clip_grad', type=float, default=1.0)
    p.add_argument('--weight_decay', type=float, default=0.05)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--blr', type=float, default=5e-5)
    p.add_argument('--min_lr', type=float, default=1e-7)
    p.add_argument('--warmup_epochs', type=int, default=5)

    p.add_argument('--data_path', default='/scratch/09034/sp53252/hygen/shapenet_sph_pts_npz/')
    p.add_argument('--output_dir', default='./output/xdec')
    p.add_argument('--log_dir', default='./output/xdec')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', default=0, type=int)
    p.add_argument('--resume', default=None)
    p.add_argument('--start_epoch', default=0, type=int)
    p.add_argument('--eval_freq', default=5, type=int)
    p.add_argument('--num_workers', default=24, type=int)
    p.add_argument('--pin_mem', action='store_true')
    p.set_defaults(pin_mem=False)

    p.add_argument('--world_size', default=1, type=int)
    p.add_argument('--local_rank', default=-1, type=int)
    p.add_argument('--dist_on_itp', action='store_true')
    p.add_argument('--dist_url', default='env://')
    return p


def main(args):
    misc.init_distributed_mode(args)
    # engine dispatches on args.mode
    args.mode = args.target_mode
    print('job dir:', os.path.dirname(os.path.realpath(__file__)))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dataset_train = Objaverse(split='train', sdf_sampling=True, sdf_size=1024,
                              surface_sampling=True, surface_size=args.point_cloud_size,
                              dataset_folder=args.data_path)
    dataset_val = Objaverse(split='val', sdf_sampling=True, sdf_size=1024,
                            surface_sampling=True, surface_size=args.point_cloud_size,
                            dataset_folder=args.data_path)

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()
    sampler_train = torch.utils.data.DistributedSampler(dataset_train, num_replicas=num_tasks,
                                                        rank=global_rank, shuffle=True)
    sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    log_writer = None
    if global_rank == 0 and args.log_dir is not None:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=True,
        prefetch_factor=2, collate_fn=collate_fn)
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val, batch_size=args.batch_size,
        num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=False,
        collate_fn=collate_fn)

    model = autoencoder.__dict__[args.model](pc_size=args.point_cloud_size)
    model.to(device)

    # ---- Load the source trunk; the target head stays freshly initialised ----
    ck = torch.load(args.source_ckpt, map_location='cpu', weights_only=False)
    sd = ck['model'] if 'model' in ck else ck
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Loaded source {args.source_ckpt} (epoch {ck.get('epoch')})")
    print(f"  missing (fresh, incl. target head): {len(missing)}   unexpected: {len(unexpected)}")

    # ---- Freeze everything, then unfreeze ONLY the target head ----
    for p in model.parameters():
        p.requires_grad_(False)
    if args.target_mode == 'patch':
        head = model.patch_decoder
    else:  # sdf
        head = model.decoders['sdf']
    for p in head.parameters():
        p.requires_grad_(True)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable (target '{args.target_mode}' head): {n_trainable/1e6:.2f}M "
          f"/ {n_total/1e6:.2f}M total")
    # sanity: the target head must be in `missing` (i.e. not loaded from source)
    head_prefix = 'patch_decoder' if args.target_mode == 'patch' else 'decoders.sdf'
    loaded_head = [k for k in sd if k.startswith(head_prefix)]
    print(f"  source had {len(loaded_head)} '{head_prefix}' keys "
          f"(want 0 for a clean cross-decode)")

    eff_batch = args.batch_size * args.accum_iter * misc.get_world_size()
    if args.lr is None:
        args.lr = args.blr * eff_batch / 256
    print(f"eff batch {eff_batch}  actual lr {args.lr:.2e}")

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True)
    model_without_ddp = model.module if args.distributed else model

    optimizer = torch.optim.AdamW([p for p in model_without_ddp.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)
    loss_scaler = NativeScaler()
    criterion = torch.nn.L1Loss()

    if args.resume:
        misc.load_model(args=args, model_without_ddp=model_without_ddp,
                        optimizer=optimizer, loss_scaler=loss_scaler)

    print(f"Start cross-decode training for {args.epochs} epochs")
    start = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(model, criterion, data_loader_train, optimizer,
                                      device, epoch, loss_scaler, args.clip_grad,
                                      log_writer=log_writer, args=args)
        if args.output_dir and (epoch % 10 == 0 or epoch + 1 == args.epochs):
            misc.save_model(args=args, model=model, model_without_ddp=model_without_ddp,
                            optimizer=optimizer, loss_scaler=loss_scaler, epoch=epoch)
        val_stats = {}
        if epoch % args.eval_freq == 0 or epoch + 1 == args.epochs:
            val_stats = evaluate(model, criterion, data_loader_val, device, args=args)
            if log_writer is not None:
                for k, v in val_stats.items():
                    log_writer.add_scalar(f'val/{k}', v, epoch)
        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'val_{k}': v for k, v in val_stats.items()},
                     'epoch': epoch}
        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, 'log.txt'), 'a') as f:
                f.write(json.dumps(log_stats) + '\n')
    print('Training time', str(datetime.timedelta(seconds=int(time.time() - start))))


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
