# Copyright (c) 2025, Biao Zhang.

import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

torch.set_num_threads(8)

import utils.lr_decay as lrd
import utils.misc as misc
from utils.objaverse import Objaverse, collate_fn

from utils.misc import NativeScalerWithGradNormCount as NativeScaler

from models import autoencoder
from engines.engine_ae import train_one_epoch, evaluate
from muon import Muon, split_muon_params

def get_args_parser():
    parser = argparse.ArgumentParser('VecSetAutoEncoder', add_help=False)
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=800, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='learnable_vec1024x16_dim1024_depth24', type=str, metavar='MODEL',
                        help='Name of model to train')

    # Training mode
    parser.add_argument('--lambda_eikonal', default=0.1, type=float,
                        help='Weight for ||grad f||=1 eikonal term (sdf_sobolev mode)')
    parser.add_argument('--lambda_normal', default=1.0, type=float,
                        help='Weight for grad f = normal term, normal from closest_pt (sdf_sobolev mode)')
    parser.add_argument('--sobolev_start_epoch', default=100, type=int,
                        help='Epoch to switch on eikonal+normal (sdf_sobolev). Value-only warmup before '
                             'this lets the SDF field form first (avoids IGR cold-start that stalls learning).')
    parser.add_argument('--nvf_sampling', action='store_true',
                        help='Use NVF-faithful query points (surface+Gaussian sigma {0.003,0.02,0.08} '
                             'ratios {0.5,0.49,0.01}, exact mesh p2f targets) from the _nvf parallel dir. '
                             'pc mode + plain L1 (set pc_near_weight 1). Replicates NVF boundary_sampling.')
    parser.add_argument('--mode', default='sdf', choices=['sdf', 'sdf_sobolev', 'pc', 'patch', 'joint', 'joint_pc', 'joint_nvf', 'sdf_nvfq'],
                        help='Training mode: sdf, pc (displacement), patch (capsule/AtlasNet), or joint')
    parser.add_argument('--nvf_sdf_weight', default=1.0, type=float,
                        help="sdf_nvfq: weight of the SDF L1 on joint_nvf's extra NVF-band queries (matched-query control)")
    parser.add_argument('--pc_weight', default=1.0, type=float,
                        help='Weight for the PC displacement MSE loss (pc mode)')
    parser.add_argument('--pc_near_weight', default=5.0, type=float,
                        help='Upweight for near-surface vs vol in the pc displacement loss '
                             '(loss_pc = loss_vol_pc + pc_near_weight * loss_near_pc)')
    parser.add_argument('--pc_near_only', action='store_true',
                        help='NVF-style: pc/displacement loss = plain L1 on NEAR points only '
                             '(drop vol term + near-weight). vol points are far/medial-axis-ambiguous '
                             'and the likely trunk destabilizer; sampling drives near-surface emphasis.')
    parser.add_argument('--pc_far_cap', default=0.0, type=float,
                        help='Middle ground: include vol displacement points but DISTANCE-CAPPED to '
                             '|sdf|<pc_far_cap (plain L1, added to near term). Recovers some SDF positive '
                             'transfer from moderate-distance points without the extreme-far destabilizer. '
                             '0 = off (use pc_near_only / full-vol). Typical 0.2-0.3.')
    parser.add_argument('--pc_far_weight', default=0.0, type=float,
                        help='NVF "some far + most near": loss_pc = loss_near_pc + pc_far_weight*loss_vol_pc '
                             '(FULL-range vol incl extreme-far, small dose). Tests whether diluting the '
                             'extreme-far gradient keeps the SDF positive transfer without the collapse. '
                             '0=off. The collapsing far+near had effective far weight ~0.2; try 0.02-0.1.')
    parser.add_argument('--patch_weight', default=1.0, type=float,
                        help='Weight for the patch Chamfer loss in joint mode')
    parser.add_argument('--consistency_weight', default=1.0, type=float,
                        help='Weight for the SDF consistency loss at patch points (joint mode)')
    parser.add_argument('--chamfer_subsample', default=8192, type=int,
                        help='Points subsampled from each side for differentiable Chamfer loss (patch mode)')

    parser.add_argument('--point_cloud_size', default=8192, type=int,
                        help='input size')

    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-4, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=0.75,
                        help='layer-wise lr decay from ELECTRA/BEiT')

    parser.add_argument('--min_lr', type=float, default=1e-7, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    # Optimizer selection. Default 'adamw' = unchanged baseline (blr-scaled single AdamW).
    # 'muon' = Muon on 2D hidden matrices + AdamW on embeddings/norms/biases/scalars, with
    # FIXED per-group LRs (--muon_lr / --adamw_lr), still warmup+cosine-scheduled together.
    parser.add_argument('--optimizer', default='adamw', choices=['adamw', 'muon'],
                        help='adamw (default, baseline) or muon (+AdamW for non-matrix params)')
    parser.add_argument('--muon_lr', type=float, default=1.5e-4, help='Muon lr (matrix params)')
    parser.add_argument('--adamw_lr', type=float, default=5e-5, help='AdamW lr (non-matrix params, muon mode)')
    parser.add_argument('--muon_momentum', type=float, default=0.95, help='Muon momentum')
    parser.add_argument('--ns_steps', type=int, default=5, help='Newton-Schulz iterations for Muon')
    parser.add_argument('--muon_adjust_lr', default='match_rms_adamw', choices=['match_rms_adamw', 'none'],
                        help="match_rms_adamw: rescale update so muon_lr is Adam-scale (use with ~1e-4 LRs). "
                             "none: classic Keller-Jordan (needs muon_lr ~0.02).")

    parser.add_argument('--warmup_epochs', type=int, default=40, metavar='N',
                        help='epochs to warmup LR')


    # Dataset parameters
    parser.add_argument('--data_path', default='/scratch/09034/sp53252/hygen/shapenet_sph_pts_npz/', type=str,
                        help='dataset path')

    parser.add_argument('--output_dir', default='./output/',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output/',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--bf16_comm', action='store_true',
                        help='DDP bf16 gradient-compression hook: halves all-reduce traffic')
    parser.add_argument('--use_checkpoint', action='store_true',
                        help='Gradient-checkpoint the 24-layer trunk: ~30%% slower, much less activation memory')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default=None,
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation (recommended during training for faster monitor')
    parser.add_argument('--eval_freq', default=5, type=int,
                        help='Run validation every this many epochs')
    parser.add_argument('--num_workers', default=60, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=False)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    return parser

def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dataset_train = Objaverse(split='train', sdf_sampling=True, sdf_size=1024, surface_sampling=True, surface_size=args.point_cloud_size, dataset_folder=args.data_path, nvf=args.nvf_sampling, nvf_joint=(args.mode=='joint_nvf'), nvf_sdf=(args.mode=='sdf_nvfq'))
    dataset_val   = Objaverse(split='val',   sdf_sampling=True, sdf_size=1024, surface_sampling=True, surface_size=args.point_cloud_size, dataset_folder=args.data_path, nvf=args.nvf_sampling, nvf_joint=(args.mode=='joint_nvf'), nvf_sdf=(args.mode=='sdf_nvfq'))

    if True:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=True)  # shuffle=True to reduce monitor bias
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    if global_rank == 0 and args.log_dir is not None and not args.eval:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    # Always-on wandb (rank 0). Stable id from output_dir so the 12h-chunk auto-resumes
    # continue the SAME run. wandb 0.17.9 (legacy backend; 0.28 wandb-core segfaults on
    # Vista aarch64). Opt out with WANDB_DISABLED=true.
    use_wandb = (global_rank == 0 and not args.eval
                 and os.environ.get('WANDB_DISABLED', '').lower() not in ('true', '1'))
    if use_wandb:
        try:
            import wandb, hashlib
            _run_name = os.path.basename(os.path.normpath(args.output_dir))
            _run_id = hashlib.md5(_run_name.encode()).hexdigest()[:16]
            wandb.init(project="hybrid-gen", name=_run_name, id=_run_id, resume="allow",
                       dir=args.output_dir, config={k: str(v) for k, v in vars(args).items()})
        except Exception as e:
            print(f"[wandb] init failed ({e}); continuing without wandb", flush=True)
            use_wandb = False

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
        prefetch_factor=2,
        collate_fn=collate_fn,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False,
        collate_fn=collate_fn,
    )
    
    model = autoencoder.__dict__[args.model](pc_size=args.point_cloud_size)
    if args.use_checkpoint:
        model.use_checkpoint = True
        print('gradient checkpointing: ON')

    model.to(device)

    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        # static_graph=True is required when the trunk is activation-checkpointed,
        # else DDP raises 'Expected to mark a variable ready only once'.
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=False,
            static_graph=args.use_checkpoint)
        model_without_ddp = model.module
        if args.bf16_comm:
            from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks
            model.register_comm_hook(state=None, hook=ddp_hooks.bf16_compress_hook)
            print('DDP comm hook: bf16_compress (all-reduce traffic halved)')

    # # build optimizer with layer-wise lr decay (lrd)
    # param_groups = lrd.param_groups_lrd(model_without_ddp, args.weight_decay,
    #     no_weight_decay_list=model_without_ddp.no_weight_decay(),
    #     layer_decay=args.layer_decay
    # )
    if args.optimizer == 'muon':
        # scheduler base = muon_lr; AdamW group rides at adamw_lr via lr_scale (ratio preserved
        # through warmup+cosine). lr_sched.adjust_learning_rate sets group['lr']=sched*lr_scale.
        args.lr = args.muon_lr
        muon_p, adamw_p = split_muon_params(model_without_ddp)
        optimizer = Muon([
            dict(params=muon_p, use_muon=True, lr=args.muon_lr, lr_scale=1.0,
                 momentum=args.muon_momentum, weight_decay=args.weight_decay,
                 ns_steps=args.ns_steps, nesterov=True, adjust_lr=args.muon_adjust_lr),
            dict(params=adamw_p, use_muon=False, lr=args.adamw_lr,
                 lr_scale=args.adamw_lr / args.muon_lr,
                 betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay),
        ])
        print(f"Muon: {len(muon_p)} matrices @ lr {args.muon_lr:.2e} | "
              f"AdamW: {len(adamw_p)} others @ lr {args.adamw_lr:.2e}")
    else:
        optimizer = torch.optim.AdamW(model_without_ddp.parameters(), lr=args.lr)
    loss_scaler = NativeScaler()

    criterion = torch.nn.L1Loss()

    print("criterion = %s" % str(criterion))

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    # if args.eval:
    #     test_stats = evaluate(data_loader_val, model, device)
    #     print(f"iou of the network on the {len(dataset_val)} test images: {test_stats['iou']:.3f}")
    #     exit(0)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_iou = 0.0
    for epoch in range(args.start_epoch, args.epochs):
        
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        # test_stats = evaluate(data_loader_val, model, device)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            args.clip_grad,
            log_writer=log_writer,
            args=args
        )
        if args.output_dir and (epoch % 5 == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch)

        val_stats = {}
        if epoch % args.eval_freq == 0 or epoch + 1 == args.epochs:
            if args.dist_eval:
                data_loader_val.sampler.set_epoch(epoch)
            val_stats = evaluate(model, criterion, data_loader_val, device, args=args)
            if log_writer is not None:
                for k, v in val_stats.items():
                    log_writer.add_scalar(f'val/{k}', v, epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'val_{k}': v for k, v in val_stats.items()},
                     'epoch': epoch,
                     'n_parameters': n_parameters}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")
            if use_wandb:
                wandb.log({k: v for k, v in log_stats.items() if isinstance(v, (int, float))}, step=epoch)

    if use_wandb:
        wandb.finish()
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
