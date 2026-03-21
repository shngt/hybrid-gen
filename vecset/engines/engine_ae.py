# Copyright (c) 2025, Biao Zhang.

import math
import sys
from typing import Iterable

import torch
import torch.nn.functional as F

import utils.misc as misc
import utils.lr_sched as lr_sched


def calc_iou(output, labels, threshold):
    target = torch.zeros_like(labels)
    target[labels >= threshold] = 1

    pred = torch.zeros_like(output)
    pred[output >= threshold] = 1

    accuracy = (pred == target).float().sum(dim=1) / target.shape[1]
    accuracy = accuracy.mean()
    intersection = (pred * target).sum(dim=1)
    union = (pred + target).gt(0).sum(dim=1) + 1e-5
    iou = intersection * 1.0 / union
    iou = iou.mean()
    return iou


def points_gradient(inputs, outputs):
    d_points = torch.ones_like(outputs, requires_grad=False, device=outputs.device)
    points_grad = torch.autograd.grad(
        outputs=outputs,
        inputs=inputs,
        grad_outputs=d_points,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    return points_grad


def chamfer_loss(pred: torch.Tensor, gt: torch.Tensor, n_subsample: int = 2048) -> torch.Tensor:
    """Bidirectional Chamfer distance (L2), with optional subsampling for memory."""
    if pred.shape[1] > n_subsample:
        idx = torch.randperm(pred.shape[1], device=pred.device)[:n_subsample]
        pred = pred[:, idx]
    if gt.shape[1] > n_subsample:
        idx = torch.randperm(gt.shape[1], device=gt.device)[:n_subsample]
        gt = gt[:, idx]
    dist = torch.cdist(pred.float(), gt.float())   # [B, n, m]
    return dist.min(dim=2)[0].mean() + dist.min(dim=1)[0].mean()


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter  = args.accum_iter
    decoder_mode = getattr(args, 'decoder_mode', 'sdf')
    lambda_pc   = getattr(args, 'lambda_pc', 1.0)

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (points, labels, surface, gt_pc, _, _) in enumerate(
            metric_logger.log_every(data_loader, print_freq, header)):

        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args)

        points  = points.to(device, non_blocking=True)
        labels  = labels.to(device, non_blocking=True)
        surface = surface.to(device, non_blocking=True)
        gt_pc   = gt_pc.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=False):

            if decoder_mode in ('sdf', 'both'):
                # Detach surface from the query tensor so the eikonal create_graph
                # only traverses the decoder (1 cross-attn layer), not the full
                # encoder + 24-layer transformer. This avoids OOM from the MATH
                # backend materialising the whole graph.
                # surface is still passed as pc to the encoder (without detach).
                points = points.requires_grad_(True)
                points_all = torch.cat([points, surface.detach()], dim=1)
                outputs = model(surface, points_all)
                output  = outputs['o']

                # Eikonal on vol+near points only (first 2048 of queries)
                grad = points_gradient(points, output[:, :2048])

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=False):
                    loss_eikonal = (grad.norm(2, dim=-1) - 1).pow(2).mean()
                    loss_vol     = criterion(output[:, :1024],     labels[:, :1024])
                    loss_near    = criterion(output[:, 1024:2048],  labels[:, 1024:2048])
                    loss_surface = output[:, 2048:].abs().mean()
                    loss_sdf = loss_vol + 10 * loss_near + 0.001 * loss_eikonal + 1 * loss_surface
            else:
                points_all = torch.cat([points, surface.detach()], dim=1)
                outputs = model(surface, points_all)

            if decoder_mode == 'sdf':
                loss = loss_sdf
            elif decoder_mode == 'pc':
                loss_chamfer = chamfer_loss(outputs['pc'], gt_pc)
                loss = loss_chamfer
            else:  # both
                loss_chamfer = chamfer_loss(outputs['pc'], gt_pc)
                loss = loss_sdf + lambda_pc * loss_chamfer

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)
        if decoder_mode in ('sdf', 'both'):
            metric_logger.update(loss_vol=loss_vol.item(),
                                 loss_near=loss_near.item(),
                                 loss_eikonal=loss_eikonal.item(),
                                 loss_surface=loss_surface.item())
            metric_logger.update(
                vol_iou=calc_iou(output[:, :1024],    labels[:, :1024],    0).item(),
                near_iou=calc_iou(output[:, 1024:2048], labels[:, 1024:2048], 0).item())
        if decoder_mode in ('pc', 'both'):
            metric_logger.update(loss_chamfer=loss_chamfer.item())

        max_lr = max(g["lr"] for g in optimizer.param_groups)
        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('train/loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('train/lr',   max_lr, epoch_1000x)
            if decoder_mode in ('sdf', 'both'):
                log_writer.add_scalar('train/loss_vol',     loss_vol.item(),     epoch_1000x)
                log_writer.add_scalar('train/loss_near',    loss_near.item(),    epoch_1000x)
                log_writer.add_scalar('train/loss_eikonal', loss_eikonal.item(), epoch_1000x)
                log_writer.add_scalar('train/loss_surface', loss_surface.item(), epoch_1000x)
            if decoder_mode in ('pc', 'both'):
                log_writer.add_scalar('train/loss_chamfer', loss_chamfer.item(), epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def val_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                  data_loader: Iterable, device: torch.device, epoch: int,
                  log_writer=None, args=None):
    """Validation pass — no eikonal, no gradient accumulation."""
    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Val Epoch: [{}]'.format(epoch)
    print_freq = 20

    decoder_mode = getattr(args, 'decoder_mode', 'sdf')
    lambda_pc    = getattr(args, 'lambda_pc', 1.0)

    for points, labels, surface, gt_pc, _, _ in metric_logger.log_every(
            data_loader, print_freq, header):

        points  = points.to(device, non_blocking=True)
        labels  = labels.to(device, non_blocking=True)
        surface = surface.to(device, non_blocking=True)
        gt_pc   = gt_pc.to(device, non_blocking=True)

        # Val split: points = near_points only [B, 1024, 3]
        points_all = torch.cat([points, surface.detach()], dim=1)  # [B, 1024+pc_size, 3]
        n_query = points.shape[1]                          # 1024

        outputs = model(surface, points_all)

        loss_value = 0.0

        if decoder_mode in ('sdf', 'both'):
            output       = outputs['o']
            loss_near    = criterion(output[:, :n_query],    labels[:, :n_query])
            loss_surface = output[:, n_query:].abs().mean()
            loss_sdf     = 10 * loss_near + loss_surface
            loss_value  += loss_sdf.item()
            metric_logger.update(
                loss_near=loss_near.item(),
                loss_surface=loss_surface.item(),
                near_iou=calc_iou(output[:, :n_query], labels[:, :n_query], 0).item())

        if decoder_mode in ('pc', 'both'):
            loss_chamfer = chamfer_loss(outputs['pc'], gt_pc)
            loss_value  += lambda_pc * loss_chamfer.item()
            metric_logger.update(loss_chamfer=loss_chamfer.item())

        metric_logger.update(loss=loss_value)

    metric_logger.synchronize_between_processes()
    print("Val stats:", metric_logger)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    if log_writer is not None:
        log_writer.add_scalar('val/loss', stats['loss'], epoch)
        if 'loss_near' in stats:
            log_writer.add_scalar('val/loss_near',    stats['loss_near'],    epoch)
            log_writer.add_scalar('val/loss_surface', stats['loss_surface'], epoch)
            log_writer.add_scalar('val/near_iou',     stats['near_iou'],     epoch)
        if 'loss_chamfer' in stats:
            log_writer.add_scalar('val/loss_chamfer', stats['loss_chamfer'], epoch)

    return stats
