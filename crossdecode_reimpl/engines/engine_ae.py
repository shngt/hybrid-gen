# Copyright (c) 2025, Biao Zhang.

import contextlib
import math
import sys
from typing import Iterable

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend  # MATH backend for double-backward (sdf_sobolev)

import utils.misc as misc
import utils.lr_sched as lr_sched


def chamfer_loss(pred, gt, n_subsample=2048):
    """Differentiable symmetric Chamfer distance with optional subsampling.

    Subsampling keeps GPU memory tractable: with n_subsample=2048 and
    batch_size=28 the cdist output is 28×2048×2048×4 ≈ 470 MB.
    """
    if n_subsample is not None:
        if pred.shape[1] > n_subsample:
            idx = torch.randperm(pred.shape[1], device=pred.device)[:n_subsample]
            pred = pred[:, idx]
        if gt.shape[1] > n_subsample:
            idx = torch.randperm(gt.shape[1], device=gt.device)[:n_subsample]
            gt = gt[:, idx]
    dist = torch.cdist(pred.float(), gt.float())   # [B, M, N]
    d_pred_gt = dist.min(dim=2)[0].mean()
    d_gt_pred = dist.min(dim=1)[0].mean()
    return (d_pred_gt + d_gt_pred) / 2


def calc_iou(output, labels, threshold):
    target = torch.zeros_like(labels)
    target[labels >= threshold] = 1

    pred = torch.zeros_like(output)
    pred[output >= threshold] = 1

    intersection = (pred * target).sum(dim=1)
    union = (pred + target).gt(0).sum(dim=1) + 1e-5
    return (intersection / union).mean()



def _sdf_losses(sdf, labels, criterion):
    """Compute SDF training losses. sdf: [B, N]."""
    loss_vol     = criterion(sdf[:, :1024],    labels[:, :1024])
    loss_near    = criterion(sdf[:, 1024:2048], labels[:, 1024:2048])
    loss_surface = sdf[:, 2048:].abs().mean()
    return loss_vol, loss_near, loss_surface


@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module,
             data_loader: Iterable, device: torch.device, args=None):
    mode = getattr(args, 'mode', 'sdf')
    pc_weight          = getattr(args, 'pc_weight', 1.0)
    patch_weight       = getattr(args, 'patch_weight', 1.0)
    pc_near_weight     = getattr(args, 'pc_near_weight', 5.0)
    consistency_weight = getattr(args, 'consistency_weight', 1.0)
    chamfer_subsample  = getattr(args, 'chamfer_subsample', 2048)
    lambda_eikonal     = getattr(args, 'lambda_eikonal', 0.1)
    lambda_normal      = getattr(args, 'lambda_normal', 1.0)
    sobolev_start_epoch = getattr(args, 'sobolev_start_epoch', 100)
    pc_near_only       = getattr(args, 'pc_near_only', False)
    pc_far_cap         = getattr(args, 'pc_far_cap', 0.0)
    pc_far_weight      = getattr(args, 'pc_far_weight', 0.0)
    nvf_sdf_weight     = getattr(args, 'nvf_sdf_weight', 1.0)

    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Val:'

    for points, labels, surface, closest, _, _ in metric_logger.log_every(data_loader, 20, header):
        points  = points.to(device, non_blocking=True)
        labels  = labels.to(device, non_blocking=True)
        surface = surface.to(device, non_blocking=True)
        if closest is not None:
            closest = closest.to(device, non_blocking=True)

        n_query    = points.shape[1]
        points_all = torch.cat([points, surface], dim=1)

        if mode in ('sdf', 'sdf_sobolev'):   # value metrics only; grad terms logged in train
            out = model(surface, points_all, decoder_names=['sdf'])
            sdf = out['outputs']['sdf'].squeeze(-1)

            loss_vol     = criterion(sdf[:, :1024],     labels[:, :1024])
            loss_near    = criterion(sdf[:, 1024:2048], labels[:, 1024:2048])
            loss_surface = sdf[:, 2048:].abs().mean()
            loss         = loss_vol + 10 * loss_near + loss_surface

            threshold = 0
            metric_logger.update(loss=loss.item(), loss_vol=loss_vol.item(),
                                  loss_near=loss_near.item(), loss_surface=loss_surface.item(),
                                  vol_iou=calc_iou(sdf[:, :1024],     labels[:, :1024],     threshold).item(),
                                  near_iou=calc_iou(sdf[:, 1024:2048], labels[:, 1024:2048], threshold).item())

        elif mode == 'pc':
            out = model(surface, points_all, decoder_names=['pc'])
            pc  = out['outputs']['pc'][:, :n_query]

            # L1 + near-upweight, mirroring the SDF head (vol=first half, near=second).
            # L1 is range-robust so tiny near-surface displacements aren't drowned
            # out by the large vol displacements under a global (vol+near) query set.
            pred = points + pc
            S = n_query // 2
            loss_vol_pc  = F.l1_loss(pred[:, :S],     closest[:, :S])
            loss_near_pc = F.l1_loss(pred[:, S:2*S],  closest[:, S:2*S])
            # NVF-style: near-surface-only displacement, plain L1 (no vol term, no weight).
            # vol points (|sdf|~0.78, uniform ball) are near the medial axis where the
            # offset target is huge/ambiguous -- the likely trunk destabilizer. near points
            # (|sdf|~0.006) sit in NVF's near-surface band. Sampling drives the emphasis.
            loss_pc = loss_near_pc if pc_near_only else (loss_vol_pc + pc_near_weight * loss_near_pc)
            metric_logger.update(loss=loss_pc.item(), loss_pc=loss_pc.item(),
                                  loss_vol_pc=loss_vol_pc.item(), loss_near_pc=loss_near_pc.item())

        elif mode == 'patch':
            out  = model(surface, decoder_names=['patch'])
            gen  = out['outputs']['patch']                         # [B, N*K, 3]
            loss = chamfer_loss(gen, surface.float(), n_subsample=chamfer_subsample)
            metric_logger.update(loss=loss.item(), loss_chamfer=loss.item())

        elif mode == 'joint':
            out = model(surface, points_all, decoder_names=['sdf', 'patch'])
            x   = out['x']
            sdf = out['outputs']['sdf'].squeeze(-1)
            gen = out['outputs']['patch']

            loss_vol     = criterion(sdf[:, :1024],     labels[:, :1024])
            loss_near    = criterion(sdf[:, 1024:2048], labels[:, 1024:2048])
            loss_surface = sdf[:, 2048:].abs().mean()
            loss_patch   = chamfer_loss(gen, surface.float(), n_subsample=chamfer_subsample)

            loss = loss_vol + 10 * loss_near + loss_surface + patch_weight * loss_patch

            if consistency_weight > 0:
                idx = torch.randperm(gen.shape[1], device=gen.device)[:chamfer_subsample]
                consistency_sdf  = getattr(model, 'module', model).decode('sdf', x, gen[:, idx]).squeeze(-1)
                loss_consistency = consistency_sdf.abs().mean()
                loss = loss + consistency_weight * loss_consistency
            else:
                loss_consistency = None

            threshold = 0
            update_kwargs = dict(loss=loss.item(), loss_vol=loss_vol.item(),
                                 loss_near=loss_near.item(), loss_surface=loss_surface.item(),
                                 loss_chamfer=loss_patch.item(),
                                 vol_iou=calc_iou(sdf[:, :1024],     labels[:, :1024],     threshold).item(),
                                 near_iou=calc_iou(sdf[:, 1024:2048], labels[:, 1024:2048], threshold).item())
            if loss_consistency is not None:
                update_kwargs['loss_consistency'] = loss_consistency.item()
            metric_logger.update(**update_kwargs)

        elif mode == 'joint_pc':
            out = model(surface, points_all, decoder_names=['sdf', 'pc'])
            sdf = out['outputs']['sdf'].squeeze(-1)
            pc  = out['outputs']['pc'][:, :n_query]

            loss_vol     = criterion(sdf[:, :1024],     labels[:, :1024])
            loss_near    = criterion(sdf[:, 1024:2048], labels[:, 1024:2048])
            loss_surface = sdf[:, 2048:].abs().mean()
            pred = points + pc
            S = n_query // 2
            loss_vol_pc  = F.l1_loss(pred[:, :S],    closest[:, :S])
            loss_near_pc = F.l1_loss(pred[:, S:2*S], closest[:, S:2*S])
            # NVF-style: near-surface-only displacement, plain L1 (no vol term, no weight).
            # vol points (|sdf|~0.78, uniform ball) are near the medial axis where the
            # offset target is huge/ambiguous -- the likely trunk destabilizer. near points
            # (|sdf|~0.006) sit in NVF's near-surface band. Sampling drives the emphasis.
            if pc_far_weight and pc_far_weight > 0:   # small dose of FULL-range far (NVF "some far + most near")
                loss_pc = loss_near_pc + pc_far_weight * loss_vol_pc
            elif pc_far_cap and pc_far_cap > 0:   # distance-capped vol + near (middle ground)
                _m = (labels[:, :S].abs() < pc_far_cap).float()
                loss_vol_pc = ((pred[:, :S] - closest[:, :S]).abs().mean(-1) * _m).sum() / _m.sum().clamp(min=1.0)
                loss_pc = loss_near_pc + loss_vol_pc
            elif pc_near_only:
                loss_pc = loss_near_pc
            else:
                loss_pc = loss_vol_pc + pc_near_weight * loss_near_pc
            loss = loss_vol + 10 * loss_near + loss_surface + pc_weight * loss_pc

            threshold = 0
            metric_logger.update(loss=loss.item(), loss_vol=loss_vol.item(),
                                 loss_near=loss_near.item(), loss_surface=loss_surface.item(),
                                 loss_pc=loss_pc.item(), loss_vol_pc=loss_vol_pc.item(),
                                 loss_near_pc=loss_near_pc.item(),
                                 vol_iou=calc_iou(sdf[:, :1024],     labels[:, :1024],     threshold).item(),
                                 near_iou=calc_iou(sdf[:, 1024:2048], labels[:, 1024:2048], threshold).item())

        elif mode == 'sdf_nvfq':    # matched-query control: SDF on vol/near+surface and on the NVF queries
            n_sdf = n_query // 2
            sdf_q = points[:, :n_sdf]; nvf_q = points[:, n_sdf:]; ns = surface.shape[1]
            out = model(surface, torch.cat([sdf_q, surface, nvf_q], dim=1), decoder_names=['sdf'])
            sdf = out['outputs']['sdf'].squeeze(-1)
            loss_vol     = criterion(sdf[:, :1024],     labels[:, :1024])
            loss_near    = criterion(sdf[:, 1024:2048], labels[:, 1024:2048])
            loss_surface = sdf[:, n_sdf:n_sdf+ns].abs().mean()
            loss_nvf     = criterion(sdf[:, n_sdf+ns:], labels[:, n_sdf:])
            loss = loss_vol + 10 * loss_near + loss_surface + nvf_sdf_weight * loss_nvf
            threshold = 0
            metric_logger.update(loss=loss.item(), loss_vol=loss_vol.item(),
                                 loss_near=loss_near.item(), loss_surface=loss_surface.item(),
                                 loss_nvf=loss_nvf.item(),
                                 vol_iou=calc_iou(sdf[:, :1024],     labels[:, :1024],     threshold).item(),
                                 near_iou=calc_iou(sdf[:, 1024:2048], labels[:, 1024:2048], threshold).item(),
                                 nvf_iou=calc_iou(sdf[:, n_sdf+ns:], labels[:, n_sdf:], threshold).item())

        elif mode == 'joint_nvf':   # SDF on vol/near+surface (our recipe); pc on NVF queries (plain L1)
            n_sdf = n_query // 2
            sdf_q = points[:, :n_sdf]; nvf_q = points[:, n_sdf:]; ns = surface.shape[1]
            out = model(surface, torch.cat([sdf_q, surface, nvf_q], dim=1), decoder_names=['sdf', 'pc'])
            sdf = out['outputs']['sdf'].squeeze(-1)
            loss_vol     = criterion(sdf[:, :1024],     labels[:, :1024])
            loss_near    = criterion(sdf[:, 1024:2048], labels[:, 1024:2048])
            loss_surface = sdf[:, n_sdf:n_sdf+ns].abs().mean()
            pred = nvf_q + out['outputs']['pc'][:, n_sdf+ns:]
            loss_near_pc = F.l1_loss(pred, closest[:, n_sdf:]); loss_pc = loss_near_pc
            loss = loss_vol + 10 * loss_near + loss_surface + pc_weight * loss_pc
            threshold = 0
            metric_logger.update(loss=loss.item(), loss_vol=loss_vol.item(),
                                 loss_near=loss_near.item(), loss_surface=loss_surface.item(),
                                 loss_pc=loss_pc.item(), loss_near_pc=loss_near_pc.item(),
                                 vol_iou=calc_iou(sdf[:, :1024],     labels[:, :1024],     threshold).item(),
                                 near_iou=calc_iou(sdf[:, 1024:2048], labels[:, 1024:2048], threshold).item())

    metric_logger.synchronize_between_processes()
    print("Val stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    log_writer=None, args=None):
    mode = getattr(args, 'mode', 'sdf')
    pc_weight          = getattr(args, 'pc_weight', 1.0)
    patch_weight       = getattr(args, 'patch_weight', 1.0)
    pc_near_weight     = getattr(args, 'pc_near_weight', 5.0)
    consistency_weight = getattr(args, 'consistency_weight', 1.0)
    chamfer_subsample  = getattr(args, 'chamfer_subsample', 2048)
    lambda_eikonal     = getattr(args, 'lambda_eikonal', 0.1)
    lambda_normal      = getattr(args, 'lambda_normal', 1.0)
    sobolev_start_epoch = getattr(args, 'sobolev_start_epoch', 100)
    pc_near_only       = getattr(args, 'pc_near_only', False)
    pc_far_cap         = getattr(args, 'pc_far_cap', 0.0)
    pc_far_weight      = getattr(args, 'pc_far_weight', 0.0)
    nvf_sdf_weight     = getattr(args, 'nvf_sdf_weight', 1.0)

    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter
    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (points, labels, surface, closest, _, _) in enumerate(
            metric_logger.log_every(data_loader, print_freq, header)):

        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        points  = points.to(device, non_blocking=True)
        labels  = labels.to(device, non_blocking=True)
        surface = surface.to(device, non_blocking=True)
        if closest is not None:
            closest = closest.to(device, non_blocking=True)

        n_query = points.shape[1]

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=False):

            # ---- SDF-only ------------------------------------------------
            if mode == 'sdf':
                points_all = torch.cat([points, surface], dim=1)

                out = model(surface, points_all, decoder_names=['sdf'])
                x   = out['x']
                sdf = out['outputs']['sdf'].squeeze(-1)

                loss_vol, loss_near, loss_surface = _sdf_losses(sdf, labels, criterion)
                loss = loss_vol + 10 * loss_near + loss_surface

            # ---- SDF + Sobolev (eikonal + normal-from-closest) -----------
            # Supervise the SDF VALUE (L1) and its GRADIENT: ||grad f||=1
            # (eikonal) and grad f aligned with the surface normal
            # n = sign(f)*normalize(q - closest_pt). Point cloud is read out
            # at inference by projection q - f*grad f (Neural-Pull), no 2nd head.
            elif mode == 'sdf_sobolev':
                # Single DDP forward with the vol+near queries as a grad LEAF, so
                # grad f is taken from the SAME graph DDP registered (a second
                # forward through model.module would bypass DDP's hooks and break
                # the backward reducer). The inner autograd.grad is w.r.t. the INPUT
                # (points_g), not params, so it does not trip DDP's param hooks;
                # the outer loss.backward() double-backprops and DDP reduces once.
                # MATH SDPA backend: default cuDNN/flash attention has no double-backward
                # derivative (create_graph=True needs it); MATH records plain matmul+softmax.
                # MEMORY: only the vol+near queries (2048) go through the create_graph path
                # (encode+trunk+decode under MATH, retained for double-backward). The 8192
                # surface points need only the SDF VALUE (loss_surface) -> a separate cheap
                # forward with the efficient backend, no graph retention. ~5x less memory than
                # decoding all 10240 under MATH+create_graph. Single-GPU only (no DDP wrap),
                # so model is the raw module.
                mdl = getattr(model, 'module', model)
                if epoch < sobolev_start_epoch:
                    # WARMUP: value-only (= plain sdf). Applying eikonal/normal from the
                    # zero-init f=0 field is an IGR cold-start pathology that prevents the
                    # SDF sign structure from forming (diagnosed: sign(f)==label ~0.50,
                    # |grad f| shrinking, at ep45). Let the value field establish first
                    # (sdf-only reaches ~0.9 vol-IoU by ~ep100), THEN enable Sobolev.
                    # Cheap: no double-backward, efficient backend.
                    points_all = torch.cat([points, surface], dim=1)
                    out = model(surface, points_all, decoder_names=['sdf'])
                    sdf = out['outputs']['sdf'].squeeze(-1)
                    loss_vol, loss_near, loss_surface = _sdf_losses(sdf, labels, criterion)
                    eik = torch.zeros((), device=sdf.device)
                    loss_normal = torch.zeros((), device=sdf.device)
                    loss = loss_vol + 10 * loss_near + loss_surface
                else:
                    with sdpa_kernel(SDPBackend.MATH):
                        x = mdl.learn(mdl.encode(surface)['x'])                   # latent (grad path)
                        points_g = points.detach().clone().requires_grad_(True)  # [B, 2048, 3] vol+near
                        f_q = mdl.decode('sdf', x, points_g).squeeze(-1)         # [B, 2048]
                        grad = torch.autograd.grad(f_q.sum(), points_g, create_graph=True)[0]
                        eik = ((grad.norm(dim=-1) - 1.0) ** 2).mean()
                        if closest is not None:
                            n_gt = F.normalize(points_g.detach() - closest, dim=-1) * torch.sign(f_q.detach()).unsqueeze(-1)
                            loss_normal = (grad - n_gt).norm(dim=-1).mean()
                        else:
                            loss_normal = torch.zeros((), device=f_q.device)
                        loss_vol  = criterion(f_q[:, :1024],     labels[:, :1024])
                        loss_near = criterion(f_q[:, 1024:2048], labels[:, 1024:2048])
                    # surface value loss: separate forward, value-only (no double-backward)
                    f_surf = mdl.decode('sdf', x, surface).squeeze(-1)           # [B, 8192]
                    loss_surface = f_surf.abs().mean()
                    loss = (loss_vol + 10 * loss_near + loss_surface
                            + lambda_eikonal * eik + lambda_normal * loss_normal)

            # ---- PC-only (displacement) ----------------------------------
            elif mode == 'pc':
                points_all = torch.cat([points, surface], dim=1)

                out = model(surface, points_all, decoder_names=['pc'])
                pc  = out['outputs']['pc'][:, :n_query]        # [B, N, 3]

                predicted_points = points + pc                 # [B, N, 3]
                # L1 + near-upweight (vol=first half, near=second), mirroring SDF head:
                # range-robust so small near-surface displacements get real gradient
                # despite the large vol displacements in the global query set.
                S = n_query // 2
                loss_vol_pc  = F.l1_loss(predicted_points[:, :S],    closest[:, :S])
                loss_near_pc = F.l1_loss(predicted_points[:, S:2*S], closest[:, S:2*S])
                # NVF-style near-only plain L1 when pc_near_only (vol pts are far/medial-axis-ambiguous)
                loss_pc = loss_near_pc if pc_near_only else (loss_vol_pc + pc_near_weight * loss_near_pc)
                loss    = pc_weight * loss_pc

            # ---- Patch (capsule/AtlasNet) ---------------------------------
            elif mode == 'patch':
                out  = model(surface, decoder_names=['patch'])
                gen  = out['outputs']['patch']                 # [B, N*K, 3]
                loss = chamfer_loss(gen, surface.float(), n_subsample=chamfer_subsample)

            # ---- Joint (SDF + patch) -------------------------------------
            elif mode == 'joint':
                points_all = torch.cat([points, surface], dim=1)

                out = model(surface, points_all, decoder_names=['sdf', 'patch'])
                x   = out['x']
                sdf = out['outputs']['sdf'].squeeze(-1)        # [B, N_all]
                gen = out['outputs']['patch']                  # [B, N*K, 3]

                loss_vol, loss_near, loss_surface = _sdf_losses(sdf, labels, criterion)
                loss_patch = chamfer_loss(gen, surface.float(), n_subsample=chamfer_subsample)

                loss = loss_vol + 10 * loss_near + loss_surface + patch_weight * loss_patch

                if consistency_weight > 0:
                    idx = torch.randperm(gen.shape[1], device=gen.device)[:chamfer_subsample]
                    consistency_sdf  = getattr(model, 'module', model).decode('sdf', x, gen[:, idx]).squeeze(-1)
                    loss_consistency = consistency_sdf.abs().mean()
                    loss = loss + consistency_weight * loss_consistency
                else:
                    loss_consistency = None

            # ---- Joint (SDF + GLOBAL pc displacement, NOT patch) ----------
            elif mode == 'joint_pc':
                points_all = torch.cat([points, surface], dim=1)
                out = model(surface, points_all, decoder_names=['sdf', 'pc'])
                sdf = out['outputs']['sdf'].squeeze(-1)        # [B, N_all]
                pc  = out['outputs']['pc'][:, :n_query]        # [B, N, 3] disp on vol+near

                loss_vol, loss_near, loss_surface = _sdf_losses(sdf, labels, criterion)
                pred = points + pc
                S = n_query // 2
                loss_vol_pc  = F.l1_loss(pred[:, :S],    closest[:, :S])
                loss_near_pc = F.l1_loss(pred[:, S:2*S], closest[:, S:2*S])
                # NVF-style near-only plain L1 when pc_near_only (vol pts far/medial-axis-ambiguous = destabilizer)
                if pc_far_weight and pc_far_weight > 0:   # small dose of FULL-range far (NVF "some far + most near")
                    loss_pc = loss_near_pc + pc_far_weight * loss_vol_pc
                elif pc_far_cap and pc_far_cap > 0:   # distance-capped vol + near (middle ground)
                    _m = (labels[:, :S].abs() < pc_far_cap).float()
                    loss_vol_pc = ((pred[:, :S] - closest[:, :S]).abs().mean(-1) * _m).sum() / _m.sum().clamp(min=1.0)
                    loss_pc = loss_near_pc + loss_vol_pc
                elif pc_near_only:
                    loss_pc = loss_near_pc
                else:
                    loss_pc = loss_vol_pc + pc_near_weight * loss_near_pc
                loss = loss_vol + 10 * loss_near + loss_surface + pc_weight * loss_pc

            # ---- Matched-query control: SDF-only, also supervised on joint_nvf's NVF queries ----
            # Same query layout as joint_nvf ([vol, near] + surface + nvf), but the nvf slice gets
            # an SDF L1 (labels from _nvfsdf) instead of the pc head's displacement L1.
            elif mode == 'sdf_nvfq':
                n_sdf = n_query // 2
                sdf_q = points[:, :n_sdf]; nvf_q = points[:, n_sdf:]; ns = surface.shape[1]
                out = model(surface, torch.cat([sdf_q, surface, nvf_q], dim=1), decoder_names=['sdf'])
                sdf = out['outputs']['sdf'].squeeze(-1)
                loss_vol     = criterion(sdf[:, :1024],     labels[:, :1024])
                loss_near    = criterion(sdf[:, 1024:2048], labels[:, 1024:2048])
                loss_surface = sdf[:, n_sdf:n_sdf+ns].abs().mean()
                loss_nvf     = criterion(sdf[:, n_sdf+ns:], labels[:, n_sdf:])
                loss = loss_vol + 10 * loss_near + loss_surface + nvf_sdf_weight * loss_nvf

            # ---- Joint: SDF on vol/near (our recipe) + pc on NVF-faithful queries ----
            elif mode == 'joint_nvf':
                n_sdf = n_query // 2                        # vol+near count; nvf is the rest
                sdf_q = points[:, :n_sdf]; nvf_q = points[:, n_sdf:]; ns = surface.shape[1]
                out = model(surface, torch.cat([sdf_q, surface, nvf_q], dim=1), decoder_names=['sdf', 'pc'])
                sdf = out['outputs']['sdf'].squeeze(-1)
                loss_vol     = criterion(sdf[:, :1024],     labels[:, :1024])
                loss_near    = criterion(sdf[:, 1024:2048], labels[:, 1024:2048])
                loss_surface = sdf[:, n_sdf:n_sdf+ns].abs().mean()
                pred = nvf_q + out['outputs']['pc'][:, n_sdf+ns:]   # pc decoded on nvf slice
                loss_pc = F.l1_loss(pred, closest[:, n_sdf:])       # plain L1 (NVF), near-surface
                loss = loss_vol + 10 * loss_near + loss_surface + pc_weight * loss_pc

            else:
                raise ValueError(f"Unknown mode '{mode}'. Expected 'sdf', 'sdf_sobolev', 'pc', 'patch', 'joint', 'joint_pc', 'joint_nvf' or 'sdf_nvfq'.")

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        update_grad = (data_iter_step + 1) % accum_iter == 0
        # DDP all-reduces gradients on EVERY backward. On micro-steps that do not
        # step the optimizer that sync is pure waste, so suppress it -- otherwise
        # accum_iter=N costs N full all-reduces per optimizer step instead of one.
        # nullcontext when single-process (plain nn.Module has no .no_sync).
        sync_ctx = (model.no_sync() if not update_grad and hasattr(model, 'no_sync')
                    else contextlib.nullcontext())
        with sync_ctx:
            loss_scaler(loss, optimizer, clip_grad=max_norm,
                        parameters=model.parameters(), create_graph=False,
                        update_grad=update_grad)
        if update_grad:
            optimizer.zero_grad()

        torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        if mode in ('sdf', 'sdf_sobolev', 'joint', 'joint_pc', 'joint_nvf', 'sdf_nvfq'):
            metric_logger.update(loss_vol=loss_vol.item())
            metric_logger.update(loss_near=loss_near.item())
            metric_logger.update(loss_surface=loss_surface.item())

        if mode == 'sdf_sobolev':
            metric_logger.update(loss_eikonal=eik.item(), loss_normal=loss_normal.item())

        if mode == 'joint_nvf':
            metric_logger.update(loss_pc=loss_pc.item())

        if mode == 'sdf_nvfq':
            metric_logger.update(loss_nvf=loss_nvf.item())

        if mode in ('pc', 'joint_pc'):
            metric_logger.update(loss_pc=loss_pc.item(),
                                 loss_vol_pc=loss_vol_pc.item(), loss_near_pc=loss_near_pc.item())

        if mode in ('patch', 'joint'):
            metric_logger.update(loss_chamfer=loss_value if mode == 'patch' else loss_patch.item())

        if mode == 'joint' and loss_consistency is not None:
            metric_logger.update(loss_consistency=loss_consistency.item())

        max_lr = max(group["lr"] for group in optimizer.param_groups)
        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
