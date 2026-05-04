"""Gradient conflict diagnostic for multi-task losses.

Measures pairwise cosine similarity of per-task gradient vectors on:
  - encoder params (shared representation — conflict here hurts everything)
  - SDF decoder params (cross-cons, sdf-occ-cons, manifold-cons all route through here)

Tasks:
  sdf              vol + near + surface reconstruction
  pc               chamfer + normal_pc reconstruction
  occ              occupancy BCE
  cross_cons       cross-decoder SDF↔PC consistency
  sdf_occ_cons     SDF↔Occ deadzone consistency
  manifold_cross   manifold cross-cons (synthetic latents)
  manifold_sdf_occ manifold SDF↔Occ (synthetic latents)

For each task pair reports: mean cosine similarity, std, and fraction of batches
where cos_sim < 0 (actively conflicting). Also reports gradient norms per task
as a proxy for which task dominates the encoder update.

Usage:
    python analysis/grad_conflict_diag.py \\
        configs/chairs_both_dcgan_manifold_occdeadzone500_wt0.5.yaml \\
        resume=output/ae/chairs_both_dcgan/checkpoint-500.pth \\
        [--n-batches 100] [--split train] [--save-json output/ae/grad_conflict.json]
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint
from engines.engine_ae import (
    chamfer_loss, surfel_loss,
    _build_sdf_inputs, _compute_sdf_losses,
    cross_decoder_consistency, build_manifold_latents,
    sdf_occ_deadzone_consistency, sdf_occ_margin_consistency,
    sdf_occ_consistency, sdf_occ_l2_consistency,
)


# ── Gradient utilities ────────────────────────────────────────────────────────

def _flat_grad(params):
    """Collect all .grad tensors for params into one flat float32 vector."""
    parts = [p.grad.detach().float().reshape(-1)
             for p in params if p.grad is not None]
    return torch.cat(parts) if parts else None


def _cosine(g1, g2):
    if g1 is None or g2 is None:
        return float('nan')
    n1, n2 = g1.norm(), g2.norm()
    if n1 == 0 or n2 == 0:
        return float('nan')
    return (g1 @ g2 / (n1 * n2)).item()


# ── Per-task gradient capture ─────────────────────────────────────────────────

def compute_task_grads(task_losses: dict, param_groups: dict, optimizer):
    """
    For each task loss, run backward(retain_graph=True) and collect
    flat gradient vectors for each param group.

    Returns:
        grads[task][group] = flat tensor or None
    """
    tasks = [(name, loss) for name, loss in task_losses.items() if loss is not None]
    result = {name: {} for name, _ in tasks}

    for i, (name, loss) in enumerate(tasks):
        optimizer.zero_grad()
        retain = (i < len(tasks) - 1)
        loss.backward(retain_graph=retain)
        for group_name, params in param_groups.items():
            result[name][group_name] = _flat_grad(params)

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config',      help='Base config yaml')
    parser.add_argument('overrides',   nargs='*')
    parser.add_argument('--n-batches', type=int, default=100,
                        help='Batches to average over (default 100)')
    parser.add_argument('--split',     default='train', choices=['train', 'val'])
    parser.add_argument('--save-json', default=None)
    cli = parser.parse_args()

    # ── Config ────────────────────────────────────────────────────────────────
    cfg = load_config(cli.config, cli.overrides or None)

    # Force all losses active regardless of epoch-gating
    from omegaconf import OmegaConf
    OmegaConf.update(cfg, 'decoder.use_consistency',                  True)
    OmegaConf.update(cfg, 'decoder.consistency_start_epoch',          0)
    OmegaConf.update(cfg, 'decoder.sdf_occ_consistency_start_epoch',  0)
    OmegaConf.update(cfg, 'decoder.use_manifold_consistency',         True)
    OmegaConf.update(cfg, 'decoder.manifold_interp_enabled',          True)
    OmegaConf.update(cfg, 'decoder.manifold_noise_enabled',           True)
    OmegaConf.update(cfg, 'decoder.bidirectional_consistency',        True)
    # Unit lambdas
    OmegaConf.update(cfg, 'decoder.lambda_consistency',               1.0)
    OmegaConf.update(cfg, 'decoder.sdf_occ_consistency_weight',       1.0)
    OmegaConf.update(cfg, 'decoder.manifold_consistency_weight',      1.0)

    device = torch.device(cfg.device)

    # ── Model ─────────────────────────────────────────────────────────────────
    if cfg.model.arch == 'pointnet_deepsdf_256':
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')

    model = build_model(cfg, device)
    model.train()   # train mode so dropout / BN behave as during training
    load_checkpoint(model, cfg.resume)
    print(f'Loaded: {cfg.resume}')

    # Parameter groups we compare on
    param_groups = {
        'encoder':     list(model.encoder.parameters()),
        'sdf_decoder': list(model.sdf_decoder.parameters()),
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # ── Dataset ───────────────────────────────────────────────────────────────
    occ_res = getattr(cfg.decoder, 'voxel_resolution', 64)
    dataset = ShapeNet(
        split=cli.split,
        sdf_sampling=True, sdf_size=cfg.decoder.sdf_size,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cfg.decoder.gt_pc_size,
        dataset_folder=cfg.data.folder,
        augment=False,
        occ_resolution=occ_res,
        categories=getattr(cfg.data, 'categories', None),
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg.train.batch_size,
        shuffle=True, num_workers=4, drop_last=True,
    )
    n_batches = min(cli.n_batches, len(loader))
    print(f'Running gradient conflict diagnostic on {n_batches} batches '
          f'(split={cli.split}, batch_size={cfg.train.batch_size})')

    # ── Accumulators ──────────────────────────────────────────────────────────
    # cos_records[group][(task_i, task_j)] = list of cos_sim values
    all_task_names = ['sdf', 'pc', 'occ', 'cross_cons',
                      'sdf_occ_cons', 'manifold_cross', 'manifold_sdf_occ']
    cos_records = {g: {pair: [] for pair in combinations(all_task_names, 2)}
                   for g in param_groups}
    norm_records = {g: {t: [] for t in all_task_names} for g in param_groups}

    # Config shorthands
    use_normals    = cfg.model.use_normals
    sdf_clamp      = cfg.decoder.sdf_clamp
    lambda_near    = cfg.decoder.lambda_near
    lambda_eikonal = cfg.decoder.lambda_eikonal
    use_eikonal    = cfg.decoder.use_eikonal
    lambda_normal  = cfg.decoder.lambda_normal
    lambda_normal_pc = cfg.decoder.lambda_normal_pc
    lambda_pc      = cfg.decoder.lambda_pc
    n_vol          = cfg.decoder.n_vol
    occ_loss_type  = getattr(cfg.decoder, 'occ_loss_type', 'bce')
    occ_is_sdf     = occ_loss_type in ('sdf_l1', 'sdf_l2')
    occ_criterion  = torch.nn.BCEWithLogitsLoss() if not occ_is_sdf else None
    sdf_occ_type   = getattr(cfg.decoder, 'sdf_occ_consistency_type', 'deadzone')
    manifold_noise_std      = getattr(cfg.decoder, 'manifold_noise_std', 0.1)
    manifold_noise_std_mode = getattr(cfg.decoder, 'manifold_noise_std_mode', 'fraction')
    sdf_occ_dz_n    = getattr(cfg.decoder, 'sdf_occ_deadzone_n_samples', 4096)
    sdf_occ_dz_sh   = getattr(cfg.decoder, 'sdf_occ_deadzone_sharpness', 20.0)
    sdf_occ_dz_cm   = getattr(cfg.decoder, 'sdf_occ_deadzone_cell_mult', 1.0)
    sdf_occ_dz_mm   = getattr(cfg.decoder, 'sdf_occ_deadzone_margin_mult', None)
    criterion = torch.nn.L1Loss()

    active = set(cfg.decoder.active)

    # ── Loop ──────────────────────────────────────────────────────────────────
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= n_batches:
            break

        points, labels, surface, gt_pc, surface_normals, gt_normals, _, _, occ_gt_grid, sdf_gt_grid, *_ = batch

        points          = points.to(device)
        labels          = labels.to(device)
        surface         = surface.to(device)
        gt_pc           = gt_pc.to(device)
        surface_normals = surface_normals.to(device)
        gt_normals      = gt_normals.to(device)
        occ_gt_grid     = occ_gt_grid.to(device)

        surface_enc = torch.cat([surface, surface_normals], dim=-1) if use_normals else surface

        # ── Forward pass ──────────────────────────────────────────────────────
        points_all, surface_for_norm = _build_sdf_inputs(
            points, surface, use_eikonal, use_consistency=True, use_normals=use_normals)
        outputs = model(surface_enc, points_all, active=active)

        sdf_losses = _compute_sdf_losses(
            outputs['o'], labels, points,
            n_query=points.shape[1], n_surf=surface.shape[1], n_vol=n_vol,
            criterion=criterion, lambda_near=lambda_near, lambda_eikonal=lambda_eikonal,
            use_eikonal=use_eikonal, use_consistency=False,
            sdf_clamp=sdf_clamp, surface_for_norm=None,
            surface_normals=surface_normals, lambda_normal=lambda_normal,
            use_normals=use_normals,
        )

        pc_pred = outputs['pc']
        if use_normals:
            pc_normals = F.normalize(pc_pred[:, :, 3:], dim=-1)
            loss_chamfer, loss_normal_pc = surfel_loss(
                pc_pred[:, :, :3], pc_normals, gt_pc, gt_normals)
            loss_pc = loss_chamfer + lambda_normal_pc * loss_normal_pc
        else:
            loss_pc = chamfer_loss(pc_pred[:, :, :3], gt_pc)

        occ_out = outputs['occ']
        occ_target = occ_gt_grid.unsqueeze(1).float()
        loss_occ = occ_criterion(occ_out, occ_target)

        cross_cons_loss, _ = cross_decoder_consistency(
            model, outputs['latent'], outputs['pc'],
            lambda_normal=lambda_normal, bidirectional=True)

        if sdf_occ_type == 'deadzone':
            sdf_occ_cons_loss, _ = sdf_occ_deadzone_consistency(
                model, outputs['latent'], occ_out,
                n_samples=sdf_occ_dz_n, sharpness=sdf_occ_dz_sh,
                cell_mult=sdf_occ_dz_cm, margin_mult=sdf_occ_dz_mm)
        elif sdf_occ_type == 'margin':
            sdf_occ_cons_loss, _ = sdf_occ_margin_consistency(
                model, outputs['latent'], occ_out)
        else:
            sdf_occ_cons_loss, _ = sdf_occ_consistency(
                model, outputs['latent'], occ_out, alpha=50.0)

        # Manifold losses
        z_list = build_manifold_latents(
            outputs['latent'],
            interp_enabled=True, noise_enabled=True,
            noise_std=manifold_noise_std, noise_std_mode=manifold_noise_std_mode)

        manifold_cross_loss = manifold_sdf_occ_loss = None
        _pc_dec  = model.pc_decoder
        _occ_dec = model.occ_decoder
        for z_syn in z_list:
            pc_syn  = _pc_dec(z_syn)
            occ_syn = _occ_dec(z_syn)
            mc, _ = cross_decoder_consistency(
                model, z_syn, pc_syn, lambda_normal=lambda_normal, bidirectional=True)
            manifold_cross_loss = mc if manifold_cross_loss is None else manifold_cross_loss + mc
            if sdf_occ_type == 'deadzone':
                ms, _ = sdf_occ_deadzone_consistency(
                    model, z_syn, occ_syn,
                    n_samples=sdf_occ_dz_n, sharpness=sdf_occ_dz_sh,
                    cell_mult=sdf_occ_dz_cm, margin_mult=sdf_occ_dz_mm)
            else:
                ms, _ = sdf_occ_consistency(
                    model, z_syn, occ_syn, alpha=50.0)
            manifold_sdf_occ_loss = ms if manifold_sdf_occ_loss is None else manifold_sdf_occ_loss + ms
        n_syn = max(len(z_list), 1)
        manifold_cross_loss   = manifold_cross_loss   / n_syn
        manifold_sdf_occ_loss = manifold_sdf_occ_loss / n_syn

        task_losses = {
            'sdf':              sdf_losses['sdf'],
            'pc':               loss_pc,
            'occ':              loss_occ,
            'cross_cons':       cross_cons_loss,
            'sdf_occ_cons':     sdf_occ_cons_loss,
            'manifold_cross':   manifold_cross_loss,
            'manifold_sdf_occ': manifold_sdf_occ_loss,
        }

        # ── Per-task backward → gradients ────────────────────────────────────
        grads = compute_task_grads(task_losses, param_groups, optimizer)

        # ── Accumulate cosine sims and norms ─────────────────────────────────
        present_tasks = [t for t in all_task_names if task_losses.get(t) is not None]
        for group in param_groups:
            for t in present_tasks:
                g = grads[t][group]
                if g is not None:
                    norm_records[group][t].append(g.norm().item())

            for t1, t2 in combinations(present_tasks, 2):
                g1 = grads[t1][group]
                g2 = grads[t2][group]
                cs = _cosine(g1, g2)
                if not np.isnan(cs):
                    cos_records[group][(t1, t2)].append(cs)

        if (batch_idx + 1) % 10 == 0:
            print(f'  batch {batch_idx + 1}/{n_batches}')

    # ── Report ────────────────────────────────────────────────────────────────
    results = {}
    for group in param_groups:
        print(f'\n{"="*72}')
        print(f'  Gradient cosine similarity — {group} params')
        print(f'{"="*72}')
        print(f'  {"Task pair":<35}  {"mean":>7}  {"std":>6}  {"min":>7}  {"conflict%":>9}  {"n":>5}')
        print(f'  {"-"*35}  {"-------":>7}  {"------":>6}  {"-------":>7}  {"---------":>9}  {"-----":>5}')

        group_results = {}
        pairs = sorted(cos_records[group].keys(),
                       key=lambda p: np.mean(cos_records[group][p])
                       if cos_records[group][p] else float('inf'))
        for pair in pairs:
            vals = cos_records[group][pair]
            if not vals:
                continue
            arr = np.array(vals)
            mean_cs  = float(arr.mean())
            std_cs   = float(arr.std())
            min_cs   = float(arr.min())
            conf_pct = float((arr < 0).mean() * 100)
            label = f'{pair[0]} ↔ {pair[1]}'
            print(f'  {label:<35}  {mean_cs:>+7.4f}  {std_cs:>6.4f}  {min_cs:>+7.4f}  '
                  f'{conf_pct:>8.1f}%  {len(arr):>5d}')
            group_results[f'{pair[0]}_{pair[1]}'] = {
                'mean': mean_cs, 'std': std_cs, 'min': min_cs,
                'conflict_pct': conf_pct, 'n': len(arr),
            }

        print(f'\n  Gradient norms (mean over {n_batches} batches):')
        print(f'  {"Task":<20}  {"encoder norm":>14}  {"sdf_dec norm":>14}')
        print(f'  {"-"*20}  {"----------":>14}  {"----------":>14}')
        norm_results = {}
        for t in all_task_names:
            enc_norms = norm_records['encoder'].get(t, [])
            sdf_norms = norm_records['sdf_decoder'].get(t, [])
            enc_mean = float(np.mean(enc_norms)) if enc_norms else float('nan')
            sdf_mean = float(np.mean(sdf_norms)) if sdf_norms else float('nan')
            enc_str = f'{enc_mean:.6f}' if not np.isnan(enc_mean) else '      n/a'
            sdf_str = f'{sdf_mean:.6f}' if not np.isnan(sdf_mean) else '      n/a'
            print(f'  {t:<20}  {enc_str:>14}  {sdf_str:>14}')
            norm_results[t] = {'encoder_norm': enc_mean, 'sdf_decoder_norm': sdf_mean}

        results[group] = {'cosine_similarity': group_results, 'grad_norms': norm_results}

    # ── Interpretation guide ──────────────────────────────────────────────────
    print(f'\n{"="*72}')
    print('  Interpretation')
    print(f'{"="*72}')
    print('  cos_sim > 0.5  : strongly aligned (synergistic)')
    print('  cos_sim ~ 0    : orthogonal (no interaction)')
    print('  cos_sim < 0    : conflicting (tasks oppose each other)')
    print('  conflict% > 50 : more often conflicting than not — prime FAMO candidate')
    print('  conflict% > 20 : worth monitoring, may benefit from reweighting')

    if cli.save_json:
        Path(cli.save_json).parent.mkdir(parents=True, exist_ok=True)
        with open(cli.save_json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'\nResults saved to {cli.save_json}')


if __name__ == '__main__':
    main()
