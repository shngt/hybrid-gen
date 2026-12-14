"""Unified autoencoder evaluation for SDF / PC / Occ decoders.

Runs every reconstruction eval that applies to the checkpoint's active
decoders in a single pass through the val set. Replaces having to call
both eval/evaluate_mesh.py and eval/evaluate_occ.py separately; those
scripts still exist for one-off use.

Per active decoder, writes the same JSON name the dedicated scripts wrote,
so downstream analysis code is unaffected:
    {output_dir}/eval_mesh_r{mesh_resolution}_{split}.json   (sdf active)
    {output_dir}/eval_pc_{split}.json                         (pc  active)
    {output_dir}/eval_occ_r{occ_resolution}_{split}.json     (occ active)

Usage:
    python eval/evaluate.py configs/chairs_both_dcgan.yaml \\
        resume=output/ae/chairs_both_dcgan/checkpoint-999.pth \\
        [--mesh-resolution 256] [--occ-resolution 64] \\
        [--n-points 8192] [--split val] [--only sdf pc]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode
from utils.geometry import query_sdf_grid, extract_mesh, sample_mesh_points, chamfer_l2sq


def _iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = (pred & gt).sum()
    union = (pred | gt).sum()
    return float(inter) / float(union) if union > 0 else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config',      help='Config yaml path')
    parser.add_argument('overrides',   nargs='*', help='dot-notation overrides')
    parser.add_argument('--mesh-resolution', type=int, default=256,
                        help='Marching-cubes grid resolution for SDF eval')
    parser.add_argument('--occ-resolution',  type=int, default=64,
                        help='Occ grid resolution (must match training)')
    parser.add_argument('--occ-threshold',   type=float, default=0.5)
    parser.add_argument('--n-points',        type=int, default=8192,
                        help='Surface points sampled for Chamfer')
    parser.add_argument('--split',           default='val', choices=['train', 'val'])
    parser.add_argument('--val-csv',         default=None,
                        help='Explicit split CSV; overrides cfg.data.{split}_csv and the default')
    parser.add_argument('--max-shapes',      type=int, default=None)
    parser.add_argument('--only', nargs='+', choices=['sdf', 'pc', 'occ', 'convonet'], default=None,
                        help='Restrict to a subset of decoders (default: all applicable)')
    parser.add_argument('--convonet-n-input', type=int, default=3000,
                        help='Surface points fed to ConvONet encoder (matches training)')
    parser.add_argument('--convonet-input-noise', type=float, default=0.005,
                        help='Gaussian σ added to ConvONet inputs (matches training)')
    parser.add_argument('--convonet-resolution', type=int, default=64,
                        help='Resolution of voxel grid for ConvONet IoU evaluation')
    parser.add_argument('--convonet-chunk', type=int, default=32768,
                        help='Query chunk size for ConvONet voxel-grid eval')
    parser.add_argument('--sdf-chunk', type=int, default=100_000,
                        help='Points per SDF decoder forward pass (default 100k)')
    cli = parser.parse_args()

    cfg = load_config(cli.config, cli.overrides if cli.overrides else None)
    device = torch.device(cfg.device)

    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')

    # Checkpoint resolution priority:
    #   1. Explicit resume= override on the CLI
    #   2. output_dir/checkpoint-999.pth (final trained result — avoids using the
    #      config's resume= which for resumed runs points to the *starting* checkpoint)
    #   3. cfg.resume as written in the config file
    explicit_resume = next((o for o in (cli.overrides or []) if o.startswith('resume=')), None)
    if explicit_resume:
        ckpt_path = explicit_resume.split('=', 1)[1]
    elif cfg.output_dir and (Path(cfg.output_dir) / 'checkpoint-999.pth').exists():
        ckpt_path = str(Path(cfg.output_dir) / 'checkpoint-999.pth')
    elif cfg.resume:
        ckpt_path = cfg.resume
    else:
        print('[ERROR] No checkpoint found: pass resume=<path> or ensure output_dir/checkpoint-999.pth exists')
        sys.exit(1)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, ckpt_path)
    print(f'Loaded checkpoint: {ckpt_path}')

    active = set(cfg.decoder.active)
    use_normals = cfg.model.use_normals
    # When the occ decoder was trained with SDF-valued targets, its channel IS an SDF —
    # classify via sign, not sigmoid.
    # sdf_l1 and sdf_l2 both reinterpret the occ channel as a signed distance,
    # so occupancy classification is sign-based (not sigmoid).
    occ_loss_type = getattr(cfg.decoder, 'occ_loss_type', 'bce')

    has_pc  = hasattr(model, 'pc_decoder')  and model.pc_decoder  is not None
    has_occ = hasattr(model, 'occ_decoder') and model.occ_decoder is not None
    has_convonet = hasattr(model, 'convonet') and model.convonet is not None
    eval_sdf = 'sdf' in active
    eval_pc  = 'pc'  in active and has_pc
    eval_occ = 'occ' in active and has_occ
    eval_convonet = 'convonet' in active and has_convonet

    if cli.only is not None:
        restrict = set(cli.only)
        eval_sdf = eval_sdf and 'sdf' in restrict
        eval_pc  = eval_pc  and 'pc'  in restrict
        eval_occ = eval_occ and 'occ' in restrict
        eval_convonet = eval_convonet and 'convonet' in restrict

    if not (eval_sdf or eval_pc or eval_occ or eval_convonet):
        print('[ERROR] No applicable decoder to evaluate '
              f'(active={sorted(active)}, only={cli.only}).'); sys.exit(1)

    print(f'Will evaluate: sdf={eval_sdf} pc={eval_pc} occ={eval_occ} convonet={eval_convonet}')

    # ── Dataset ───────────────────────────────────────────────────────────────
    # ConvONet eval needs occ_grid_R for IoU reference at the same resolution.
    needs_occ_grid = eval_occ or eval_convonet
    dataset_occ_res = (cli.convonet_resolution if eval_convonet else
                       (cli.occ_resolution if eval_occ else 0))
    # Respect the config's split CSV (and an optional CLI override) instead of
    # silently defaulting to <folder>/shapenet_{split}.csv — needed to eval on a
    # specific held-out set (e.g. a common-clean split shared across models).
    csv_path = cli.val_csv or getattr(cfg.data, f'{cli.split}_csv', None)
    dataset = ShapeNet(
        split=cli.split,
        sdf_sampling=False,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cli.n_points,
        dataset_folder=cfg.data.folder,
        csv_path=csv_path,
        augment=False,
        occ_resolution=dataset_occ_res,
        categories=getattr(cfg.data, 'categories', None),
    )
    print(f'Eval split CSV: {csv_path or "(default) " + cfg.data.folder + "/shapenet_" + cli.split + ".csv"}')
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=4, drop_last=False,
    )

    n_eval = min(len(dataset), cli.max_shapes) if cli.max_shapes else len(dataset)
    print(f'Evaluating {cli.split} split — {n_eval}/{len(dataset)} shapes')

    # ── Evaluate ──────────────────────────────────────────────────────────────
    sdf_chamfer_vals = []
    pc_chamfer_vals  = []
    occ_iou_vals     = []
    convonet_iou_vals = []
    n_skipped_mesh   = 0

    # Pre-build voxel-center query grid in [-1, 1]^3 for ConvONet IoU.
    convonet_query_grid = None
    if eval_convonet:
        R = cli.convonet_resolution
        coords = torch.linspace(-1.0, 1.0, R, device=device)
        xx, yy, zz = torch.meshgrid(coords, coords, coords, indexing='ij')
        convonet_query_grid = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
        real_model = model.module if hasattr(model, 'module') else model
        convonet_branch = real_model.convonet

    for i, batch in enumerate(tqdm(loader, total=n_eval)):
        if i >= n_eval:
            break

        # batch = (points, sdf, surface, gt_pc, surface_normals, gt_normals, label, path, occ_gt)
        surface         = batch[2].to(device)   # [1, pc_size, 3]
        gt_pc           = batch[3].numpy()[0]   # [n_points, 3]
        surface_normals = batch[4].to(device)   # [1, pc_size, 3]
        occ_gt          = batch[8]              # [1, R, R, R] or empty

        with torch.no_grad():
            latent = model_encode(model, surface, surface_normals, use_normals)

            if eval_pc:
                pc_out   = model.pc_decoder(latent).squeeze(0).detach().cpu()
                pred_pts = pc_out[:, :3].numpy()  # drop normals if surfel
                pc_chamfer_vals.append(chamfer_l2sq(pred_pts, gt_pc))

            if eval_occ and occ_gt.numel() > 0:
                occ_out  = model.occ_decoder(latent)                  # [1,1,R,R,R]
                if occ_loss_type in ('sdf_l1', 'sdf_l2'):
                    occ_pred = (occ_out <= 0).squeeze().cpu().numpy().astype(bool)
                else:
                    occ_pred = (torch.sigmoid(occ_out) > cli.occ_threshold) \
                        .squeeze().cpu().numpy().astype(bool)
                occ_iou_vals.append(_iou(
                    occ_pred, occ_gt.squeeze().numpy().astype(bool)))

            if eval_convonet and occ_gt.numel() > 0:
                # ConvONet uses its own LocalPoolPointnet on a separate input
                # (3000 surface pts + Gaussian σ). Encode once, then query at
                # every voxel center of the [-1,1]^3 grid (chunked).
                B = surface.shape[0]
                idx = torch.randperm(surface.shape[1], device=device)[:cli.convonet_n_input]
                cn_inp = surface[:, idx, :3]
                if cli.convonet_input_noise > 0:
                    cn_inp = cn_inp + torch.randn_like(cn_inp) * cli.convonet_input_noise
                planes = convonet_branch.encode(cn_inp)
                R = cli.convonet_resolution
                logits_flat = torch.empty(B, R * R * R, device=device)
                Q = convonet_query_grid.shape[0]
                for s in range(0, Q, cli.convonet_chunk):
                    q_chunk = convonet_query_grid[s:s + cli.convonet_chunk].unsqueeze(0).expand(B, -1, -1)
                    logits_flat[:, s:s + cli.convonet_chunk] = convonet_branch.decode(q_chunk, planes)
                cn_pred = (logits_flat[0].view(R, R, R) > 0).cpu().numpy().astype(bool)
                convonet_iou_vals.append(_iou(
                    cn_pred, occ_gt.squeeze().numpy().astype(bool)))

            if eval_sdf:
                sdf_vol = query_sdf_grid(model, latent, cli.mesh_resolution, device,
                                         chunk=cli.sdf_chunk)
                mesh    = extract_mesh(sdf_vol, cli.mesh_resolution)
                if mesh is None or len(mesh.faces) == 0:
                    n_skipped_mesh += 1
                else:
                    pred_pts = sample_mesh_points(mesh, cli.n_points)
                    sdf_chamfer_vals.append(chamfer_l2sq(pred_pts, gt_pc))

    # ── Report ────────────────────────────────────────────────────────────────
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Derive epoch suffix from checkpoint filename: checkpoint-500.pth → _ep500.
    # checkpoint-999.pth keeps no suffix so existing downstream code is unaffected.
    import re as _re
    _ckpt_stem = Path(ckpt_path).stem  # e.g. "checkpoint-500"
    _m = _re.search(r'checkpoint-(\d+)$', _ckpt_stem)
    _ep = int(_m.group(1)) if _m else None
    _ep_suffix = f'_ep{_ep}' if (_ep is not None and _ep != 999) else ''

    def _dump(name, payload):
        path = out_dir / name
        with open(path, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f'Saved {path}')
        print(json.dumps(payload, indent=2))

    if eval_sdf:
        arr = np.array(sdf_chamfer_vals) if sdf_chamfer_vals else np.array([])
        _dump(f'eval_mesh_r{cli.mesh_resolution}_{cli.split}{_ep_suffix}.json', {
            'decoder_mode':   'sdf',
            'n_shapes':       int(arr.size),
            'n_skipped':      n_skipped_mesh,
            'chamfer_mean':   float(arr.mean()) if arr.size else None,
            'chamfer_median': float(np.median(arr)) if arr.size else None,
            'chamfer_std':    float(arr.std()) if arr.size else None,
            'resolution':     cli.mesh_resolution,
            'n_points':       cli.n_points,
            'split':          cli.split,
            'epoch':          _ep,
            'checkpoint':     str(ckpt_path),
        })

    if eval_pc and pc_chamfer_vals:
        arr = np.array(pc_chamfer_vals)
        _dump(f'eval_pc_{cli.split}{_ep_suffix}.json', {
            'decoder_mode':   'pc',
            'n_shapes':       len(arr),
            'n_skipped':      0,
            'chamfer_mean':   float(arr.mean()),
            'chamfer_median': float(np.median(arr)),
            'chamfer_std':    float(arr.std()),
            'n_points':       cli.n_points,
            'split':          cli.split,
            'epoch':          _ep,
            'checkpoint':     str(ckpt_path),
        })

    if eval_occ and occ_iou_vals:
        arr = np.array(occ_iou_vals)
        _dump(f'eval_occ_r{cli.occ_resolution}_{cli.split}{_ep_suffix}.json', {
            'n_shapes':   len(arr),
            'iou_mean':   float(arr.mean()),
            'iou_median': float(np.median(arr)),
            'iou_std':    float(arr.std()),
            'threshold':  cli.occ_threshold,
            'resolution': cli.occ_resolution,
            'split':      cli.split,
            'epoch':      _ep,
            'checkpoint': str(ckpt_path),
        })

    if eval_convonet and convonet_iou_vals:
        arr = np.array(convonet_iou_vals)
        _dump(f'eval_convonet_r{cli.convonet_resolution}_{cli.split}{_ep_suffix}.json', {
            'decoder_mode':   'convonet',
            'n_shapes':       len(arr),
            'iou_mean':       float(arr.mean()),
            'iou_median':     float(np.median(arr)),
            'iou_std':        float(arr.std()),
            'resolution':     cli.convonet_resolution,
            'n_input':        cli.convonet_n_input,
            'input_noise':    cli.convonet_input_noise,
            'split':          cli.split,
            'epoch':          _ep,
            'checkpoint':     str(ckpt_path),
        })


if __name__ == '__main__':
    main()
