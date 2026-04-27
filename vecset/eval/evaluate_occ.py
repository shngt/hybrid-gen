"""DEPRECATED — use eval/evaluate.py which covers SDF, PC, and Occ in one pass.

Occupancy decoder evaluation.

Pipeline per shape:
  1. Encode surface point cloud → latent
  2. Run occ decoder → [1, 1, R, R, R] logits
  3. Threshold at 0.5 → binary prediction
  4. Compare against GT occ grid from dataset
  5. Compute IoU (and optionally F1 / precision / recall)

Usage:
    python eval/evaluate_occ.py configs/chairs_both_film.yaml \
        resume=output/ae/chairs_both_film/checkpoint-999.pth \
        [--resolution 64] [--split val]
"""

import argparse
import sys
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Volumetric IoU between two binary grids."""
    intersection = (pred & gt).sum()
    union        = (pred | gt).sum()
    return float(intersection) / float(union) if union > 0 else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config',    help='Config yaml path')
    parser.add_argument('overrides', nargs='*', help='dot-notation overrides')
    parser.add_argument('--resolution', type=int, default=64,
                        help='Occ grid resolution (default 64, must match training)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Sigmoid threshold for binary prediction (default 0.5)')
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--max_shapes', type=int, default=None)
    cli = parser.parse_args()

    cfg = load_config(cli.config, cli.overrides if cli.overrides else None)
    device = torch.device(cfg.device)

    if not cfg.resume:
        print('[ERROR] resume= must point to a checkpoint'); sys.exit(1)

    # Fix legacy arch name
    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')

    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, cfg.resume)
    print(f'Loaded checkpoint: {cfg.resume}')

    if model.occ_decoder is None:
        print('[ERROR] This model has no occ_decoder.'); sys.exit(1)

    dataset = ShapeNet(
        split=cli.split,
        sdf_sampling=False,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        dataset_folder=cfg.data.folder,
        augment=False,
        occ_resolution=cli.resolution,
        categories=getattr(cfg.data, 'categories', None),
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=4, drop_last=False)

    print(f'Evaluating {cli.split} split — {len(dataset)} shapes, '
          f'occ grid {cli.resolution}³, threshold={cli.threshold}')

    use_normals = cfg.model.use_normals
    n_eval = min(len(dataset), cli.max_shapes) if cli.max_shapes else len(dataset)
    # If the decoder was trained with SDF-valued occ (occ_loss_type='sdf_l1' or 'sdf_l2'),
    # its channel IS an SDF — classify occupancy via sign, not sigmoid.
    occ_loss_type = getattr(cfg.decoder, 'occ_loss_type', 'bce')

    iou_vals = []
    for i, batch in enumerate(tqdm(loader, total=n_eval)):
        if i >= n_eval:
            break

        surface         = batch[2].to(device)   # [1, pc_size, 3]
        surface_normals = batch[4].to(device)   # [1, pc_size, 3]
        occ_gt          = batch[8]              # [1, R, R, R]  (CPU is fine)

        if occ_gt.numel() == 0:
            continue  # occ grid not present in this sample

        with torch.no_grad():
            latent   = model_encode(model, surface, surface_normals, use_normals)
            occ_out  = model.occ_decoder(latent)   # [1, 1, R, R, R]
            if occ_loss_type in ('sdf_l1', 'sdf_l2'):
                occ_pred = (occ_out <= 0).squeeze().cpu().numpy().astype(bool)
            else:
                occ_pred = (torch.sigmoid(occ_out) > cli.threshold).squeeze().cpu().numpy().astype(bool)

        occ_gt_np = occ_gt.squeeze().numpy().astype(bool)
        iou_vals.append(iou(occ_pred, occ_gt_np))

    arr = np.array(iou_vals)
    results = {
        'n_shapes':   len(arr),
        'iou_mean':   float(arr.mean()),
        'iou_median': float(np.median(arr)),
        'iou_std':    float(arr.std()),
        'threshold':  cli.threshold,
        'resolution': cli.resolution,
        'split':      cli.split,
        'checkpoint': str(cfg.resume),
    }
    print(json.dumps(results, indent=2))

    out_path = Path(cfg.output_dir) / f'eval_occ_r{cli.resolution}_{cli.split}.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'Saved to {out_path}')


if __name__ == '__main__':
    main()
