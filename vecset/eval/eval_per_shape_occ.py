"""Per-shape occ IoU computation for paired analysis (Tests 1 & 2).

Usage:
    python eval/eval_per_shape_occ.py \
        --config1 configs/chairs_occ_only_dcgan.yaml \
        --ckpt1   output/ae/chairs_occ_only_dcgan/checkpoint-999.pth \
        --label1  occ_only \
        --config2 configs/diag_freeze_enc_triplet.yaml \
        --ckpt2   output/ae/diag_freeze_enc_triplet/checkpoint-250.pth \
        --label2  freeze_enc_ep250 \
        --output  output/ae/analysis/test1_paired.json
"""

import argparse
import json
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode


def _iou(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = (pred & gt).sum()
    union = (pred | gt).sum()
    return float(inter) / float(union) if union > 0 else 1.0


def compute_per_shape_iou(cfg, ckpt_path, device):
    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, ckpt_path)

    dataset = ShapeNet(
        split='val',
        sdf_sampling=False, sdf_size=0,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=getattr(cfg.decoder, 'gt_pc_size', 8192),
        dataset_folder=cfg.data.folder,
        csv_path=cfg.data.val_csv,
        augment=False,
        occ_resolution=getattr(cfg.decoder, 'voxel_resolution', 64),
    )

    ious, paths = [], []
    use_normals = cfg.model.use_normals
    res = getattr(cfg.decoder, 'voxel_resolution', 64)

    with torch.no_grad():
        for item in tqdm(dataset, desc=f'Evaluating {Path(ckpt_path).name}'):
            _, _, surface, _, surface_normals, _, path, _, occ_gt = item
            surface = surface.unsqueeze(0).to(device)
            surface_normals = surface_normals.unsqueeze(0).to(device) if use_normals else None

            latent = model_encode(model, surface, surface_normals, use_normals)
            logits = model.occ_decoder(latent)          # [1, 1, R, R, R]
            pred = (logits.squeeze().cpu().numpy() > 0).astype(bool)
            gt   = (occ_gt.numpy() > 0.5).astype(bool)

            # ensure same shape
            if pred.shape != gt.shape:
                import skimage.transform as ski
                pred = ski.resize(pred.astype(float), gt.shape, order=0) > 0.5

            ious.append(_iou(pred, gt))
            paths.append(str(path))

    return np.array(ious), paths


def paired_analysis(ious1, ious2, label1, label2):
    diff = ious2 - ious1  # positive = probe better
    q20 = np.percentile(ious1, 20)
    q80 = np.percentile(ious1, 80)
    worst_mask = ious1 <= q20
    best_mask  = ious1 >= q80

    results = {
        f'{label1}_mean':   float(ious1.mean()),
        f'{label1}_median': float(np.median(ious1)),
        f'{label2}_mean':   float(ious2.mean()),
        f'{label2}_median': float(np.median(ious2)),
        'diff_mean':        float(diff.mean()),
        'diff_median':      float(np.median(diff)),
        'diff_std':         float(diff.std()),
        'frac_probe_better':       float((diff > 0).mean()),
        'frac_probe_within_0.01':  float((diff > -0.01).mean()),
        'diff_mean_worst_quintile': float(diff[worst_mask].mean()),
        'diff_mean_best_quintile':  float(diff[best_mask].mean()),
        f'{label1}_worst_q20_threshold': float(q20),
        f'{label1}_best_q80_threshold':  float(q80),
    }

    # histogram buckets
    bins = np.arange(-0.5, 0.55, 0.1)
    hist, edges = np.histogram(diff, bins=bins)
    results['diff_histogram'] = {
        f'[{edges[i]:.1f},{edges[i+1]:.1f})': int(hist[i])
        for i in range(len(hist))
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config1', required=True)
    parser.add_argument('--ckpt1',   required=True)
    parser.add_argument('--label1',  default='model1')
    parser.add_argument('--config2', required=True)
    parser.add_argument('--ckpt2',   required=True)
    parser.add_argument('--label2',  default='model2')
    parser.add_argument('--output',  required=True)
    parser.add_argument('--device',  default='cuda')
    args = parser.parse_args()

    device = torch.device(args.device)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    cfg1 = load_config(args.config1)
    cfg2 = load_config(args.config2)

    print(f'\n=== {args.label1} ===')
    ious1, paths = compute_per_shape_iou(cfg1, args.ckpt1, device)

    print(f'\n=== {args.label2} ===')
    ious2, _     = compute_per_shape_iou(cfg2, args.ckpt2, device)

    analysis = paired_analysis(ious1, ious2, args.label1, args.label2)
    analysis['per_shape'] = [
        {'path': p, args.label1: float(i1), args.label2: float(i2), 'diff': float(i2-i1)}
        for p, i1, i2 in zip(paths, ious1, ious2)
    ]

    with open(args.output, 'w') as f:
        json.dump(analysis, f, indent=2)

    print(f'\nSaved {args.output}')
    print(json.dumps({k: v for k, v in analysis.items() if k != 'per_shape'}, indent=2))


if __name__ == '__main__':
    main()
