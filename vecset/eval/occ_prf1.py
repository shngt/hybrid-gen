"""Per-shape Precision/Recall/F1/IoU for the occupancy decoder, two runs side-by-side."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import models as model_registry  # noqa: F401 — registers model classes
from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode


def conf_counts(pred: np.ndarray, gt: np.ndarray):
    p = pred.astype(bool); g = gt.astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    tn = int(np.logical_and(~p, ~g).sum())
    return tp, fp, fn, tn


def per_shape_prf1(tp, fp, fn):
    prec = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    rec  = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else float('nan')
    iou  = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float('nan')
    return prec, rec, f1, iou


def evaluate_run(run_dir: Path, threshold: float, max_shapes: int | None,
                 device: torch.device) -> dict:
    cfg = load_config(str(run_dir / 'config.yaml'))
    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')
    ckpt = run_dir / 'checkpoint-999.pth'
    cfg.resume = str(ckpt)

    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, str(ckpt))
    use_normals = cfg.model.use_normals

    occ_res = int(getattr(cfg.decoder, 'voxel_resolution', 64) or 64)
    dataset = ShapeNet(
        split='val', sdf_sampling=False, surface_sampling=True,
        surface_size=cfg.model.point_cloud_size, gt_pc_size=8192,
        dataset_folder=cfg.data.folder, augment=False,
        occ_resolution=occ_res,
        categories=getattr(cfg.data, 'categories', None),
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    occ_loss_type = getattr(cfg.decoder, 'occ_loss_type', 'bce')

    n = 0
    rows = []
    micro_tp = micro_fp = micro_fn = 0
    for i, batch in enumerate(loader):
        if max_shapes and i >= max_shapes:
            break
        surface         = batch[2].to(device)
        surface_normals = batch[4].to(device)
        occ_gt          = batch[8]
        if occ_gt.numel() == 0:
            continue
        with torch.no_grad():
            latent = model_encode(model, surface, surface_normals, use_normals)
            occ_out = model.occ_decoder(latent)
            if occ_loss_type in ('sdf_l1', 'sdf_l2'):
                pred = (occ_out <= 0).squeeze().cpu().numpy().astype(bool)
            else:
                pred = (torch.sigmoid(occ_out) > threshold).squeeze().cpu().numpy().astype(bool)
        gt = occ_gt.squeeze().numpy().astype(bool)

        tp, fp, fn, tn = conf_counts(pred, gt)
        micro_tp += tp; micro_fp += fp; micro_fn += fn
        rows.append(per_shape_prf1(tp, fp, fn))
        n += 1
        if (n % 50) == 0:
            print(f"  {run_dir.name}: {n}/{len(dataset)}", flush=True)

    arr = np.array(rows, dtype=np.float64)  # [N, 4] = (P, R, F1, IoU)
    macro = {k: float(np.nanmean(arr[:, i])) for i, k in enumerate(['prec', 'rec', 'f1', 'iou'])}
    macro_med = {k: float(np.nanmedian(arr[:, i])) for i, k in enumerate(['prec', 'rec', 'f1', 'iou'])}
    micro_prec = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else float('nan')
    micro_rec  = micro_tp / (micro_tp + micro_fn) if (micro_tp + micro_fn) > 0 else float('nan')
    micro_f1   = 2 * micro_prec * micro_rec / (micro_prec + micro_rec) \
                 if (micro_prec + micro_rec) > 0 else float('nan')
    micro_iou  = micro_tp / (micro_tp + micro_fp + micro_fn) \
                 if (micro_tp + micro_fp + micro_fn) > 0 else float('nan')

    return dict(
        run=run_dir.name, n_shapes=n, threshold=threshold,
        macro_mean=macro, macro_median=macro_med,
        micro=dict(prec=micro_prec, rec=micro_rec, f1=micro_f1, iou=micro_iou),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True,
                        help='Run dir names under output/ae/')
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--max-shapes', type=int, default=None)
    parser.add_argument('--out', default='output/ae/analysis/occ_prf1.json')
    cli = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    results = []
    for run in cli.runs:
        run_dir = Path('output/ae') / run
        print(f"\n=== {run} ===", flush=True)
        results.append(evaluate_run(run_dir, cli.threshold, cli.max_shapes, device))

    Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
    with open(cli.out, 'w') as f:
        json.dump(results, f, indent=2)

    print()
    print(f"{'run':<40} {'n':>4}  {'P_mac':>6} {'R_mac':>6} {'F1_mac':>6} {'IoU_mac':>7} | "
          f"{'P_mic':>6} {'R_mic':>6} {'F1_mic':>6} {'IoU_mic':>7}")
    for r in results:
        m = r['macro_mean']; mi = r['micro']
        print(f"{r['run']:<40} {r['n_shapes']:>4}  "
              f"{m['prec']:>6.3f} {m['rec']:>6.3f} {m['f1']:>6.3f} {m['iou']:>7.3f} | "
              f"{mi['prec']:>6.3f} {mi['rec']:>6.3f} {mi['f1']:>6.3f} {mi['iou']:>7.3f}")


if __name__ == '__main__':
    main()
