"""Diagnose systematic SDF failure patterns across runs.

For each run, per shape:
  - fraction of negative SDF voxels (volume proxy: >0.5 → expanding, <0.5 → contracting)
  - mesh bounding-box diagonal (size proxy)
  - Chamfer distance to GT (failure severity)
  - whether MC produced a mesh at all

Usage:
    python eval/diagnose_sdf_failures.py \
        --runs chairs_both_dcgan \
                chairs_both_dcgan_cons500_occmargin500_wt1.0 \
                chairs_both_dcgan_cons500_occcons500_wt1.0 \
        [--resolution 64] [--max_shapes 50] [--out output/ae/analysis/sdf_diagnosis.csv]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import models as model_registry  # noqa: F401 — registers model classes
from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode, is_vecset
from utils.geometry import build_grid, query_sdf_grid, extract_mesh, sample_mesh_points, chamfer_l2sq


def bbox_diagonal(pts: np.ndarray) -> float:
    return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))


def diagnose_run(run_name: str, resolution: int, max_shapes: int,
                 dataset: ShapeNet, device: torch.device,
                 ckpt_epoch: int = 999) -> list[dict]:
    out_dir = Path("output/ae") / run_name
    config_path = out_dir / "config.yaml"
    ckpt_path   = out_dir / f"checkpoint-{ckpt_epoch}.pth"

    if not config_path.exists() or not ckpt_path.exists():
        print(f"[SKIP] {run_name}@{ckpt_epoch}: missing config or checkpoint ({ckpt_path})")
        return []

    cfg = load_config(str(config_path))
    cfg.resume = str(ckpt_path)

    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')

    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, cfg.resume)

    use_normals = cfg.model.use_normals
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=4, drop_last=False)

    n_eval = min(len(dataset), max_shapes) if max_shapes else len(dataset)
    rows = []

    for i, batch in enumerate(tqdm(loader, total=n_eval, desc=run_name)):
        if i >= n_eval:
            break

        shape_path = batch[7][0]
        shape_id   = Path(shape_path).stem

        surface         = batch[2].to(device)
        gt_pc           = batch[3].numpy()[0]
        surface_normals = batch[4].to(device)

        with torch.no_grad():
            latent  = model_encode(model, surface, surface_normals, use_normals)
            sdf_vol = query_sdf_grid(model, latent, resolution, device)

        neg_frac = float((sdf_vol < 0).mean())

        mesh = extract_mesh(sdf_vol, resolution)
        if mesh is None or len(mesh.faces) == 0:
            rows.append(dict(run=run_name, ckpt_epoch=ckpt_epoch, shape_id=shape_id,
                             neg_frac=neg_frac, bbox_diag=float('nan'),
                             chamfer=float('nan'), mesh_ok=False))
            continue

        pred_pts  = sample_mesh_points(mesh, 8192)
        cd        = chamfer_l2sq(pred_pts, gt_pc)
        bbox_diag = bbox_diagonal(pred_pts)

        rows.append(dict(run=run_name, ckpt_epoch=ckpt_epoch, shape_id=shape_id,
                         neg_frac=neg_frac, bbox_diag=bbox_diag,
                         chamfer=cd, mesh_ok=True))

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True,
                        help='AE run names under output/ae/ (baseline first)')
    parser.add_argument('--resolution', type=int, default=64,
                        help='SDF grid resolution (64 is fast, 256 is accurate)')
    parser.add_argument('--max_shapes', type=int, default=None,
                        help='Cap number of val shapes (default: all)')
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--ckpt-epochs', type=int, nargs='+', default=[999],
                        help='Checkpoint epochs to evaluate (one or more); '
                             'expands to checkpoint-{N}.pth per --runs entry')
    parser.add_argument('--out', default='output/ae/analysis/sdf_diagnosis.csv')
    cli = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load dataset config from first run to get data folder etc.
    first_cfg = load_config(f"output/ae/{cli.runs[0]}/config.yaml")
    dataset = ShapeNet(
        split=cli.split,
        sdf_sampling=False,
        surface_sampling=True,
        surface_size=first_cfg.model.point_cloud_size,
        gt_pc_size=8192,
        dataset_folder=first_cfg.data.folder,
        augment=False,
        categories=getattr(first_cfg.data, 'categories', None),
    )

    n_shapes = min(len(dataset), cli.max_shapes) if cli.max_shapes else len(dataset)
    print(f"Dataset: {len(dataset)} shapes, evaluating {n_shapes}, res={cli.resolution}")

    all_rows = []
    for run in cli.runs:
        for epoch in cli.ckpt_epochs:
            rows = diagnose_run(run, cli.resolution, cli.max_shapes, dataset,
                                device, ckpt_epoch=epoch)
            all_rows.extend(rows)

    Path(cli.out).parent.mkdir(parents=True, exist_ok=True)
    with open(cli.out, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['run', 'ckpt_epoch', 'shape_id',
                                               'neg_frac', 'bbox_diag',
                                               'chamfer', 'mesh_ok'])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nSaved {len(all_rows)} rows → {cli.out}")

    # Print summary per (run, epoch)
    print("\n── Summary ──────────────────────────────────────────────────────")
    print(f"{'run@epoch':<60} {'n':>4} {'skip':>4}  {'neg_frac':>9}  {'bbox_diag':>9}  {'CD mean':>8}  {'CD p99':>8}")
    from itertools import groupby
    key = lambda r: (r['run'], r['ckpt_epoch'])
    for (run, epoch), group in groupby(sorted(all_rows, key=key), key=key):
        g = list(group)
        ok = [r for r in g if r['mesh_ok']]
        skip = len(g) - len(ok)
        label = f"{run}@{epoch}"
        if not ok:
            print(f"{label:<60} {'N/A':>4} {skip:>4}")
            continue
        nf  = np.array([r['neg_frac'] for r in ok])
        bd  = np.array([r['bbox_diag'] for r in ok])
        cd  = np.array([r['chamfer']   for r in ok])
        print(f"{label:<60} {len(ok):>4} {skip:>4}  "
              f"{nf.mean():>8.3f}±{nf.std():.3f}  "
              f"{bd.mean():>8.3f}±{bd.std():.3f}  "
              f"{cd.mean()*1e3:>7.2f}  "
              f"{np.percentile(cd, 99)*1e3:>7.2f}")


if __name__ == '__main__':
    main()
