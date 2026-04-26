"""DEPRECATED — use eval/evaluate.py which covers SDF, PC, and Occ in one pass.

Mesh-based evaluation for SDF autoencoder.

Pipeline per shape:
  1. Encode surface point cloud → latent
  2. Query SDF decoder on a dense NxNxN grid
  3. Run marching cubes → triangle mesh
  4. Sample points from the mesh surface
  5. Compute bidirectional Chamfer distance to GT surface points

Usage:
    python eval/evaluate_mesh.py configs/pointnet_both.yaml \
        data.folder=/path/to/shapenet_npz \
        resume=output/ae/pointnet_both/checkpoint-499.pth \
        [--resolution 64] [--n_points 8192] [--split val]
"""

import argparse
import re
import sys
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import models as model_registry
from utils.config import load_config, save_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, is_vecset, encode as model_encode, decode_sdf
from utils.geometry import build_grid, query_sdf_grid, extract_mesh, sample_mesh_points, chamfer_l2sq


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config',      help='Config yaml path')
    parser.add_argument('overrides',   nargs='*', help='dot-notation overrides')
    parser.add_argument('--resolution', type=int, default=256, help='Grid resolution (default 256)')
    parser.add_argument('--n_points',   type=int, default=8192, help='Points sampled from mesh')
    parser.add_argument('--split',      default='val', choices=['train', 'val'])
    parser.add_argument('--max_shapes', type=int, default=None, help='Limit shapes evaluated')
    cli = parser.parse_args()

    cfg = load_config(cli.config, cli.overrides if cli.overrides else None)
    device = torch.device(cfg.device)

    # ── Model ─────────────────────────────────────────────────────────────────
    # Prefer the latest numbered checkpoint in output_dir over the resume field,
    # so evaluating a finished run doesn't accidentally load its starting checkpoint.
    def _find_checkpoint(output_dir, resume):
        numbered = []
        for p in Path(output_dir).glob('checkpoint-*.pth'):
            m = re.search(r'checkpoint-(\d+)\.pth$', p.name)
            if m:
                numbered.append((int(m.group(1)), str(p)))
        if numbered:
            return max(numbered)[1]
        if resume:
            return resume
        print("[ERROR] No checkpoint found in output_dir and resume is not set"); sys.exit(1)

    ckpt_path = _find_checkpoint(cfg.output_dir, getattr(cfg, 'resume', None))

    # Fix legacy arch name
    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')

    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, ckpt_path)
    print(f"Loaded checkpoint: {ckpt_path}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = ShapeNet(
        split=cli.split,
        sdf_sampling=False,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cli.n_points,
        dataset_folder=cfg.data.folder,
        augment=False,
        categories=getattr(cfg.data, 'categories', None),
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=4, drop_last=False)

    print(f"Evaluating {cli.split} split — {len(dataset)} shapes, "
          f"grid {cli.resolution}^3, {cli.n_points} surface pts")

    active       = set(cfg.decoder.active)
    use_normals  = cfg.model.use_normals
    print(f"Active decoders: {sorted(active)}, use_normals: {use_normals}")

    # ── Determine which decoders to evaluate ─────────────────────────────────
    has_pc   = hasattr(model, 'pc_decoder') and model.pc_decoder is not None
    eval_sdf = 'sdf' in active
    eval_pc  = 'pc' in active and has_pc

    if eval_sdf:
        print(f"SDF: marching cubes at resolution {cli.resolution}^3")
    if eval_pc:
        print(f"PC: evaluating point cloud decoder directly")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    sdf_chamfer_vals = []
    pc_chamfer_vals  = []
    skipped = 0
    n_eval = min(len(dataset), cli.max_shapes) if cli.max_shapes else len(dataset)

    for i, batch in enumerate(tqdm(loader, total=n_eval)):
        if i >= n_eval:
            break

        # batch = (points, sdf, surface, gt_pc, surface_normals, gt_normals, label, path)
        surface = batch[2].to(device)   # [1, pc_size, 3]
        gt_pc   = batch[3].numpy()[0]   # [n_points, 3]
        surface_normals = batch[4].to(device)  # [1, pc_size, 3]

        with torch.no_grad():
            latent = model_encode(model, surface, surface_normals, use_normals)

        # PC decoder evaluation
        if eval_pc:
            pc_out = model.pc_decoder(latent).squeeze(0).detach().cpu()
            pred_pts = pc_out[:, :3].numpy()  # [n_points, 3] (drop normals if surfel)
            pc_chamfer_vals.append(chamfer_l2sq(pred_pts, gt_pc))

        # SDF decoder evaluation (marching cubes)
        if eval_sdf:
            sdf_vol = query_sdf_grid(model, latent, cli.resolution, device)
            mesh    = extract_mesh(sdf_vol, cli.resolution)

            if mesh is None or len(mesh.faces) == 0:
                skipped += 1
                continue

            pred_pts = sample_mesh_points(mesh, cli.n_points)
            sdf_chamfer_vals.append(chamfer_l2sq(pred_pts, gt_pc))

    # ── Report ────────────────────────────────────────────────────────────────
    def _report(arr, mode_label, suffix):
        if not arr:
            print(f"No valid shapes for {mode_label}."); return
        arr = np.array(arr)
        results = {
            'decoder_mode': mode_label,
            'n_shapes':     len(arr),
            'n_skipped':    skipped if 'mesh' in suffix else 0,
            'chamfer_mean': float(arr.mean()),
            'chamfer_median': float(np.median(arr)),
            'chamfer_std':  float(arr.std()),
            'resolution':   cli.resolution,
            'n_points':     cli.n_points,
            'split':        cli.split,
            'checkpoint':   ckpt_path,
        }
        print(json.dumps(results, indent=2))
        out_path = Path(cfg.output_dir) / f'eval_{suffix}_{cli.split}.json'
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Saved to {out_path}")

    if eval_sdf:
        _report(sdf_chamfer_vals, 'sdf', f'mesh_r{cli.resolution}')
    if eval_pc:
        _report(pc_chamfer_vals, 'pc', 'pc')


if __name__ == '__main__':
    main()
