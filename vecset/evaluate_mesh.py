"""Mesh-based evaluation for SDF autoencoder.

Pipeline per shape:
  1. Encode surface point cloud → latent
  2. Query SDF decoder on a dense NxNxN grid
  3. Run marching cubes → triangle mesh
  4. Sample points from the mesh surface
  5. Compute bidirectional Chamfer distance to GT surface points

Usage:
    python evaluate_mesh.py configs/pointnet_both.yaml \
        data.folder=/path/to/shapenet_npz \
        resume=output/ae/pointnet_both/checkpoint-499.pth \
        [--resolution 64] [--n_points 8192] [--split val]
"""

import argparse
import sys
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
import models as model_registry
from utils.config import load_config, save_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, is_vecset, encode as model_encode, decode_sdf
import utils.misc as misc


# ── Helpers ────────────────────────────────────────────────────────────────────

def build_grid(resolution: int, device: torch.device) -> torch.Tensor:
    """Return [N^3, 3] query grid spanning [-1, 1]^3."""
    lin = torch.linspace(-1.0, 1.0, resolution, device=device)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)
    return grid.reshape(-1, 3)


def query_sdf_grid(model, latent: torch.Tensor, resolution: int,
                   device: torch.device, chunk: int = 100_000) -> np.ndarray:
    """Query model SDF decoder on a dense grid; returns [N, N, N] numpy array.

    latent: [1, D] for PointNet or [1, M, D] for VecSet (batched).
    """
    grid_pts = build_grid(resolution, device)   # [N^3, 3]
    sdf_vals = []
    with torch.no_grad():
        for i in range(0, grid_pts.shape[0], chunk):
            q = grid_pts[i:i+chunk].unsqueeze(0)          # [1, chunk, 3]
            sdf_vals.append(decode_sdf(model, latent, q).squeeze(0))
    sdf = torch.cat(sdf_vals).reshape(resolution, resolution, resolution)
    return sdf.cpu().numpy()


def extract_mesh(sdf_vol: np.ndarray, resolution: int) -> trimesh.Trimesh:
    """Run marching cubes on SDF volume; rescale verts to [-1, 1]^3.

    Keeps only the largest connected component to remove floaters.
    """
    if sdf_vol.min() >= 0 or sdf_vol.max() <= 0:
        return None   # no zero crossing — skip degenerate shapes
    verts, faces, _, _ = marching_cubes(sdf_vol, level=0.0)
    # voxel index → world coordinate in [-1, 1]
    verts = verts / (resolution - 1) * 2.0 - 1.0
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    # Keep largest connected component
    components = mesh.split(only_watertight=False)
    if len(components) > 1:
        mesh = max(components, key=lambda m: len(m.faces))
    return mesh


def sample_mesh_points(mesh: trimesh.Trimesh, n: int) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    return pts.astype(np.float32)


def chamfer(pred: np.ndarray, gt: np.ndarray) -> float:
    """Bidirectional Chamfer distance, L2² × 10³ — matches DeepSDF reporting convention."""
    pred_t = torch.from_numpy(pred).float().unsqueeze(0)   # [1, N, 3]
    gt_t   = torch.from_numpy(gt).float().unsqueeze(0)     # [1, M, 3]
    dist   = torch.cdist(pred_t, gt_t)                     # [1, N, M]  (L2 distances)
    cd_l2sq = (dist.min(2)[0].pow(2).mean() + dist.min(1)[0].pow(2).mean()).item()
    return cd_l2sq * 1e3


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
    if not cfg.resume:
        print("[ERROR] --resume / resume= must point to a checkpoint"); sys.exit(1)

    # Fix legacy arch name
    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')

    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, cfg.resume)
    print(f"Loaded checkpoint: {cfg.resume}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = ShapeNet(
        split=cli.split,
        sdf_sampling=False,
        surface_sampling=True, surface_size=cfg.model.point_cloud_size,
        gt_pc_size=cli.n_points,
        dataset_folder=cfg.data.folder,
        augment=False,
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False,
        num_workers=4, drop_last=False)

    print(f"Evaluating {cli.split} split — {len(dataset)} shapes, "
          f"grid {cli.resolution}^3, {cli.n_points} surface pts")

    decoder_mode = cfg.decoder.mode
    use_normals  = cfg.model.use_normals
    print(f"Decoder mode: {decoder_mode}, use_normals: {use_normals}")
    if decoder_mode == 'pc':
        print("PC-only mode: evaluating point cloud decoder directly (no marching cubes)")
    else:
        print(f"SDF mode: marching cubes at resolution {cli.resolution}^3")

    # ── Determine which decoders to evaluate ─────────────────────────────────
    has_pc = hasattr(model, 'pc_decoder') and model.pc_decoder is not None
    eval_sdf = decoder_mode in ('sdf', 'both')
    eval_pc  = decoder_mode == 'pc' or (decoder_mode == 'both' and has_pc)

    if eval_pc and decoder_mode == 'both':
        print(f"Both mode: evaluating SDF (marching cubes) AND PC decoder")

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
            pc_chamfer_vals.append(chamfer(pred_pts, gt_pc))

        # SDF decoder evaluation (marching cubes)
        if eval_sdf:
            sdf_vol = query_sdf_grid(model, latent, cli.resolution, device)
            mesh    = extract_mesh(sdf_vol, cli.resolution)

            if mesh is None or len(mesh.faces) == 0:
                skipped += 1
                continue

            pred_pts = sample_mesh_points(mesh, cli.n_points)
            sdf_chamfer_vals.append(chamfer(pred_pts, gt_pc))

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
            'checkpoint':   str(cfg.resume),
        }
        print(json.dumps(results, indent=2))
        out_path = Path(cfg.output_dir) / f'eval_{suffix}_{cli.split}.json'
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Saved to {out_path}")

    if eval_sdf:
        _report(sdf_chamfer_vals, decoder_mode, f'mesh_r{cli.resolution}')
    if eval_pc:
        _report(pc_chamfer_vals, 'pc', 'pc')


if __name__ == '__main__':
    main()
