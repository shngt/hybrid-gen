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
import utils.misc as misc


# ── Helpers ────────────────────────────────────────────────────────────────────

def build_grid(resolution: int, device: torch.device) -> torch.Tensor:
    """Return [N^3, 3] query grid spanning [-1, 1]^3."""
    lin = torch.linspace(-1.0, 1.0, resolution, device=device)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)
    return grid.reshape(-1, 3)


def query_sdf_grid(model, latent: torch.Tensor, resolution: int,
                   device: torch.device, chunk: int = 100_000) -> np.ndarray:
    """Query model SDF decoder on a dense grid; returns [N, N, N] numpy array."""
    grid_pts = build_grid(resolution, device)   # [N^3, 3]
    sdf_vals = []
    with torch.no_grad():
        for i in range(0, grid_pts.shape[0], chunk):
            q = grid_pts[i:i+chunk].unsqueeze(0)          # [1, chunk, 3]
            lat = latent.unsqueeze(0)                      # [1, latent_dim]
            sdf_vals.append(model.sdf_decoder(lat, q).squeeze(0))
    sdf = torch.cat(sdf_vals).reshape(resolution, resolution, resolution)
    return sdf.cpu().numpy()


def extract_mesh(sdf_vol: np.ndarray, resolution: int) -> trimesh.Trimesh:
    """Run marching cubes on SDF volume; rescale verts to [-1, 1]^3."""
    if sdf_vol.min() >= 0 or sdf_vol.max() <= 0:
        return None   # no zero crossing — skip degenerate shapes
    verts, faces, _, _ = marching_cubes(sdf_vol, level=0.0)
    # voxel index → world coordinate in [-1, 1]
    verts = verts / (resolution - 1) * 2.0 - 1.0
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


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
    model = model_registry.__dict__[cfg.model.arch](
        pc_size=cfg.model.point_cloud_size,
        num_pc_points=cfg.decoder.num_pc_points,
        use_checkpoint=cfg.model.use_checkpoint,
        use_normals=cfg.model.use_normals,
        latent_dim=cfg.model.latent_dim,
        enc_dims=list(cfg.model.enc_dims),
        enc_fc_dim=cfg.model.enc_fc_dim,
        sdf_hidden_dim=cfg.model.sdf_hidden_dim,
        n_sdf_layers=cfg.model.n_sdf_layers,
        sdf_dropout=cfg.model.sdf_dropout,
        sdf_skip_layer=cfg.model.sdf_skip_layer,
        pc_hidden_dim=cfg.model.pc_hidden_dim,
    ).to(device)
    model.eval()

    if not cfg.resume:
        print("[ERROR] --resume / resume= must point to a checkpoint"); sys.exit(1)

    ckpt = torch.load(cfg.resume, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt)
    model.load_state_dict(state, strict=True)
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

    # ── Evaluate ──────────────────────────────────────────────────────────────
    chamfer_vals = []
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
            surface_enc = torch.cat([surface, surface_normals], dim=-1) if use_normals else surface
            latent = model.encoder(surface_enc)   # [1, latent_dim]

        if decoder_mode == 'pc':
            # Evaluate PC decoder output directly — no SDF involved
            pc_out = model.pc_decoder(latent).squeeze(0).detach().cpu()
            pred_pts = pc_out[:, :3].numpy()  # [n_points, 3] (drop normals if surfel)
            cd = chamfer(pred_pts, gt_pc)
            chamfer_vals.append(cd)
        else:
            # sdf or both: extract mesh via marching cubes on the SDF decoder
            sdf_vol = query_sdf_grid(model, latent[0], cli.resolution, device)
            mesh    = extract_mesh(sdf_vol, cli.resolution)

            if mesh is None or len(mesh.faces) == 0:
                skipped += 1
                continue

            pred_pts = sample_mesh_points(mesh, cli.n_points)
            cd = chamfer(pred_pts, gt_pc)
            chamfer_vals.append(cd)

    # ── Report ────────────────────────────────────────────────────────────────
    if not chamfer_vals:
        print("No valid meshes extracted."); return

    arr = np.array(chamfer_vals)
    suffix = 'pc' if decoder_mode == 'pc' else f'mesh_r{cli.resolution}'
    results = {
        'decoder_mode': decoder_mode,
        'n_shapes':     len(arr),
        'n_skipped':    skipped,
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


if __name__ == '__main__':
    main()
