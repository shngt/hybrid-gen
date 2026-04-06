"""Shared geometry utilities: SDF grid queries, marching cubes, Chamfer distance.

All eval, viz, and analysis scripts import from here instead of
re-implementing these functions locally.
"""

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes
from tqdm import tqdm

from utils.model_builder import decode_sdf


# ── Grid Construction ──────────────────────────────────────────────────────

def build_grid(resolution: int, device: torch.device) -> torch.Tensor:
    """Return [N^3, 3] query grid spanning [-1, 1]^3."""
    lin = torch.linspace(-1.0, 1.0, resolution, device=device)
    grid = torch.stack(torch.meshgrid(lin, lin, lin, indexing='ij'), dim=-1)
    return grid.reshape(-1, 3)


# ── SDF Grid Queries ───────────────────────────────────────────────────────

def query_sdf_grid(model, latent: torch.Tensor, resolution: int,
                   device: torch.device, chunk: int = 100_000) -> np.ndarray:
    """Query model SDF decoder on a dense grid via model_builder.decode_sdf.

    Works for both PointNet and VecSet models (architecture-agnostic).

    Args:
        model:      the autoencoder model
        latent:     [1, D] for PointNet or [1, M, D] for VecSet
        resolution: grid side length N (produces N^3 queries)
        device:     torch device
        chunk:      max points per forward pass

    Returns:
        [N, N, N] numpy array of SDF values
    """
    grid_pts = build_grid(resolution, device)
    sdf_vals = []
    with torch.no_grad():
        for i in range(0, grid_pts.shape[0], chunk):
            q = grid_pts[i:i+chunk].unsqueeze(0)
            sdf_vals.append(decode_sdf(model, latent, q).squeeze(0))
    sdf = torch.cat(sdf_vals).reshape(resolution, resolution, resolution)
    return sdf.cpu().numpy()


# ── Mesh Extraction ────────────────────────────────────────────────────────

def extract_mesh(sdf_vol: np.ndarray, resolution: int,
                 keep_largest: bool = True) -> trimesh.Trimesh:
    """Run marching cubes on SDF volume; rescale verts to [-1, 1]^3.

    Args:
        sdf_vol:       [N, N, N] SDF array
        resolution:    grid side length
        keep_largest:  if True, retain only the largest connected component

    Returns:
        trimesh.Trimesh or None if no zero crossing
    """
    if sdf_vol.min() >= 0 or sdf_vol.max() <= 0:
        return None
    verts, faces, _, _ = marching_cubes(sdf_vol, level=0.0)
    verts = verts / (resolution - 1) * 2.0 - 1.0
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if keep_largest:
        components = mesh.split(only_watertight=False)
        if len(components) > 1:
            mesh = max(components, key=lambda m: len(m.faces))
    return mesh


def sample_mesh_points(mesh: trimesh.Trimesh, n: int) -> np.ndarray:
    """Sample n points uniformly from mesh surface."""
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    return pts.astype(np.float32)


# ── Chamfer Distance ──────────────────────────────────────────────────────

def chamfer_l2sq(pred: np.ndarray, gt: np.ndarray) -> float:
    """Bidirectional Chamfer distance, L2-squared x 10^3.

    Matches DeepSDF reporting convention.

    Args:
        pred: [N, 3] numpy array
        gt:   [M, 3] numpy array

    Returns:
        float — CD value (x10^3)
    """
    pred_t = torch.from_numpy(pred).float().unsqueeze(0)
    gt_t = torch.from_numpy(gt).float().unsqueeze(0)
    dist = torch.cdist(pred_t, gt_t)  # [1, N, M]
    cd = (dist.min(2)[0].pow(2).mean() + dist.min(1)[0].pow(2).mean()).item()
    return cd * 1e3


def pairwise_chamfer(A: np.ndarray, B: np.ndarray,
                     batch_size: int = 32,
                     device: str = 'cuda') -> np.ndarray:
    """Compute pairwise CD matrix between two point cloud sets.

    Args:
        A: [Na, P, 3] numpy array
        B: [Nb, P, 3] numpy array
        batch_size: GPU batch size for B dimension
        device: torch device string

    Returns:
        [Na, Nb] numpy array (L2-squared x 10^3)
    """
    Na, Nb = len(A), len(B)
    cd_matrix = np.zeros((Na, Nb), dtype=np.float32)
    B_tensor = torch.from_numpy(B).float().to(device)

    for i in tqdm(range(Na), desc='Pairwise CD', leave=False):
        a = torch.from_numpy(A[i:i+1]).float().to(device)  # [1, P, 3]
        for j in range(0, Nb, batch_size):
            b_batch = B_tensor[j:j+batch_size]  # [B', P, 3]
            B_ = b_batch.shape[0]
            a_exp = a.expand(B_, -1, -1)  # [B', P, 3]
            dist = torch.cdist(a_exp, b_batch)  # [B', P, P]
            cd = dist.min(2)[0].pow(2).mean(1) + dist.min(1)[0].pow(2).mean(1)
            cd_matrix[i, j:j+B_] = (cd * 1e3).cpu().numpy()

    return cd_matrix
