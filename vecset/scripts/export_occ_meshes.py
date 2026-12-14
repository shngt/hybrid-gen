"""Export OCC iso-surface meshes for the 3 picked shapes, across 3 runs.

Per shape: marching cubes at level=0.5 on σ(occ_logits) at the OCC head's
native voxel resolution (64³). All 4 components retained (keep_largest=False)
so fragmentation is visible.

Runs compared:
  - chairs_occ_only_dcgan_wbce15                                 (occ-only, +wbce)
  - chairs_both_dcgan_seed1                                       (joint, no wbce)
  - chairs_both_dcgan_monotonic_pred_prob_nodetach_cross100_wt0.5 (joint + mono cross-cons)
"""

from pathlib import Path

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes
from tqdm import tqdm

import models as _model_registry  # noqa: F401
from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode


OUT_DIR = Path("output/ae/analysis/monotonic_meshes")  # same dir as SDF export
DATA_ROOT = Path("/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz/03001627")

PICKED_SHAPES = [
    "63d92bf1f175a75a25ffbad401072b4d",  # easy_worst
    "79b65e898b52b197b11ae648ea92233",   # median_worst
    "8f77a33dbdea3d19492d9da2668ec34c",  # tail_best
]

RUNS = {
    "occonly_wbce15": "chairs_occ_only_dcgan_wbce15",
    "joint_seed1":    "chairs_both_dcgan_seed1",
    "joint_mono_nodetach": "chairs_both_dcgan_monotonic_pred_prob_nodetach_cross100_wt0.5",
}


def extract_occ_mesh(occ_logits: torch.Tensor) -> trimesh.Trimesh | None:
    """MC at level=0.5 on σ(logits). occ_logits: [1, 1, R, R, R]."""
    prob = torch.sigmoid(occ_logits.squeeze(0).squeeze(0)).cpu().numpy()
    if prob.min() >= 0.5 or prob.max() <= 0.5:
        return None
    verts, faces, _, _ = marching_cubes(prob, level=0.5)
    R = prob.shape[0]
    verts = verts / (R - 1) * 2.0 - 1.0
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    first_cfg = load_config(f"output/ae/{list(RUNS.values())[1]}/config.yaml")
    dataset = ShapeNet(
        split="val", sdf_sampling=False, surface_sampling=True,
        surface_size=first_cfg.model.point_cloud_size, gt_pc_size=8192,
        dataset_folder=first_cfg.data.folder, augment=False,
        categories=getattr(first_cfg.data, "categories", None))
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)

    pick_set = set(PICKED_SHAPES)
    batches = {}
    for batch in loader:
        sid = Path(batch[7][0]).stem
        if sid in pick_set:
            batches[sid] = (batch[2].clone(), batch[4].clone())
        if len(batches) == len(pick_set):
            break
    print(f"Cached {len(batches)} shapes")
    assert len(batches) == len(pick_set), f"missing: {pick_set - set(batches)}"

    for short, run in RUNS.items():
        cfg = load_config(f"output/ae/{run}/config.yaml")
        cfg.resume = f"output/ae/{run}/checkpoint-999.pth"
        if cfg.model.arch == "pointnet_deepsdf_256":
            from omegaconf import OmegaConf
            OmegaConf.update(cfg, "model.arch", "pointnet_deepsdf")
        model = build_model(cfg, device).eval()
        load_checkpoint(model, cfg.resume)
        use_normals = cfg.model.use_normals

        for sid, (surface, normals) in tqdm(batches.items(), desc=short):
            surface = surface.to(device)
            normals = normals.to(device)
            with torch.no_grad():
                latent = model_encode(model, surface, normals, use_normals)
                occ_logits = model.occ_decoder(latent)  # [1, 1, R, R, R]
            mesh = extract_occ_mesh(occ_logits)
            if mesh is None or len(mesh.faces) == 0:
                print(f"  [NO MESH] {short}/{sid}")
                continue
            mesh.export(OUT_DIR / f"{sid}__occ_{short}.ply")

        del model
        torch.cuda.empty_cache()

    print(f"\nDone. OCC meshes in {OUT_DIR}")


if __name__ == "__main__":
    main()
