"""Export 3 picked mono-vs-seed shape meshes (+ GT surface PC) for offline viewing.

Picks shape IDs from output/ae/analysis/monotonic_vs_seeds.csv:
  * easy_worst   — seed_mean <= 3.68, max (mono - seed_mean) gap
  * median_worst — 3.68 < seed_mean <= 9.7, max gap
  * tail_best    — seed_mean > 84, min gap (mono wins by the most)

For each picked shape, exports res=256 marching-cubes mesh from
seed1/seed2/seed3/mono_pred_prob @ ckpt-999, plus GT surface point cloud.

Output: output/ae/analysis/monotonic_meshes/<shape_id>__{gt_surface,seed1,...}.ply
"""

import csv
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import models as _model_registry  # noqa: F401 — registers model classes
from utils.config import load_config
from utils.shapenet import ShapeNet
from utils.model_builder import build_model, load_checkpoint, encode as model_encode
from utils.geometry import query_sdf_grid, extract_mesh


CSV_IN = "output/ae/analysis/monotonic_vs_seeds.csv"
OUT_DIR = Path("output/ae/analysis/monotonic_meshes")
DATA_ROOT = Path("/mnt/LIVELAB_NAS/shashank/3d_joint_rep/data/shapenet_npz/03001627")
RES = 256

RUNS = [
    "chairs_both_dcgan_seed1",
    "chairs_both_dcgan_seed2",
    "chairs_both_dcgan_seed3",
    "chairs_both_dcgan_monotonic_pred_prob_cross100_wt0.5",
]
SHORT = {
    "chairs_both_dcgan_seed1": "seed1",
    "chairs_both_dcgan_seed2": "seed2",
    "chairs_both_dcgan_seed3": "seed3",
    "chairs_both_dcgan_monotonic_pred_prob_cross100_wt0.5": "mono_pred_prob",
}


def load_csv():
    by_shape = {}
    with open(CSV_IN) as f:
        for r in csv.DictReader(f):
            sid = r["shape_id"]
            by_shape.setdefault(sid, {})[r["run"]] = float(r["chamfer"])
    return by_shape


def pick_shapes(by_shape):
    rows = []
    for sid, runs in by_shape.items():
        if not all(r in runs for r in RUNS):
            continue
        seeds = [runs[r] for r in RUNS[:3]]
        mono = runs[RUNS[3]]
        seed_mean = float(np.mean(seeds))
        rows.append((sid, seed_mean, mono, mono - seed_mean))

    easy = [r for r in rows if r[1] <= 3.68]
    med = [r for r in rows if 3.68 < r[1] <= 9.7]
    tail = [r for r in rows if r[1] > 84]

    return {
        "easy_worst":   max(easy, key=lambda r: r[3]),
        "median_worst": max(med, key=lambda r: r[3]),
        "tail_best":    min(tail, key=lambda r: r[3]),
    }


def save_pc_ply(path: Path, pts: np.ndarray, normals: np.ndarray | None = None):
    n = pts.shape[0]
    has_n = normals is not None
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        if has_n:
            f.write("property float nx\nproperty float ny\nproperty float nz\n")
        f.write("end_header\n")
        for i in range(n):
            f.write(f"{pts[i,0]} {pts[i,1]} {pts[i,2]}")
            if has_n:
                f.write(f" {normals[i,0]} {normals[i,1]} {normals[i,2]}")
            f.write("\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    by_shape = load_csv()
    picks = pick_shapes(by_shape)
    print("Picked shapes:")
    for label, (sid, sm, mono, gap) in picks.items():
        print(f"  {label:<13s} {sid}  seed_mean={sm:7.2f}  mono={mono:7.2f}  gap={gap:+7.2f}")

    pick_ids = {sid: label for label, (sid, *_rest) in picks.items()}

    for sid in pick_ids:
        d = np.load(DATA_ROOT / f"{sid}.npz")
        save_pc_ply(OUT_DIR / f"{sid}__gt_surface.ply",
                    d["surface_points"], d["surface_normals"])
        print(f"  wrote GT surface PC for {sid}")

    first_cfg = load_config(f"output/ae/{RUNS[0]}/config.yaml")
    dataset = ShapeNet(
        split="val", sdf_sampling=False, surface_sampling=True,
        surface_size=first_cfg.model.point_cloud_size, gt_pc_size=8192,
        dataset_folder=first_cfg.data.folder, augment=False,
        categories=getattr(first_cfg.data, "categories", None))
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=4)

    batches = {}
    for batch in loader:
        sid = Path(batch[7][0]).stem
        if sid in pick_ids:
            batches[sid] = (batch[2].clone(), batch[4].clone())
        if len(batches) == len(pick_ids):
            break
    print(f"Cached input tensors for {len(batches)}/{len(pick_ids)} shapes")
    assert len(batches) == len(pick_ids), "Did not find all picked shapes in val split"

    for run in RUNS:
        cfg_path = Path(f"output/ae/{run}/config.yaml")
        ckpt_path = Path(f"output/ae/{run}/checkpoint-999.pth")
        cfg = load_config(str(cfg_path))
        cfg.resume = str(ckpt_path)
        if cfg.model.arch == "pointnet_deepsdf_256":
            from omegaconf import OmegaConf
            OmegaConf.update(cfg, "model.arch", "pointnet_deepsdf")
        model = build_model(cfg, device).eval()
        load_checkpoint(model, cfg.resume)
        use_normals = cfg.model.use_normals
        short = SHORT[run]

        for sid, (surface, normals) in tqdm(batches.items(), desc=short):
            surface = surface.to(device)
            normals = normals.to(device)
            with torch.no_grad():
                latent = model_encode(model, surface, normals, use_normals)
                sdf_vol = query_sdf_grid(model, latent, RES, device)
            mesh = extract_mesh(sdf_vol, RES, keep_largest=False)
            if mesh is None or len(mesh.faces) == 0:
                print(f"  [NO MESH] {short}/{sid}")
                continue
            out_path = OUT_DIR / f"{sid}__{short}.ply"
            mesh.export(out_path)

        del model
        torch.cuda.empty_cache()

    print(f"\nDone. Files in {OUT_DIR}")


if __name__ == "__main__":
    main()
