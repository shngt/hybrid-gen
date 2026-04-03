"""Export GT + reconstructed meshes/point clouds for interesting shapes.

Saves .ply (point clouds) and .obj (meshes) organized by category so you
can open them in MeshLab, Blender, etc.

Usage:
    python export_shapes.py [--top_k 10] [--joint_model joint_crosscons_ramp]
                            [--resolution 128]

Output structure:
    output/ae/analysis/shapes/
    ├── sdf_rescued/          # SDF-only fails (CD>50), joint succeeds (<10)
    │   ├── <shape_id>/
    │   │   ├── gt.ply
    │   │   ├── sdf_only_mesh.obj       (CD=XXX)
    │   │   ├── sdf_only_pts.ply
    │   │   ├── joint_mesh.obj          (CD=XXX)
    │   │   ├── joint_pts.ply
    │   │   └── info.txt
    │   └── ...
    ├── sdf_most_improved/    # Largest absolute CD reduction
    ├── sdf_most_degraded/    # Joint is worse than single
    ├── pc_most_improved/
    ├── pc_most_degraded/
    ├── sdf_hard/             # Top 20% hardest for SDF-only
    └── pc_hard/              # Top 20% hardest for PC-only
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from evaluate_mesh import query_sdf_grid, extract_mesh, sample_mesh_points, chamfer
from utils.config import load_config
from utils.model_builder import build_model, load_checkpoint, encode as model_encode

BASE_DIR = Path(__file__).parent / 'output' / 'ae'
CSV_PATH = BASE_DIR / 'per_shape_chamfer.csv'
SHAPES_DIR = BASE_DIR / 'analysis' / 'shapes'

MODELS = {
    'pc_only':                   {'dir': 'pointnet_pc_1k',                          'sdf': False, 'pc': True},
    'sdf_only':                  {'dir': 'pointnet_sdf_1k',                         'sdf': True,  'pc': False},
    'joint_surfel':              {'dir': 'pointnet_both_surfel_1k',                 'sdf': True,  'pc': True},
    'joint_crosscons_ramp':      {'dir': 'pointnet_both_surfel_crosscons_ramp',     'sdf': True,  'pc': True},
    'joint_crosscons_unified':   {'dir': 'pointnet_both_surfel_crosscons_unified',  'sdf': True,  'pc': True},
    'joint_voxel':               {'dir': 'pointnet_both_surfel_voxel',              'sdf': True,  'pc': True},
    'joint_nosurfel':            {'dir': 'pointnet_both',                           'sdf': True,  'pc': True},
}


def load_model_for_eval(model_name, device):
    info = MODELS[model_name]
    output_dir = BASE_DIR / info['dir']
    cfg = load_config(str(output_dir / 'config.yaml'))
    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')
    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, str(output_dir / 'checkpoint-999.pth'))
    return model, cfg


def load_shape_data(npz_path, seed=42):
    rng = np.random.default_rng(seed)
    with np.load(npz_path) as d:
        surface = d['surface_points']
        surface_normals = d['surface_normals']
    gt_ind = rng.choice(surface.shape[0], 8192, replace=False)
    gt_pc = surface[gt_ind].astype(np.float32)
    enc_ind = rng.choice(surface.shape[0], 8192, replace=False)
    enc_surface = surface[enc_ind].astype(np.float32)
    enc_normals = surface_normals[enc_ind].astype(np.float32)
    return gt_pc, enc_surface, enc_normals


def save_pointcloud(pts, path):
    """Save point cloud as .ply."""
    cloud = trimesh.PointCloud(pts)
    cloud.export(str(path))


def export_reconstructions(model, cfg, enc_surface, enc_normals, device,
                           out_dir, prefix, do_sdf=True, do_pc=True,
                           resolution=128, n_points=8192):
    """Run model and save reconstructed mesh/points."""
    surface_t = torch.from_numpy(enc_surface).unsqueeze(0).to(device)
    normals_t = torch.from_numpy(enc_normals).unsqueeze(0).to(device)
    use_normals = cfg.model.use_normals

    with torch.no_grad():
        latent = model_encode(model, surface_t, normals_t, use_normals)

    if do_pc and hasattr(model, 'pc_decoder') and model.pc_decoder is not None:
        pc_out = model.pc_decoder(latent).squeeze(0).detach().cpu().numpy()
        save_pointcloud(pc_out[:, :3], out_dir / f'{prefix}_pc.ply')

    if do_sdf:
        sdf_vol = query_sdf_grid(model, latent, resolution, device)
        mesh = extract_mesh(sdf_vol, resolution)
        if mesh is not None and len(mesh.faces) > 0:
            mesh.export(str(out_dir / f'{prefix}_mesh.obj'))
            pts = sample_mesh_points(mesh, n_points)
            save_pointcloud(pts, out_dir / f'{prefix}_pts.ply')
        else:
            (out_dir / f'{prefix}_mesh_FAILED.txt').write_text('No zero crossing\n')


def process_category(category_name, shape_paths, single_name, joint_name,
                     decoder_type, wide, device, resolution):
    """Export shapes for one category."""
    single_info = MODELS[single_name]
    joint_info = MODELS[joint_name]

    single_col = f'{single_name}/{decoder_type}'
    joint_col = f'{joint_name}/{decoder_type}'

    print(f"\n  Loading {single_name}...")
    single_model, single_cfg = load_model_for_eval(single_name, device)
    print(f"  Loading {joint_name}...")
    joint_model, joint_cfg = load_model_for_eval(joint_name, device)

    cat_dir = SHAPES_DIR / category_name
    cat_dir.mkdir(parents=True, exist_ok=True)

    # Write category-level index
    index_lines = [f"Category: {category_name}", f"Single: {single_name}, Joint: {joint_name}",
                   f"Decoder: {decoder_type}", ""]
    index_lines.append(f"{'Shape ID':>40s} {'Single CD':>10s} {'Joint CD':>10s} {'Delta':>10s}")
    index_lines.append("-" * 75)

    for npz_path in shape_paths:
        shape_id = Path(npz_path).stem
        single_cd = wide.loc[npz_path, single_col] if npz_path in wide.index else float('nan')
        joint_cd = wide.loc[npz_path, joint_col] if npz_path in wide.index else float('nan')
        delta = single_cd - joint_cd

        shape_dir = cat_dir / shape_id
        shape_dir.mkdir(parents=True, exist_ok=True)

        gt_pc, enc_surface, enc_normals = load_shape_data(npz_path)
        save_pointcloud(gt_pc, shape_dir / 'gt.ply')

        export_reconstructions(
            single_model, single_cfg, enc_surface, enc_normals, device,
            shape_dir, single_name,
            do_sdf=single_info['sdf'] and decoder_type == 'sdf',
            do_pc=single_info['pc'] and decoder_type == 'pc',
            resolution=resolution,
        )
        export_reconstructions(
            joint_model, joint_cfg, enc_surface, enc_normals, device,
            shape_dir, joint_name,
            do_sdf=joint_info['sdf'] and decoder_type == 'sdf',
            do_pc=joint_info['pc'] and decoder_type == 'pc',
            resolution=resolution,
        )

        # Info file
        info = (f"Shape: {shape_id}\nSource: {npz_path}\n"
                f"{single_name} CD: {single_cd:.3f}\n"
                f"{joint_name} CD: {joint_cd:.3f}\n"
                f"Delta (single - joint): {delta:+.3f}\n")
        (shape_dir / 'info.txt').write_text(info)

        index_lines.append(f"{shape_id:>40s} {single_cd:10.2f} {joint_cd:10.2f} {delta:+10.2f}")
        print(f"    {shape_id}: {single_cd:.2f} → {joint_cd:.2f} (Δ={delta:+.2f})")

    (cat_dir / 'index.txt').write_text('\n'.join(index_lines) + '\n')

    del single_model, joint_model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--top_k', type=int, default=10)
    parser.add_argument('--joint_model', default='joint_crosscons_ramp')
    parser.add_argument('--resolution', type=int, default=128)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=['chamfer_distance'])
    df['col'] = df['model_name'] + '/' + df['decoder_type']
    wide = df.pivot(index='shape_path', columns='col', values='chamfer_distance')

    jm = args.joint_model
    k = args.top_k

    categories = []

    # ── SDF categories ────────────────────────────────────────────────────────
    sdf_single = 'sdf_only/sdf'
    sdf_joint = f'{jm}/sdf'
    if sdf_single in wide.columns and sdf_joint in wide.columns:
        sub = wide[[sdf_single, sdf_joint]].dropna()
        sub['delta'] = sub[sdf_single] - sub[sdf_joint]

        # Rescued: SDF-only fails badly, joint succeeds
        rescued = sub[(sub[sdf_single] > 50) & (sub[sdf_joint] < 10)]
        rescued = rescued.sort_values(sdf_single, ascending=False).head(k)
        if len(rescued) > 0:
            categories.append(('sdf_rescued', list(rescued.index), 'sdf_only', jm, 'sdf'))

        # Most improved (by absolute delta)
        top = sub.nlargest(k, 'delta')
        categories.append(('sdf_most_improved', list(top.index), 'sdf_only', jm, 'sdf'))

        # Most degraded
        bot = sub.nsmallest(k, 'delta')
        bot = bot[bot['delta'] < 0]
        if len(bot) > 0:
            categories.append(('sdf_most_degraded', list(bot.index), 'sdf_only', jm, 'sdf'))

        # Top 20% hardest for SDF-only
        thresh = sub[sdf_single].quantile(0.80)
        hard = sub[sub[sdf_single] > thresh].sort_values(sdf_single, ascending=False).head(k)
        categories.append(('sdf_hard', list(hard.index), 'sdf_only', jm, 'sdf'))

    # ── PC categories ─────────────────────────────────────────────────────────
    pc_single = 'pc_only/pc'
    pc_joint = f'{jm}/pc'
    if pc_single in wide.columns and pc_joint in wide.columns:
        sub = wide[[pc_single, pc_joint]].dropna()
        sub['delta'] = sub[pc_single] - sub[pc_joint]

        top = sub.nlargest(k, 'delta')
        categories.append(('pc_most_improved', list(top.index), 'pc_only', jm, 'pc'))

        bot = sub.nsmallest(k, 'delta')
        bot = bot[bot['delta'] < 0]
        if len(bot) > 0:
            categories.append(('pc_most_degraded', list(bot.index), 'pc_only', jm, 'pc'))

        thresh = sub[pc_single].quantile(0.80)
        hard = sub[sub[pc_single] > thresh].sort_values(pc_single, ascending=False).head(k)
        categories.append(('pc_hard', list(hard.index), 'pc_only', jm, 'pc'))

    # ── Export all categories ─────────────────────────────────────────────────
    print(f"Exporting {sum(len(c[1]) for c in categories)} shapes across "
          f"{len(categories)} categories to {SHAPES_DIR}/")

    for cat_name, paths, single, joint, dec_type in categories:
        print(f"\n{'='*60}")
        print(f"Category: {cat_name} ({len(paths)} shapes)")
        print(f"{'='*60}")
        process_category(cat_name, paths, single, joint, dec_type, wide,
                         device, args.resolution)

    print(f"\nDone. All shapes exported to {SHAPES_DIR}/")
    print("Open .obj files in MeshLab/Blender, .ply files for point clouds.")


if __name__ == '__main__':
    main()
