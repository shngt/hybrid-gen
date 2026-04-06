"""Geometric hardness analysis: what makes shapes hard for SDF vs PC decoders?

Computes geometric features per shape from surface points and original meshes,
then correlates with per-shape Chamfer distances to understand which geometric
properties predict decoder difficulty and where joint training helps.

Two phases:
  python analysis/analyze_hardness.py features   # Compute geometric features → CSV
  python analysis/analyze_hardness.py analyze    # Correlate with CD → figures + report
  python analysis/analyze_hardness.py all        # Both

Geometric features computed:
  From surface points (NPZ):
    - bbox_aspect_ratio: max(extent) / min(extent) — elongated shapes
    - bbox_volume: product of extents — overall size
    - spread_ratio: mean dist from centroid / max dist — how spread out
    - normal_entropy: entropy of normal direction histogram — surface complexity
    - thin_ratio: fraction of points with a very close neighbor in the
                  opposite normal direction — proxy for thin features
    - curvature_var: variance of estimated curvature from normals — detail level

  From original mesh (ShapeNet OBJ):
    - n_components: number of connected components — multi-part shapes
    - euler_number: Euler characteristic — topological complexity
    - convexity: mesh area / convex hull area — how non-convex
    - genus_approx: approximate genus from Euler number of largest component
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from analysis.model_registry import DEFAULT_BASE_DIR


# ── Feature extraction ──────────────────────────────────────────────────────

def features_from_surface(surface_pts, surface_normals):
    """Compute geometric features from surface points and normals."""
    feats = {}

    # Bounding box
    bb_min = surface_pts.min(axis=0)
    bb_max = surface_pts.max(axis=0)
    extents = bb_max - bb_min
    extents_sorted = np.sort(extents)
    feats['bbox_aspect_ratio'] = extents_sorted[2] / max(extents_sorted[0], 1e-8)
    feats['bbox_volume'] = extents.prod()
    feats['bbox_extent_min'] = extents_sorted[0]
    feats['bbox_extent_mid'] = extents_sorted[1]
    feats['bbox_extent_max'] = extents_sorted[2]

    # Spread: how distributed are points relative to centroid
    centroid = surface_pts.mean(axis=0)
    dists = np.linalg.norm(surface_pts - centroid, axis=1)
    feats['spread_ratio'] = dists.mean() / max(dists.max(), 1e-8)
    feats['spread_std'] = dists.std()

    # Normal entropy: bin normals on a coarse icosphere and compute entropy
    # Use octant-based binning (simpler, fast)
    n = surface_normals / (np.linalg.norm(surface_normals, axis=1, keepdims=True) + 1e-8)
    # Quantize to 26 directions (3^3 - 1 for non-zero combos)
    signs = np.sign(n)  # each component: -1, 0, or 1
    signs[np.abs(n) < 0.3] = 0  # threshold to avoid noise
    bins = (signs[:, 0] + 1) * 9 + (signs[:, 1] + 1) * 3 + (signs[:, 2] + 1)
    unique, counts = np.unique(bins.astype(int), return_counts=True)
    probs = counts / counts.sum()
    feats['normal_entropy'] = -np.sum(probs * np.log(probs + 1e-10))
    feats['normal_n_dirs'] = len(unique)

    # Thin feature detection: find points that have a nearby point with
    # opposing normal (dot product < -0.5) — indicates thin geometry
    # Subsample for speed
    rng = np.random.default_rng(42)
    n_sub = min(4000, len(surface_pts))
    idx = rng.choice(len(surface_pts), n_sub, replace=False)
    pts_sub = surface_pts[idx]
    nrm_sub = n[idx]

    # For each point, find nearest neighbors and check normal opposition
    from scipy.spatial import cKDTree
    tree = cKDTree(pts_sub)
    # Query k nearest neighbors
    k = 16
    dists_knn, nn_idx = tree.query(pts_sub, k=k + 1)  # +1 for self
    dists_knn = dists_knn[:, 1:]  # drop self
    nn_idx = nn_idx[:, 1:]

    # Check for opposing normals among neighbors
    thin_count = 0
    for i in range(n_sub):
        nn_normals = nrm_sub[nn_idx[i]]
        dots = nn_normals @ nrm_sub[i]
        if np.any(dots < -0.5):
            thin_count += 1
    feats['thin_ratio'] = thin_count / n_sub

    # Local curvature proxy: variance of normal differences to neighbors
    normal_diffs = []
    for i in range(n_sub):
        nn_normals = nrm_sub[nn_idx[i]]
        diffs = 1.0 - np.abs(nn_normals @ nrm_sub[i])
        normal_diffs.append(diffs.mean())
    normal_diffs = np.array(normal_diffs)
    feats['curvature_mean'] = normal_diffs.mean()
    feats['curvature_var'] = normal_diffs.var()
    feats['curvature_p90'] = np.percentile(normal_diffs, 90)

    # SDF complexity proxy: variance of nearest-neighbor distances
    # Uniform spacing → low var; complex detail → high var
    nn1_dist = dists_knn[:, 0]
    feats['nn_dist_mean'] = nn1_dist.mean()
    feats['nn_dist_var'] = nn1_dist.var()
    feats['nn_dist_ratio'] = nn1_dist.max() / max(nn1_dist.min(), 1e-8)

    return feats


def features_from_mesh(model_id, shapenet_root):
    """Compute features from original ShapeNet mesh."""
    feats = {}
    mesh_path = shapenet_root / model_id / 'models' / 'model_normalized.obj'
    if not mesh_path.exists():
        return feats

    try:
        import trimesh
        trimesh.util.log.setLevel('ERROR')
        mesh = trimesh.load(str(mesh_path), force='mesh', process=False)
    except Exception:
        return feats

    feats['n_vertices'] = len(mesh.vertices)
    feats['n_faces'] = len(mesh.faces)
    feats['euler_number'] = mesh.euler_number

    # Use graph-based component count (fast) instead of mesh.split()
    try:
        import scipy.sparse.csgraph as csg
        adj = mesh.edges_sparse
        n_components = csg.connected_components(adj, directed=False, return_labels=False)
        feats['n_components'] = n_components
    except Exception:
        feats['n_components'] = 1

    # Approximate genus from Euler number (V - E + F = 2 - 2g for closed)
    feats['genus_approx'] = max(0, (2 - mesh.euler_number) / 2)

    # Convexity: surface area ratio to convex hull
    try:
        hull = mesh.convex_hull
        feats['convexity'] = mesh.area / max(hull.area, 1e-8)
        feats['mesh_area'] = mesh.area
        feats['hull_area'] = hull.area
    except Exception:
        feats['convexity'] = float('nan')
        feats['mesh_area'] = mesh.area
        feats['hull_area'] = float('nan')

    return feats


def run_features(base_dir, shapenet_root):
    """Phase 1: Compute geometric features for all val shapes."""
    CD_CSV = base_dir / 'per_shape_chamfer.csv'
    FEAT_CSV = base_dir / 'shape_features.csv'
    # Get shape paths from per-shape CD CSV
    df = pd.read_csv(CD_CSV)
    shape_paths = sorted(df['shape_path'].unique())
    print(f"Computing features for {len(shape_paths)} shapes...")

    all_rows = []
    for npz_path in tqdm(shape_paths, desc='Features'):
        npz_path = str(npz_path)
        model_id = Path(npz_path).stem

        # Load surface points
        try:
            with np.load(npz_path) as d:
                surface_pts = d['surface_points']
                surface_normals = d['surface_normals']
        except Exception as e:
            print(f"  [SKIP] {model_id}: {e}")
            continue

        # Subsample for speed
        rng = np.random.default_rng(42)
        idx = rng.choice(len(surface_pts), min(16000, len(surface_pts)), replace=False)
        pts = surface_pts[idx].astype(np.float32)
        nrm = surface_normals[idx].astype(np.float32)

        row = {'shape_path': npz_path, 'model_id': model_id}
        row.update(features_from_surface(pts, nrm))
        row.update(features_from_mesh(model_id, shapenet_root))
        all_rows.append(row)

    feat_df = pd.DataFrame(all_rows)
    feat_df.to_csv(FEAT_CSV, index=False, float_format='%.6f')
    print(f"Saved {len(feat_df)} rows to {FEAT_CSV}")
    print(f"Features: {list(feat_df.columns)}")


# ── Analysis ────────────────────────────────────────────────────────────────

def run_analyze(base_dir):
    """Phase 2: Correlate geometric features with per-shape CD."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import stats

    CD_CSV = base_dir / 'per_shape_chamfer.csv'
    FEAT_CSV = base_dir / 'shape_features.csv'
    ANALYSIS_DIR = base_dir / 'analysis'

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    # Load and merge data
    feat_df = pd.read_csv(FEAT_CSV)
    cd_df = pd.read_csv(CD_CSV)
    cd_df = cd_df.dropna(subset=['chamfer_distance'])
    cd_df['col'] = cd_df['model_name'] + '/' + cd_df['decoder_type']
    wide = cd_df.pivot(index='shape_path', columns='col', values='chamfer_distance')

    merged = feat_df.set_index('shape_path').join(wide, how='inner')
    print(f"Merged: {len(merged)} shapes, {len(feat_df.columns)-2} features, "
          f"{len(wide.columns)} model/decoder columns")

    # Feature columns (numeric only, exclude identifiers)
    feat_cols = [c for c in feat_df.columns
                 if c not in ('shape_path', 'model_id') and
                 merged[c].dtype in ('float64', 'float32', 'int64')]
    cd_cols = list(wide.columns)

    print(f"\nFeatures: {feat_cols}")
    print(f"CD columns: {cd_cols}")

    # ── 1. Correlation matrix: features vs CD ────────────────────────────────
    print("\n" + "=" * 80)
    print("CORRELATION ANALYSIS: Spearman ρ (feature vs per-shape CD)")
    print("=" * 80)

    corr_rows = []
    for fc in feat_cols:
        row = {'feature': fc}
        for cc in sorted(cd_cols):
            valid = merged[[fc, cc]].dropna()
            if len(valid) < 10:
                row[cc] = float('nan')
                continue
            rho, p = stats.spearmanr(valid[fc], valid[cc])
            row[cc] = rho
            row[cc + '_p'] = p
        corr_rows.append(row)
    corr_df = pd.DataFrame(corr_rows).set_index('feature')

    # Print correlation table (just rho values)
    rho_cols = [c for c in corr_df.columns if not c.endswith('_p')]
    print(corr_df[rho_cols].to_string(float_format='%.3f'))
    corr_df.to_csv(ANALYSIS_DIR / 'feature_cd_correlations.csv', float_format='%.4f')

    # ── 2. Heatmap ───────────────────────────────────────────────────────────
    rho_matrix = corr_df[rho_cols].astype(float)
    fig, ax = plt.subplots(figsize=(max(12, len(rho_cols) * 0.9), len(feat_cols) * 0.45 + 2))
    im = ax.imshow(rho_matrix.values, cmap='RdBu_r', vmin=-0.6, vmax=0.6, aspect='auto')
    ax.set_xticks(range(len(rho_cols)))
    ax.set_xticklabels([c.replace('joint_', 'j_') for c in rho_cols],
                       rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(feat_cols)))
    ax.set_yticklabels(feat_cols, fontsize=8)
    # Annotate cells
    for i in range(len(feat_cols)):
        for j in range(len(rho_cols)):
            val = rho_matrix.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                        fontsize=6, color='white' if abs(val) > 0.35 else 'black')
    fig.colorbar(im, ax=ax, label='Spearman ρ', shrink=0.8)
    ax.set_title('Geometric Feature vs Per-Shape Chamfer Distance', fontsize=11)
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / 'heatmap_feature_cd.png', dpi=150)
    plt.close(fig)
    print("\n  Saved heatmap_feature_cd.png")

    # ── 3. Top predictors for each decoder ───────────────────────────────────
    print("\n" + "=" * 80)
    print("TOP PREDICTORS (strongest |ρ|) per model/decoder")
    print("=" * 80)
    for cc in sorted(rho_cols):
        vals = rho_matrix[cc].dropna().abs().sort_values(ascending=False)
        print(f"\n  {cc}:")
        for feat, rho_abs in vals.head(5).items():
            sign = '+' if rho_matrix.loc[feat, cc] > 0 else '-'
            p_col = cc + '_p'
            p_val = corr_df.loc[feat, p_col] if p_col in corr_df.columns else float('nan')
            print(f"    {feat:25s}  ρ = {sign}{rho_abs:.3f}  (p = {p_val:.2e})")

    # ── 4. Key scatter plots: top 3 features vs SDF-only and PC-only ────────
    key_decoders = []
    if 'sdf_only/sdf' in rho_cols:
        key_decoders.append(('sdf_only/sdf', 'SDF-only'))
    if 'pc_only/pc' in rho_cols:
        key_decoders.append(('pc_only/pc', 'PC-only'))

    for cd_col, cd_label in key_decoders:
        top_feats = rho_matrix[cd_col].dropna().abs().sort_values(ascending=False).head(4).index.tolist()
        n_feats = len(top_feats)
        fig, axes = plt.subplots(1, n_feats, figsize=(4.5 * n_feats, 4))
        if n_feats == 1:
            axes = [axes]
        for i, feat in enumerate(top_feats):
            ax = axes[i]
            valid = merged[[feat, cd_col]].dropna()
            ax.scatter(valid[feat], valid[cd_col], s=8, alpha=0.4, c='#4C72B0',
                       edgecolors='none')
            ax.set_xlabel(feat, fontsize=9)
            ax.set_ylabel(f'{cd_label} CD', fontsize=9)
            ax.set_yscale('log')
            rho = rho_matrix.loc[feat, cd_col]
            ax.set_title(f'ρ = {rho:.3f}', fontsize=10)
        fig.suptitle(f'{cd_label}: Top Geometric Predictors of Difficulty', fontsize=11)
        fig.tight_layout()
        fname = f'scatter_top_features_{cd_col.replace("/", "_")}.png'
        fig.savefig(ANALYSIS_DIR / fname, dpi=150)
        plt.close(fig)
        print(f"  Saved {fname}")

    # ── 5. Joint improvement analysis: which features predict improvement? ──
    print("\n" + "=" * 80)
    print("JOINT IMPROVEMENT PREDICTORS")
    print("What geometric features predict that joint training helps?")
    print("=" * 80)

    improvement_corr_rows = []
    joint_models = [c for c in rho_cols if c.startswith('joint_')]

    for decoder_type, single_col in [('sdf', 'sdf_only/sdf'), ('pc', 'pc_only/pc')]:
        if single_col not in merged.columns:
            continue
        for jm_col in joint_models:
            if not jm_col.endswith('/' + decoder_type):
                continue
            # Compute per-shape improvement
            delta_col = f'delta_{jm_col}'
            merged[delta_col] = merged[single_col] - merged[jm_col]

            row = {'comparison': f'{single_col} → {jm_col}'}
            for fc in feat_cols:
                valid = merged[[fc, delta_col]].dropna()
                if len(valid) < 10:
                    continue
                rho, p = stats.spearmanr(valid[fc], valid[delta_col])
                row[fc] = rho
                row[fc + '_p'] = p
            improvement_corr_rows.append(row)

    if improvement_corr_rows:
        imp_df = pd.DataFrame(improvement_corr_rows).set_index('comparison')
        imp_rho_cols = [c for c in imp_df.columns if not c.endswith('_p')]
        print(imp_df[imp_rho_cols].to_string(float_format='%.3f'))
        imp_df.to_csv(ANALYSIS_DIR / 'improvement_feature_correlations.csv', float_format='%.4f')

        # Find which features most predict joint improvement for SDF
        sdf_imp_rows = [r for r in improvement_corr_rows if '/sdf' in r['comparison']]
        if sdf_imp_rows:
            print("\n  Features that predict joint training HELPS SDF (ρ > 0 = joint better):")
            for r in sdf_imp_rows:
                comp = r['comparison']
                feat_rhos = [(fc, r.get(fc, float('nan'))) for fc in feat_cols
                             if not np.isnan(r.get(fc, float('nan')))]
                feat_rhos.sort(key=lambda x: abs(x[1]), reverse=True)
                print(f"\n    {comp}:")
                for fc, rho in feat_rhos[:5]:
                    sign_meaning = 'higher feature → joint helps more' if rho > 0 else 'higher feature → joint helps less'
                    print(f"      {fc:25s}  ρ = {rho:+.3f}  ({sign_meaning})")

        # Scatter: top improvement predictor per joint model
        sdf_single = 'sdf_only/sdf'
        best_joint = None
        best_rho_abs = 0
        for jm_col in joint_models:
            if jm_col.endswith('/sdf'):
                delta_col = f'delta_{jm_col}'
                if delta_col in merged.columns:
                    for fc in feat_cols:
                        valid = merged[[fc, delta_col]].dropna()
                        if len(valid) < 10:
                            continue
                        rho, _ = stats.spearmanr(valid[fc], valid[delta_col])
                        if abs(rho) > best_rho_abs:
                            best_rho_abs = abs(rho)
                            best_joint = jm_col
                            best_feat = fc

        if best_joint:
            delta_col = f'delta_{best_joint}'
            # Show top 4 features for the best joint model
            feat_rhos = []
            for fc in feat_cols:
                valid = merged[[fc, delta_col]].dropna()
                if len(valid) < 10:
                    continue
                rho, _ = stats.spearmanr(valid[fc], valid[delta_col])
                feat_rhos.append((fc, rho))
            feat_rhos.sort(key=lambda x: abs(x[1]), reverse=True)
            top4 = [f for f, _ in feat_rhos[:4]]

            fig, axes = plt.subplots(1, len(top4), figsize=(4.5 * len(top4), 4))
            if len(top4) == 1:
                axes = [axes]
            for i, fc in enumerate(top4):
                ax = axes[i]
                valid = merged[[fc, delta_col]].dropna()
                colors = np.where(valid[delta_col] > 0, '#55A868', '#C44E52')
                ax.scatter(valid[fc], valid[delta_col], s=8, alpha=0.4,
                           c=colors, edgecolors='none')
                ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)
                ax.set_xlabel(fc, fontsize=9)
                ax.set_ylabel('CD improvement (+ = joint better)', fontsize=8)
                rho = dict(feat_rhos)[fc]
                ax.set_title(f'ρ = {rho:.3f}', fontsize=10)
            jm_label = best_joint.replace('/', ' ')
            fig.suptitle(f'What Predicts Joint Training Improvement? (SDF: {jm_label})',
                         fontsize=11)
            fig.tight_layout()
            fig.savefig(ANALYSIS_DIR / 'scatter_improvement_predictors.png', dpi=150)
            plt.close(fig)
            print("\n  Saved scatter_improvement_predictors.png")

        # Same scatter for PC improvement
        pc_single = 'pc_only/pc'
        best_joint_pc = None
        best_rho_abs_pc = 0
        for jm_col in joint_models:
            if jm_col.endswith('/pc'):
                delta_col = f'delta_{jm_col}'
                if delta_col in merged.columns:
                    for fc in feat_cols:
                        valid = merged[[fc, delta_col]].dropna()
                        if len(valid) < 10:
                            continue
                        rho, _ = stats.spearmanr(valid[fc], valid[delta_col])
                        if abs(rho) > best_rho_abs_pc:
                            best_rho_abs_pc = abs(rho)
                            best_joint_pc = jm_col

        if best_joint_pc:
            delta_col = f'delta_{best_joint_pc}'
            feat_rhos_pc = []
            for fc in feat_cols:
                valid = merged[[fc, delta_col]].dropna()
                if len(valid) < 10:
                    continue
                rho, _ = stats.spearmanr(valid[fc], valid[delta_col])
                feat_rhos_pc.append((fc, rho))
            feat_rhos_pc.sort(key=lambda x: abs(x[1]), reverse=True)
            top4_pc = [f for f, _ in feat_rhos_pc[:4]]

            fig, axes = plt.subplots(1, len(top4_pc), figsize=(4.5 * len(top4_pc), 4))
            if len(top4_pc) == 1:
                axes = [axes]
            for i, fc in enumerate(top4_pc):
                ax = axes[i]
                valid = merged[[fc, delta_col]].dropna()
                colors = np.where(valid[delta_col] > 0, '#55A868', '#C44E52')
                ax.scatter(valid[fc], valid[delta_col], s=8, alpha=0.4,
                           c=colors, edgecolors='none')
                ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)
                ax.set_xlabel(fc, fontsize=9)
                ax.set_ylabel('CD improvement (+ = joint better)', fontsize=8)
                rho = dict(feat_rhos_pc)[fc]
                ax.set_title(f'ρ = {rho:.3f}', fontsize=10)
            jm_label_pc = best_joint_pc.replace('/', ' ')
            fig.suptitle(f'What Predicts Joint Training Improvement? (PC: {jm_label_pc})',
                         fontsize=11)
            fig.tight_layout()
            fig.savefig(ANALYSIS_DIR / 'scatter_improvement_predictors_pc.png', dpi=150)
            plt.close(fig)
            print("\n  Saved scatter_improvement_predictors_pc.png")

    # ── 6. Hard-shape profiles ───────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("HARD SHAPE PROFILES")
    print("=" * 80)

    for cd_col, label in [('sdf_only/sdf', 'SDF-only'), ('pc_only/pc', 'PC-only')]:
        if cd_col not in merged.columns:
            continue
        valid = merged[feat_cols + [cd_col]].dropna(subset=[cd_col])
        thresh = valid[cd_col].quantile(0.80)
        hard = valid[valid[cd_col] > thresh]
        easy = valid[valid[cd_col] <= valid[cd_col].quantile(0.20)]

        print(f"\n  {label} — Hard (top 20%, n={len(hard)}) vs Easy (bottom 20%, n={len(easy)}):")
        print(f"  {'Feature':25s} {'Easy mean':>12s} {'Hard mean':>12s} {'Ratio':>8s}  {'Effect':>8s}")
        print("  " + "-" * 70)
        for fc in feat_cols:
            if fc not in valid.columns:
                continue
            easy_mean = easy[fc].mean()
            hard_mean = hard[fc].mean()
            ratio = hard_mean / max(abs(easy_mean), 1e-8)
            # Cohen's d
            pooled_std = np.sqrt((easy[fc].var() + hard[fc].var()) / 2)
            d = (hard_mean - easy_mean) / max(pooled_std, 1e-8)
            print(f"  {fc:25s} {easy_mean:12.4f} {hard_mean:12.4f} {ratio:8.2f}  d={d:+.2f}")

    # ── 7. Profile bar chart ─────────────────────────────────────────────────
    for cd_col, label, color in [('sdf_only/sdf', 'SDF-only', '#DD8452'),
                                  ('pc_only/pc', 'PC-only', '#4C72B0')]:
        if cd_col not in merged.columns:
            continue
        valid = merged[feat_cols + [cd_col]].dropna(subset=[cd_col])
        thresh_hard = valid[cd_col].quantile(0.80)
        thresh_easy = valid[cd_col].quantile(0.20)
        hard = valid[valid[cd_col] > thresh_hard]
        easy = valid[valid[cd_col] <= thresh_easy]

        # Compute z-scored differences for a profile
        diffs = []
        for fc in feat_cols:
            if fc not in valid.columns:
                continue
            pooled_std = np.sqrt((easy[fc].var() + hard[fc].var()) / 2)
            if pooled_std < 1e-8:
                continue
            d = (hard[fc].mean() - easy[fc].mean()) / pooled_std
            diffs.append((fc, d))

        diffs.sort(key=lambda x: abs(x[1]), reverse=True)
        feats_sorted = [f for f, _ in diffs]
        d_vals = [d for _, d in diffs]

        fig, ax = plt.subplots(figsize=(8, max(4, len(feats_sorted) * 0.35)))
        y_pos = range(len(feats_sorted))
        bar_colors = [('#C44E52' if d > 0 else '#55A868') for d in d_vals]
        ax.barh(y_pos, d_vals, color=bar_colors, alpha=0.8, edgecolor='white')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feats_sorted, fontsize=8)
        ax.set_xlabel("Cohen's d (hard − easy)", fontsize=10)
        ax.set_title(f'{label}: Hard vs Easy Shape Profile\n'
                     f'(red = higher in hard shapes, green = lower)', fontsize=10)
        ax.axvline(0, color='black', linewidth=0.5)
        ax.invert_yaxis()
        fig.tight_layout()
        fname = f'bar_hard_profile_{cd_col.replace("/", "_")}.png'
        fig.savefig(ANALYSIS_DIR / fname, dpi=150)
        plt.close(fig)
        print(f"  Saved {fname}")

    print(f"\nAll analysis saved to {ANALYSIS_DIR}/")


# ── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['features', 'analyze', 'all'])
    parser.add_argument('--base_dir', type=Path, default=DEFAULT_BASE_DIR,
                        help='Root dir containing model outputs (default: output/ae)')
    parser.add_argument('--shapenet_root', type=Path, default=None,
                        help='Path to ShapeNet category dir (e.g. .../ShapeNetCore/03001627). '
                             'Required for features phase.')
    args = parser.parse_args()

    if args.phase in ('features', 'all'):
        if args.shapenet_root is None:
            parser.error("--shapenet_root is required for the features phase")
        run_features(base_dir=args.base_dir, shapenet_root=args.shapenet_root)
    if args.phase in ('analyze', 'all'):
        run_analyze(base_dir=args.base_dir)
