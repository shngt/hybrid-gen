"""Per-shape decoder complementarity analysis.

Two phases:
  python analysis/analyze_per_shape.py evaluate --data_folder /path/to/shapenet_npz
  python analysis/analyze_per_shape.py analyze
  python analysis/analyze_per_shape.py all --data_folder /path/to/shapenet_npz
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import models as model_registry
from utils.geometry import query_sdf_grid, extract_mesh, sample_mesh_points, chamfer_l2sq
from utils.config import load_config
from utils.model_builder import build_model, load_checkpoint, encode as model_encode
from analysis.model_registry import MODELS, DEFAULT_BASE_DIR


# ── Phase 1: Evaluate ────────────────────────────────────────────────────────

def load_gt_point_clouds(data_folder: str, n_points: int):
    """Load val shapes once with fixed seed so GT is identical across models."""
    csv_path = Path(data_folder) / 'shapenet_val.csv'
    entries = []
    with open(csv_path) as f:
        for row in csv.reader(f):
            npz_path = str(Path(data_folder) / row[0] / (row[1] + '.npz'))
            entries.append(npz_path)

    rng = np.random.default_rng(42)
    results = []
    for npz_path in tqdm(entries, desc='Loading GT'):
        with np.load(npz_path) as d:
            surface = d['surface_points']
            surface_normals = d['surface_normals']
        ind = rng.choice(surface.shape[0], n_points, replace=False)
        gt_pc = surface[ind].astype(np.float32)
        enc_ind = rng.choice(surface.shape[0], 8192, replace=False)
        enc_surface = surface[enc_ind].astype(np.float32)
        enc_normals = surface_normals[enc_ind].astype(np.float32)
        results.append((npz_path, gt_pc, enc_surface, enc_normals))
    return results


def evaluate_model(model_name, model_info, shapes, resolution, n_points, device, base_dir):
    """Evaluate one model on all shapes. Returns list of (path, decoder, cd) tuples."""
    output_dir = base_dir / model_info['dir']
    ckpt_path = output_dir / 'checkpoint-999.pth'
    config_path = output_dir / 'config.yaml'

    if not ckpt_path.exists():
        print(f"  [SKIP] {model_name}: no checkpoint at {ckpt_path}")
        return []

    cfg = load_config(str(config_path))

    if cfg.model.arch == 'pointnet_deepsdf_256':
        from omegaconf import OmegaConf
        OmegaConf.update(cfg, 'model.arch', 'pointnet_deepsdf')

    model = build_model(cfg, device)
    model.eval()
    load_checkpoint(model, str(ckpt_path))
    use_normals = cfg.model.use_normals
    print(f"  Loaded {model_name} ({model_info['dir']}), use_normals={use_normals}")

    rows = []
    for npz_path, gt_pc, enc_surface, enc_normals in tqdm(shapes, desc=f'  {model_name}', leave=False):
        surface_t = torch.from_numpy(enc_surface).unsqueeze(0).to(device)
        normals_t = torch.from_numpy(enc_normals).unsqueeze(0).to(device)

        with torch.no_grad():
            latent = model_encode(model, surface_t, normals_t, use_normals)

        # PC decoder
        if model_info['pc']:
            pc_out = model.pc_decoder(latent).squeeze(0).detach().cpu().numpy()
            pred_pts = pc_out[:, :3]
            cd = chamfer_l2sq(pred_pts, gt_pc)
            rows.append((npz_path, model_name, 'pc', cd))

        # SDF decoder (marching cubes)
        if model_info['sdf']:
            sdf_vol = query_sdf_grid(model, latent, resolution, device)
            mesh = extract_mesh(sdf_vol, resolution)
            if mesh is not None and len(mesh.faces) > 0:
                pred_pts = sample_mesh_points(mesh, n_points)
                cd = chamfer_l2sq(pred_pts, gt_pc)
            else:
                cd = float('nan')
            rows.append((npz_path, model_name, 'sdf', cd))

    del model
    torch.cuda.empty_cache()
    return rows


def run_evaluate(base_dir, data_folder, model_names=None, resolution=128, n_points=8192):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Auto-detect data_folder from first model config if not provided
    if data_folder is None:
        for info in MODELS.values():
            cfg_path = base_dir / info['dir'] / 'config.yaml'
            if cfg_path.exists():
                cfg = load_config(str(cfg_path))
                data_folder = cfg.data.folder
                break
    if data_folder is None:
        raise ValueError("--data_folder is required (could not auto-detect from model configs)")

    csv_path = base_dir / 'per_shape_chamfer.csv'

    print(f"Data folder: {data_folder}")
    shapes = load_gt_point_clouds(data_folder, n_points)
    print(f"Loaded {len(shapes)} val shapes")

    models_to_eval = {k: v for k, v in MODELS.items()
                      if model_names is None or k in model_names}

    all_rows = []
    for model_name, model_info in models_to_eval.items():
        print(f"\nEvaluating {model_name}...")
        rows = evaluate_model(model_name, model_info, shapes, resolution, n_points, device, base_dir)
        all_rows.extend(rows)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['shape_path', 'model_name', 'decoder_type', 'chamfer_distance'])
        for row in all_rows:
            writer.writerow(row)
    print(f"\nSaved {len(all_rows)} rows to {csv_path}")


# ── Phase 2: Analyze ─────────────────────────────────────────────────────────

def run_analyze(base_dir):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import stats

    CSV_PATH = base_dir / 'per_shape_chamfer.csv'
    ANALYSIS_DIR = base_dir / 'analysis'
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CSV_PATH)
    df = df.dropna(subset=['chamfer_distance'])
    print(f"Loaded {len(df)} rows ({df['shape_path'].nunique()} shapes, "
          f"{df['model_name'].nunique()} models)")

    df['col'] = df['model_name'] + '/' + df['decoder_type']
    wide = df.pivot(index='shape_path', columns='col', values='chamfer_distance')

    # ── Analysis 1: Summary table ─────────────────────────────────────────────
    print("\n" + "="*80)
    print("ANALYSIS 1: Summary Statistics (CD x 10^3)")
    print("="*80)
    summary_rows = []
    for col in sorted(wide.columns):
        vals = wide[col].dropna()
        summary_rows.append({
            'model_decoder': col,
            'n': len(vals),
            'mean': vals.mean(),
            'median': vals.median(),
            'std': vals.std(),
            'p90': vals.quantile(0.90),
            'p95': vals.quantile(0.95),
        })
    summary = pd.DataFrame(summary_rows)
    print(summary.to_string(index=False, float_format='%.3f'))
    summary.to_csv(ANALYSIS_DIR / 'summary_stats.csv', index=False, float_format='%.4f')

    # ── Analysis 2: Cross-decoder complementarity ─────────────────────────────
    print("\n" + "="*80)
    print("ANALYSIS 2: Cross-Decoder Complementarity")
    print("="*80)

    pc_col = 'pc_only/pc'
    sdf_col = 'sdf_only/sdf'
    rho = None
    both = None
    set_a = set_b = overlap = None

    if pc_col in wide.columns and sdf_col in wide.columns:
        both = wide[[pc_col, sdf_col]].dropna()

        pc_thresh = both[pc_col].quantile(0.80)
        sdf_thresh = both[sdf_col].quantile(0.80)
        set_a = both[both[pc_col] > pc_thresh]
        set_b = both[both[sdf_col] > sdf_thresh]

        print(f"\nPC-hard set (Set A): {len(set_a)} shapes (CD > {pc_thresh:.3f})")
        print(f"  Mean PC-only CD on Set A:  {set_a[pc_col].mean():.3f}")
        print(f"  Mean SDF-only CD on Set A: {set_a[sdf_col].mean():.3f}")

        print(f"\nSDF-hard set (Set B): {len(set_b)} shapes (CD > {sdf_thresh:.3f})")
        print(f"  Mean SDF-only CD on Set B: {set_b[sdf_col].mean():.3f}")
        print(f"  Mean PC-only CD on Set B:  {set_b[pc_col].mean():.3f}")

        overlap = set(set_a.index) & set(set_b.index)
        print(f"\nOverlap (both hard): {len(overlap)} shapes "
              f"({len(overlap)/max(len(set_a),1)*100:.0f}% of each set)")

        rho, p_val = stats.spearmanr(both[pc_col], both[sdf_col])
        print(f"\nSpearman correlation (PC-only vs SDF-only per-shape CD): "
              f"rho = {rho:.3f}, p = {p_val:.2e}")
    else:
        print("  [SKIP] Missing pc_only/pc or sdf_only/sdf columns")
        p_val = None

    # ── Analysis 3: Joint training improvement on weak cases ──────────────────
    print("\n" + "="*80)
    print("ANALYSIS 3: Joint Training Improvement on Weak Cases")
    print("="*80)

    report_lines = []
    report_lines.append("Per-Shape Decoder Complementarity Analysis Report")
    report_lines.append("=" * 60)

    joint_models = [m for m in MODELS if m.startswith('joint_')]

    if pc_col in wide.columns:
        pc_thresh = wide[pc_col].quantile(0.80)
        pc_hard_idx = wide[wide[pc_col] > pc_thresh].index

        print(f"\n--- PC-hard shapes ({len(pc_hard_idx)}): joint PC decoder improvement ---")
        for jm in joint_models:
            jpc_col = f'{jm}/pc'
            if jpc_col not in wide.columns:
                continue
            sub = wide.loc[pc_hard_idx, [pc_col, jpc_col]].dropna()
            if len(sub) == 0:
                continue
            baseline = sub[pc_col]
            joint = sub[jpc_col]
            delta = baseline - joint
            improved = (delta > 0).sum()
            try:
                wilcoxon_stat, wilcoxon_p = stats.wilcoxon(baseline, joint, alternative='greater')
            except ValueError:
                wilcoxon_p = float('nan')
            print(f"  {jm}: mean delta={delta.mean():.3f}, "
                  f"improved {improved}/{len(sub)} ({improved/len(sub)*100:.0f}%), "
                  f"Wilcoxon p={wilcoxon_p:.3e}")

    if sdf_col in wide.columns:
        sdf_thresh = wide[sdf_col].quantile(0.80)
        sdf_hard_idx = wide[wide[sdf_col] > sdf_thresh].index

        print(f"\n--- SDF-hard shapes ({len(sdf_hard_idx)}): joint SDF decoder improvement ---")
        for jm in joint_models:
            jsdf_col = f'{jm}/sdf'
            if jsdf_col not in wide.columns:
                continue
            sub = wide.loc[sdf_hard_idx, [sdf_col, jsdf_col]].dropna()
            if len(sub) == 0:
                continue
            baseline = sub[sdf_col]
            joint = sub[jsdf_col]
            delta = baseline - joint
            improved = (delta > 0).sum()
            try:
                wilcoxon_stat, wilcoxon_p = stats.wilcoxon(baseline, joint, alternative='greater')
            except ValueError:
                wilcoxon_p = float('nan')
            print(f"  {jm}: mean delta={delta.mean():.3f}, "
                  f"improved {improved}/{len(sub)} ({improved/len(sub)*100:.0f}%), "
                  f"Wilcoxon p={wilcoxon_p:.3e}")

    # ── Analysis 4: Failure rate reduction ──────────────────────────────────────
    print("\n" + "="*80)
    print("ANALYSIS 4: Failure Rate Reduction (SDF decoder)")
    print("="*80)
    for thresh in [10, 20, 50]:
        print(f"\n  Shapes with CD > {thresh}:")
        for col in sorted(wide.columns):
            if '/sdf' not in col:
                continue
            vals = wide[col].dropna()
            n_bad = (vals > thresh).sum()
            print(f"    {col:40s}: {n_bad:3d}/{len(vals)} ({n_bad/len(vals)*100:5.1f}%)")

    # ── Analysis 5: Visualizations ────────────────────────────────────────────
    print("\n" + "="*80)
    print("ANALYSIS 5: Generating Visualizations")
    print("="*80)

    colors = {'pc': '#4C72B0', 'sdf': '#DD8452'}

    # ── Fig 1: PC-only vs SDF-only scatter ──────────────────────────────────
    if both is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

        ax1.scatter(both[pc_col], both[sdf_col], alpha=0.45, s=18, c='#4C72B0', edgecolors='white', linewidth=0.3)
        lo = min(both[pc_col].min(), both[sdf_col].min()) * 0.8
        hi = max(both[pc_col].max(), both[sdf_col].max()) * 1.2
        ax1.plot([lo, hi], [lo, hi], 'k--', alpha=0.3, linewidth=1, label='y = x')
        ax1.set_xscale('log'); ax1.set_yscale('log')
        ax1.set_xlabel('PC-only CD (x10^3)', fontsize=11)
        ax1.set_ylabel('SDF-only CD (x10^3)', fontsize=11)
        ax1.set_title('Per-Shape: PC-only vs SDF-only (log scale)', fontsize=11)
        ax1.legend(fontsize=9)
        ax1.text(0.05, 0.95, f'rho = {rho:.2f}', transform=ax1.transAxes,
                 fontsize=10, va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        clip = max(both[pc_col].quantile(0.95), both[sdf_col].quantile(0.95)) * 1.1
        ax2.scatter(both[pc_col], both[sdf_col], alpha=0.45, s=18, c='#4C72B0', edgecolors='white', linewidth=0.3)
        ax2.plot([0, clip], [0, clip], 'k--', alpha=0.3, linewidth=1, label='y = x')
        ax2.set_xlim(0, clip); ax2.set_ylim(0, clip)
        ax2.set_xlabel('PC-only CD (x10^3)', fontsize=11)
        ax2.set_ylabel('SDF-only CD (x10^3)', fontsize=11)
        ax2.set_title('Zoomed to 95th percentile (linear)', fontsize=11)
        ax2.legend(fontsize=9)
        n_above = ((both[sdf_col] > clip) | (both[pc_col] > clip)).sum()
        ax2.text(0.05, 0.95, f'{n_above} outliers clipped', transform=ax2.transAxes,
                 fontsize=9, va='top', color='gray')

        fig.tight_layout()
        fig.savefig(ANALYSIS_DIR / 'scatter_pc_vs_sdf.png', dpi=150)
        plt.close(fig)
        print("  Saved scatter_pc_vs_sdf.png")

    # ── Fig 2: Single vs Joint scatter ───────────────────────────────────────
    for decoder_type, single_col, label in [('pc', pc_col, 'PC'), ('sdf', sdf_col, 'SDF')]:
        if single_col not in wide.columns:
            continue
        n_jm = len(joint_models)
        ncols = min(3, n_jm)
        nrows = (n_jm + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 5*nrows))
        if n_jm == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        for idx, jm in enumerate(joint_models):
            jcol = f'{jm}/{decoder_type}'
            if jcol not in wide.columns:
                continue
            ax = axes[idx]
            sub = wide[[single_col, jcol]].dropna()
            improved = (sub[jcol] < sub[single_col]).sum()
            frac = improved / len(sub) * 100

            ax.scatter(sub[single_col], sub[jcol], alpha=0.35, s=12,
                       c='#55A868' if frac > 55 else '#C44E52', edgecolors='white', linewidth=0.2)
            lo = min(sub[single_col].min(), sub[jcol].min()) * 0.8
            hi = max(sub[single_col].max(), sub[jcol].max()) * 1.2
            ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.4, linewidth=1)
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.set_xlabel(f'{label}-only CD', fontsize=9)
            ax.set_ylabel(f'{jm} CD', fontsize=9)
            ax.set_title(f'{jm}\n{improved}/{len(sub)} improved ({frac:.0f}%)', fontsize=9)
        for idx in range(len(joint_models), len(axes)):
            axes[idx].set_visible(False)
        fig.suptitle(f'{label} Decoder: Single-Decoder vs Joint Training (log scale)', fontsize=12, y=1.02)
        fig.tight_layout()
        fig.savefig(ANALYSIS_DIR / f'scatter_single_vs_joint_{decoder_type}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved scatter_single_vs_joint_{decoder_type}.png")

    # ── Fig 3: Improvement histograms ──────────────────────────────────────
    for decoder_type, single_col, label in [('pc', pc_col, 'PC'), ('sdf', sdf_col, 'SDF')]:
        if single_col not in wide.columns:
            continue
        n_jm = len(joint_models)
        ncols = min(3, n_jm)
        nrows = (n_jm + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5*ncols, 4*nrows))
        if n_jm == 1:
            axes = [axes]
        else:
            axes = axes.flatten()
        for idx, jm in enumerate(joint_models):
            jcol = f'{jm}/{decoder_type}'
            if jcol not in wide.columns:
                continue
            ax = axes[idx]
            sub = wide[[single_col, jcol]].dropna()
            delta = sub[single_col] - sub[jcol]
            lo_clip, hi_clip = delta.quantile(0.02), delta.quantile(0.98)
            delta_clipped = delta.clip(lo_clip, hi_clip)
            ax.hist(delta_clipped, bins=40, alpha=0.75, color='#55A868', edgecolor='white', linewidth=0.3)
            ax.axvline(0, color='red', linestyle='-', alpha=0.8, linewidth=1.5)
            ax.axvline(delta.median(), color='blue', linestyle='--', alpha=0.8, linewidth=1.5,
                       label=f'median={delta.median():.2f}')
            ax.set_xlabel('CD improvement (+ = joint better)', fontsize=9)
            ax.set_ylabel('Count', fontsize=9)
            frac = (delta > 0).sum() / len(delta) * 100
            ax.set_title(f'{jm}\n{frac:.0f}% improved', fontsize=9)
            ax.legend(fontsize=8, loc='upper left')
        for idx in range(len(joint_models), len(axes)):
            axes[idx].set_visible(False)
        fig.suptitle(f'{label} Decoder: Per-Shape CD Improvement (single - joint)', fontsize=12, y=1.02)
        fig.tight_layout()
        fig.savefig(ANALYSIS_DIR / f'hist_improvement_{decoder_type}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved hist_improvement_{decoder_type}.png")

    # ── Fig 4: Bar chart ────────────────────────────────────────────────────
    models_order = ['pc_only', 'sdf_only'] + joint_models
    short_names = {
        'pc_only': 'PC only', 'sdf_only': 'SDF only',
        'joint_surfel': 'Joint\nsurfel', 'joint_crosscons_ramp': 'Joint\nCC-ramp',
        'joint_crosscons_unified': 'Joint\nCC-unified', 'joint_voxel': 'Joint\nvoxel',
        'joint_nosurfel': 'Joint\nno-surfel',
    }

    fig, (ax_main, ax_zoom) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={'width_ratios': [3, 2]})
    for ax, use_median, title_suffix in [(ax_main, True, 'Median'), (ax_zoom, False, 'Mean')]:
        x_pos = np.arange(len(models_order))
        width = 0.35
        pc_vals, sdf_vals = [], []
        for m in models_order:
            for dt, arr in [('pc', pc_vals), ('sdf', sdf_vals)]:
                col = f'{m}/{dt}'
                if col in wide.columns:
                    arr.append(wide[col].median() if use_median else wide[col].mean())
                else:
                    arr.append(0)

        bars1 = ax.bar(x_pos - width/2, pc_vals, width, label='PC decoder',
                        color=colors['pc'], alpha=0.85, edgecolor='white', linewidth=0.5)
        bars2 = ax.bar(x_pos + width/2, sdf_vals, width, label='SDF decoder',
                        color=colors['sdf'], alpha=0.85, edgecolor='white', linewidth=0.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([short_names.get(m, m) for m in models_order], fontsize=8)
        ax.set_ylabel(f'{title_suffix} CD (x10^3)', fontsize=10)
        ax.set_title(f'{title_suffix} Chamfer Distance by Model', fontsize=11)
        ax.legend(fontsize=9)
        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width()/2, h + 0.1, f'{h:.2f}',
                            ha='center', va='bottom', fontsize=7)
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / 'bar_cd_comparison.png', dpi=150)
    plt.close(fig)
    print("  Saved bar_cd_comparison.png")

    # ── Fig 5: Failure rate bar chart ────────────────────────────────────────
    thresholds = [10, 20, 50]
    sdf_cols_ordered = [f'{m}/sdf' for m in models_order if f'{m}/sdf' in wide.columns]
    sdf_names = [c.replace('/sdf', '') for c in sdf_cols_ordered]
    sdf_short = [short_names.get(n, n) for n in sdf_names]

    fig, axes = plt.subplots(1, len(thresholds), figsize=(5*len(thresholds), 5))
    if len(thresholds) == 1:
        axes = [axes]
    cmap = plt.cm.Set2
    for i, (thresh, ax) in enumerate(zip(thresholds, axes)):
        rates = []
        for col in sdf_cols_ordered:
            vals = wide[col].dropna()
            rates.append((vals > thresh).sum() / len(vals) * 100)
        bar_colors = [cmap(j) for j in range(len(rates))]
        bars = ax.bar(range(len(rates)), rates, color=bar_colors, edgecolor='white', linewidth=0.5)
        ax.set_xticks(range(len(rates)))
        ax.set_xticklabels(sdf_short, fontsize=8)
        ax.set_ylabel('% of shapes', fontsize=10)
        ax.set_title(f'SDF Failure Rate (CD > {thresh})', fontsize=11)
        for bar, r in zip(bars, rates):
            if r > 0:
                ax.text(bar.get_x() + bar.get_width()/2, r + 0.5, f'{r:.0f}%',
                        ha='center', va='bottom', fontsize=8)
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / 'bar_failure_rate.png', dpi=150)
    plt.close(fig)
    print("  Saved bar_failure_rate.png")

    # ── Fig 6: Box plots ────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for ax, decoder_type, title in [(ax1, 'pc', 'PC Decoder'), (ax2, 'sdf', 'SDF Decoder')]:
        cols = [f'{m}/{decoder_type}' for m in models_order if f'{m}/{decoder_type}' in wide.columns]
        if not cols:
            ax.set_visible(False)
            continue
        data_for_box = [wide[c].dropna().values for c in cols]
        labels = [short_names.get(c.replace(f'/{decoder_type}', ''), c) for c in cols]
        bp = ax.boxplot(data_for_box, labels=labels, patch_artist=True, showfliers=True,
                        flierprops=dict(marker='.', markersize=3, alpha=0.3))
        for patch in bp['boxes']:
            patch.set_facecolor(colors[decoder_type])
            patch.set_alpha(0.6)
        ax.set_yscale('log')
        ax.set_ylabel('CD (x10^3, log scale)', fontsize=10)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis='x', labelsize=8)
    fig.suptitle('Per-Shape CD Distribution (log scale)', fontsize=12)
    fig.tight_layout()
    fig.savefig(ANALYSIS_DIR / 'boxplot_distributions.png', dpi=150)
    plt.close(fig)
    print("  Saved boxplot_distributions.png")

    # ── Text report ───────────────────────────────────────────────────────────
    report_lines.append(f"\nSummary statistics saved to {ANALYSIS_DIR / 'summary_stats.csv'}")
    report_lines.append(f"Figures saved to {ANALYSIS_DIR}/\n")

    if both is not None:
        report_lines.append("=" * 60)
        report_lines.append("CROSS-DECODER COMPLEMENTARITY")
        report_lines.append("=" * 60)
        report_lines.append(f"Spearman rho(PC-only, SDF-only) = {rho:.3f} (p={p_val:.2e})")
        report_lines.append(f"\nPC-hard set (top 20% worst for PC-only): {len(set_a)} shapes")
        report_lines.append(f"  PC-only mean CD:  {set_a[pc_col].mean():.3f}")
        report_lines.append(f"  SDF-only mean CD: {set_a[sdf_col].mean():.3f}")
        report_lines.append(f"\nSDF-hard set (top 20% worst for SDF-only): {len(set_b)} shapes")
        report_lines.append(f"  SDF-only mean CD: {set_b[sdf_col].mean():.3f}")
        report_lines.append(f"  PC-only mean CD:  {set_b[pc_col].mean():.3f}")
        report_lines.append(f"\nOverlap: {len(overlap)} shapes ({len(overlap)/len(set_a)*100:.0f}% of each set)")

    with open(ANALYSIS_DIR / 'report.txt', 'w') as f:
        f.write('\n'.join(report_lines) + '\n')
    print(f"\nReport saved to {ANALYSIS_DIR / 'report.txt'}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['evaluate', 'analyze', 'all'])
    parser.add_argument('--base_dir', type=Path, default=DEFAULT_BASE_DIR,
                        help='Root dir containing model output folders (default: output/ae)')
    parser.add_argument('--data_folder', type=str, default=None,
                        help='Path to shapenet_npz (required for evaluate, auto-detected if omitted)')
    parser.add_argument('--models', nargs='*', default=None,
                        help='Subset of model names to evaluate (default: all)')
    parser.add_argument('--resolution', type=int, default=128)
    parser.add_argument('--n_points', type=int, default=8192)
    args = parser.parse_args()

    if args.phase in ('evaluate', 'all'):
        run_evaluate(base_dir=args.base_dir, data_folder=args.data_folder,
                     model_names=args.models, resolution=args.resolution,
                     n_points=args.n_points)
    if args.phase in ('analyze', 'all'):
        run_analyze(base_dir=args.base_dir)
