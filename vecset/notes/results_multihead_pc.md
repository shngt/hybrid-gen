# Multi-head PC decoder (arXiv 2505.19057) — SDF+PC-only runs

**TL;DR (round 1, no-cons):** multi-head PC decoder improves PC CD ~8%
(2.95 → 2.73 mean, 2.14 → 1.98 med) with lower variance, for ~zero parameter
cost; **2.73 is the best PC number in the project so far** (previous best 2.85,
cross-cons λ=1.0 in the dcgan family). SDF is unchanged within outlier noise.
Equal-split and multi-scale variants perform identically on PC.

## Motivation
Pivot to SDF+PC-only training (occ decoder regresses SDF: it dominates encoder
gradients ~9× and pushes latents low-rank). First step toward multi-scale PC
outputs: "Less is More" multi-head decoder — M parallel FC heads on the shared
latent, each emits a subset of points, final cloud = concat. Loss (paper Eq. 5)
= mean over heads of bidirectional Chamfer (surfel loss here) between each
head's output and the FULL 8192-pt GT cloud, so every head must cover the whole
shape. Paper: consistent CD/HD/F1 gains, large EMD gains, with just M=2.

## Runs
| Run | pc_head_sizes | cross-cons | concat | pc_decoder params | Notes |
|-----|--------------|-----------|--------|-------------------|-------|
| `pointnet_both_surfel_1k_fresh` (baseline, done) | — (single head) | — | 8192 | 12.76M | existing run |
| `pointnet_both_surfel_1k_mh4096x2` (done 2026-06-11) | [4096, 4096] | — | 8192 | 12.90M | paper-faithful equal split, parameter-matched (+0.13M = one extra hidden stack) |
| `pointnet_both_surfel_1k_mh2048_8192` (done 2026-06-11) | [2048, 8192] | — | 10240 | 16.05M | multi-scale: coarse + fine head |
| `pointnet_both_surfel_1k_cross100_wt0.5` (launched 2026-06-11) | — (single head) | ep100, λ=0.5, λ_n=0.1, bidir | 8192 | 12.76M | no-occ counterpart of `chairs_both_dcgan_cross100_wt0.5`; completes the 2×2 |
| `pointnet_both_surfel_1k_mh4096x2_cross100_wt0.5` (launched 2026-06-11) | [4096, 4096] | ep100, λ=0.5, λ_n=0.1, bidir | 8192 | 12.90M | multi-head + best cons recipe; cross-cons consumes the concat cloud |

All: pointnet_deepsdf, use_normals (surfel), active [sdf, pc], 1000 ep,
bs 32 accum 2, blr 5e-4, wd 1e-4.

## Epoch-999 val (subsampled-2048 proxies, no-cons runs)
| | baseline | mh4096x2 | mh2048_8192 |
|---|---|---|---|
| val_loss_chamfer_concat | 0.0825 | **0.0816** | 0.0824 |
| val_loss_normal_pc | 0.828 | 0.811 | **0.801** |
| val_loss_near / surface (SDF) | 0.0131 / 0.0067 | identical | identical |

SDF side bit-identical across runs → PC decoder structure doesn't perturb the
shared encoder (unlike occ). In the multi-scale run the coarse 2048 head is
individually better than the fine head (CD 0.0789 vs 0.0827, normals 0.78 vs
0.82) — each head covers the whole shape.

## Metrics caveats
- `val/loss_chamfer` in mh runs = Eq. 5 per-head average (the trained quantity),
  NOT comparable to single-head runs. Use `val/loss_chamfer_concat` (concat
  cloud vs GT, computed under no_grad) for run-to-run comparison.
- Per-head scalars: `loss_chamfer_h{i}`, `loss_normal_pc_h{i}`. Both sides of
  Chamfer subsample to 2048, so per-head values are density-comparable to the
  single-head log (the 2048-pt head in the multi-scale run skips pred-side
  subsampling).
- Final eval: `eval/evaluate_mesh.py` PC path uses `model.pc_decoder(latent)`
  which returns the concat cloud — directly comparable.

## Implementation
- `models/pointnet_ae.py`: `MultiHeadPointCloudDecoder` (ModuleList of
  `PointCloudDecoder`); built when `decoder.pc_head_sizes` is set, else exact
  single-head module tree (old checkpoints load unchanged). `forward()` returns
  concat (drop-in for all eval/viz callers); model forward also emits
  `result['pc_heads']` for the engine.
- `engines/engine_ae.py`: `multihead_pc_loss()` (Eq. 5; normals normalized per
  head); train/val branches on `'pc_heads' in outputs`. Cross-consistency keeps
  consuming the concat cloud — unchanged.
- Config key wired in both `train.py` and `utils/model_builder.py`.

## Results — round 1, ep999 (val 413 shapes, CD ×10³, SDF via MC 256³)
| Run | SDF mean | SDF med | SDF std | PC mean | PC med | PC std |
|-----|---------|---------|---------|---------|--------|--------|
| baseline (`_fresh`, single-head) | 16.51 | 3.57 | 38.29 | 2.95 | 2.14 | 3.70 |
| `mh4096x2` | 17.63 | **3.44** | 49.71 | **2.73** | 1.98 | 3.24 |
| `mh2048_8192` | 17.46 | 3.50 | 43.72 | **2.73** | **1.97** | 3.28 |

- **PC: −7.5% mean, −8% median, lower std for both multi-head variants.** The
  gain is much larger than the train-time proxy suggested (concat-chamfer val
  scalar showed only ~1%) — the full-cloud (8192 vs 8192) eval CD rewards the
  improved coverage/uniformity that 2048-subsampled proxies wash out.
- Equal-split vs multi-scale: identical PC quality — head-size allocation
  doesn't matter at this scale, parallelism does (consistent with the paper's
  "number of heads > head config" reading).
- **SDF: unchanged within outlier noise.** Medians slightly better
  (3.44/3.50 vs 3.57), means slightly worse with bigger std — the no-cons SDF
  mean is dominated by a few catastrophic MC-topology shapes (std ≫ mean) and
  val SDF losses were bit-identical across runs, so the mean differences are
  tail luck, not a systematic effect. Round 2 (cross-cons) targets this.
- PC 2.73 beats every PC number in the project to date, including all
  cross-cons and occ-bearing variants (prev best 2.85).

## Results — round 2 (cross100_wt0.5 2×2)

**STATUS (2026-12-14): both runs TRAINED to ep999, NEITHER EVALUATED.**
`pointnet_both_surfel_1k_cross100_wt0.5` (15h57m) and
`pointnet_both_surfel_1k_mh4096x2_cross100_wt0.5` (16h47m) both have
`checkpoint-999.pth` and clean final val logs. Neither directory contains
`eval_mesh_r256_val.json` or `eval_pc_val.json`. The round-2 questions are
unanswered purely because the evals were never launched.

### Epoch-999 val scalars (all that exists)

| | no cons (mh4096x2) | single-head + cross | mh4096x2 + cross |
|---|---|---|---|
| `val/loss_chamfer_concat` | 0.0816 | 0.0830 (single-head) | 0.0820 |
| `val/loss_vol` | 0.0100 | 0.0103 | 0.0102 |
| `val/loss_near_p99` | 0.0734 | 0.0746 | **0.0737** |
| `val/pred_neg_frac` | 0.4347 | **0.3415** | 0.4792 |
| `val/loss_normal_pc` | 0.811 | 0.850 | 0.824 |

**One signal worth acting on.** `pred_neg_frac` is the most reliable detector of
field collapse / contraction in this project. Cross-cons on a SINGLE head drops it
21% below the no-cons reference (0.342 vs 0.435) — the contraction signature seen
across the occ-bearing family. With multi-head it moves the OTHER way, to 0.479.
If that holds under marching cubes, multi-head doesn't merely stack with
cross-cons, it *protects against* the contraction cross-cons otherwise induces.
Unconfirmed — a prediction from one scalar.

`loss_near_p99` (best proxy for SDF Chamfer median) slightly favours mh + cross
(0.0737 vs 0.0746).

### To close it

```bash
conda activate vecset && cd vecset
python eval/evaluate_mesh.py configs/pointnet_both_surfel_1k_cross100_wt0.5.yaml --resolution 256
python eval/evaluate_mesh.py configs/pointnet_both_surfel_1k_mh4096x2_cross100_wt0.5.yaml --resolution 256
```

One invocation scores SDF and PC together (both decoders active). Key questions:
does cross-cons fix the SDF tail without occ (dcgan family: 17.3 → 8.1, no-occ
baseline 16.5)? Does multi-head stack with cross-cons on PC? Does the concat cloud
make cross-cons stronger or weaker?

Full thread write-up: `results_sdf_pc.md`.
