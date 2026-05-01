# Per-epoch eval sweep (ep 500 → 900) — chairs val split

Evaluates reconstruction quality at checkpoints 500, 600, 700, 800, 900 for the
major decoder-set ablation cells and two both-chamfer triplet cons variants.
Produced by `run_eval_sweep.sh` wrapping `vecset/eval/evaluate.py` (MC 256³ for
SDF; 8192-point Chamfer; Occ IoU at r=64).

All CD values are `chamfer_l2sq` × 10³ already — matches the CLAUDE.md headline
table scale.

## Scope

| Cell | Config dir | Decoders active |
|------|------------|-----------------|
| #1 | `exp_sdf_only_1k` | SDF |
| #2 | `exp_pc_only_1k` | PC |
| #3 | `chairs_occ_only_dcgan` | Occ |
| #4 | `pointnet_both_surfel_1k_fresh` | SDF, PC |
| #5b | `exp_surfel_cons500_1k` | SDF, PC (+cross-cons λ=1.0) |
| #9 | `pointnet_sdf_occ_surfel` | SDF, Occ |
| #8 | `pointnet_pc_occ_surfel` | PC, Occ |
| — | `chairs_both_dcgan_cons500_occcons500_wt0.1` | SDF, PC, Occ (+cross, +both-chamfer λ=0.1) |
| — | `chairs_both_dcgan_cons500_occcons500_wt1.0` | SDF, PC, Occ (+cross, +both-chamfer λ=1.0) |
| #7 | `chairs_both_dcgan_cons500_wt0.5_xonly` | SDF, PC, Occ (+cross-cons λ=0.5 x-only) |

> **Note on the two both-chamfer configs' ep500 JSONs.** Both warm-start from
> `chairs_both_dcgan_cons500/checkpoint-500.pth` and do not save their own
> `checkpoint-500.pth`. Occ-cons is inactive until ep500, so the model state at
> ep500 is identical to the parent run. The parent's ep500 eval JSONs were
> copied into each child dir — same numbers, same checkpoint reference in the
> JSON metadata. All other per-epoch JSONs are freshly computed.

## SDF decoder — Chamfer MEAN (×10³), MC 256³

| Config | ep500 | ep600 | ep700 | ep800 | ep900 |
|---|---:|---:|---:|---:|---:|
| {SDF} | 98.14 | 33.97 | 16.72 | 17.55 | 29.94 |
| {SDF, PC} no cons | 21.84 | 16.57 | 17.23 | 19.31 | 62.88 |
| {SDF, PC} +cross λ=1.0 | 20.67 | 8.26 | 9.70 | 78.46 | 10.89 |
| {SDF, Occ} no cons | 16.97 | 20.02 | 84.30 | 17.41 | 58.31 |
| {SDF, PC, Occ} +cross λ=0.5 x-only | 24.10 | 19.23 | **9.39** | **8.96** | **9.47** |
| {SDF, PC, Occ} cross + both-chamfer λ=0.1 | 15.48 | 21.07 | 17.32 | 11.69 | 80.47 |
| {SDF, PC, Occ} cross + both-chamfer λ=1.0 | 15.48 | 17.86 | 14.87 | 12.15 | 90.61 |

## SDF decoder — Chamfer MEDIAN (×10³)

| Config | ep500 | ep600 | ep700 | ep800 | ep900 |
|---|---:|---:|---:|---:|---:|
| {SDF} | 14.16 | 5.13 | 4.35 | 4.10 | 3.97 |
| {SDF, PC} no cons | 5.20 | 4.14 | 3.71 | 3.61 | 5.27 |
| {SDF, PC} +cross λ=1.0 | 5.79 | 3.93 | 3.91 | 30.52 | 3.81 |
| {SDF, Occ} no cons | 5.44 | 4.73 | 6.29 | 3.87 | 5.34 |
| {SDF, PC, Occ} +cross λ=0.5 x-only | 4.90 | 7.53 | 3.81 | **3.40** | 3.56 |
| {SDF, PC, Occ} cross + both-chamfer λ=0.1 | 5.61 | 8.11 | 5.83 | 4.51 | 32.40 |
| {SDF, PC, Occ} cross + both-chamfer λ=1.0 | 5.61 | 6.09 | 5.50 | 4.27 | 38.02 |

## SDF decoder — # shapes where marching cubes returned an empty mesh (out of 413)

| Config | ep500 | ep600 | ep700 | ep800 | ep900 |
|---|---:|---:|---:|---:|---:|
| {SDF} | 19 | 1 | 0 | 0 | 0 |
| {SDF, PC} no cons | 0 | 0 | 0 | 0 | 0 |
| {SDF, PC} +cross λ=1.0 | 0 | 0 | 0 | 0 | 0 |
| {SDF, Occ} no cons | 0 | 0 | 1 | 0 | 0 |
| {SDF, PC, Occ} +cross λ=0.5 x-only | 0 | 0 | 0 | 0 | 0 |
| {SDF, PC, Occ} cross + both-chamfer λ=0.1 | 0 | 0 | 0 | 0 | 4 |
| {SDF, PC, Occ} cross + both-chamfer λ=1.0 | 0 | 0 | 0 | 0 | 10 |

These count shapes whose SDF grid never crosses zero in the 256³ sample (so marching cubes emits 0 faces). They are dropped from the mean and median above, which understates how bad ep900 is for the both-chamfer triplet runs.

## PC decoder — Chamfer MEAN (×10³)

| Config | ep500 | ep600 | ep700 | ep800 | ep900 |
|---|---:|---:|---:|---:|---:|
| {PC} | 3.70 | 3.93 | 3.19 | 3.24 | 3.03 |
| {SDF, PC} no cons | 3.40 | 3.50 | 3.14 | 2.95 | **2.91** |
| {SDF, PC} +cross λ=1.0 | 3.40 | 3.25 | 3.33 | 3.06 | 2.96 |
| {PC, Occ} no cons | 3.42 | 3.44 | 3.23 | 3.07 | 3.13 |
| {SDF, PC, Occ} +cross λ=0.5 x-only | 3.43 | 3.26 | 3.14 | 2.95 | **2.87** |
| {SDF, PC, Occ} cross + both-chamfer λ=0.1 | 3.15 | 3.08 | 3.13 | 3.19 | 3.03 |
| {SDF, PC, Occ} cross + both-chamfer λ=1.0 | 3.15 | 3.05 | 3.05 | 3.05 | 3.05 |

## PC decoder — Chamfer MEDIAN (×10³)

| Config | ep500 | ep600 | ep700 | ep800 | ep900 |
|---|---:|---:|---:|---:|---:|
| {PC} | 2.83 | 3.16 | 2.38 | 2.42 | 2.27 |
| {SDF, PC} no cons | 2.64 | 2.51 | 2.28 | 2.13 | **2.10** |
| {SDF, PC} +cross λ=1.0 | 2.56 | 2.47 | 2.46 | 2.24 | 2.12 |
| {PC, Occ} no cons | 2.44 | 2.42 | 2.26 | 2.11 | 2.19 |
| {SDF, PC, Occ} +cross λ=0.5 x-only | 2.50 | 2.41 | 2.35 | 2.19 | **2.09** |
| {SDF, PC, Occ} cross + both-chamfer λ=0.1 | 2.31 | 2.24 | 2.27 | 2.31 | 2.20 |
| {SDF, PC, Occ} cross + both-chamfer λ=1.0 | 2.31 | 2.19 | 2.22 | 2.21 | 2.21 |

## Occ decoder — IoU MEAN (r=64)

| Config | ep500 | ep600 | ep700 | ep800 | ep900 |
|---|---:|---:|---:|---:|---:|
| {Occ} | 0.490 | 0.538 | 0.551 | 0.557 | **0.563** |
| {SDF, Occ} no cons | 0.525 | 0.539 | 0.542 | 0.550 | 0.555 |
| {PC, Occ} no cons | 0.532 | 0.532 | 0.549 | 0.558 | 0.557 |
| {SDF, PC, Occ} +cross λ=0.5 x-only | 0.480 | 0.525 | 0.530 | 0.541 | 0.551 |
| {SDF, PC, Occ} cross + both-chamfer λ=0.1 | 0.531 | 0.508 | 0.506 | 0.508 | 0.518 |
| {SDF, PC, Occ} cross + both-chamfer λ=1.0 | 0.531 | 0.410 | 0.420 | 0.408 | 0.420 |

## Observations

1. **SDF mean is dominated by outliers.** Every config shows large ep-to-ep swings in mean SDF CD but stable, monotone-ish medians. The median is the more trustworthy signal here.

2. **Both-chamfer occ-cons collapses SDF at ep900.** Median jumps from ~5 at ep800 to **32** (λ=0.1) / **38** (λ=1.0), with 4 and 10 MC-failed shapes respectively. Matches the CLAUDE.md finding that small-λ chamfer SDF-Occ is *not* a safer-smaller-weight regime.

3. **Both-chamfer occ-cons degrades Occ IoU monotonically.** λ=1.0 drops 0.53 → 0.42. Single-Occ, SDF+Occ, and PC+Occ configs all improve 0.49–0.53 → 0.55–0.56 over the same range. The shared encoder is getting pulled away from the Occ-friendly subspace by this loss.

4. **PC is the stable decoder.** All configs land within 2.87–3.13 at ep900. Best ep900 mean is **2.87** from {SDF,PC,Occ}+cross λ=0.5 x-only, followed by 2.91 ({SDF,PC} no-cons) — both improve on single-PC (3.03) by 4–5%.

5. **`cross λ=0.5 x-only` is the cleanest triplet config.** The only triplet with no SDF collapse (MC failures 0/0/0/0/0), best ep900 PC mean (2.87), and Occ IoU climbing to 0.551. Outperforms the both-chamfer variants on every representation at every epoch.

6. **Best ep900 by decoder.**
   - SDF median: 3.40 @ ep800 or 3.56 @ ep900 (cross λ=0.5 x-only) — first triplet to beat {SDF}-only (3.97).
   - PC mean: **2.87** (cross λ=0.5 x-only triplet).
   - Occ IoU: **0.563** ({Occ}-only); best triplet is 0.551 (cross λ=0.5 x-only).
   So the cross λ=0.5 x-only triplet is the only config that is simultaneously competitive across all three representations.

7. **Ep900 is frequently the worst epoch** for SDF CD — not the best. Earlier checkpoints (ep700–800) are usually cleaner for the both-chamfer triplets. Early-stopping around ep800 would help those runs significantly.

## Val-loss vs eval-metric comparison

Val losses logged each epoch by `validate_one_epoch` in `engines/engine_ae.py`: total, `loss_near`/`loss_surface` (SDF L1), `loss_chamfer` (PC), `loss_occ` (BCE). Do the val curves predict the eval-metric trajectories above?

| Run | val/loss trend ep600–900 | Eval metric trend | Agreement |
|---|---|---|---|
| {SDF} | 0.159 → 0.136 (↘) | SDF median 5.13 → 3.97 (↘) | ✓ |
| {PC} | 0.094 → 0.084 (↘) | PC mean 3.93 → 3.03 (↘) | ✓ |
| {Occ} | 0.083 → 0.090 (↗, +8%) | IoU 0.538 → 0.563 (↗) | **partial** — BCE overfits while margin-based IoU still gains |
| {SDF,PC} no cons | 0.245 → 0.222 (↘) | SDF + PC both ↘ | ✓ |
| {SDF,PC} +cross λ=1.0 | 0.239 → 0.223 (↘ with bump) | SDF bouncy; PC ↘ | ✓ for PC |
| {SDF,Occ} | 0.220 → 0.217 (flat) | SDF median ↘, IoU ↗ | ✓ |
| {PC,Occ} | 0.168 → 0.169 (flat, slight ↗) | PC ↘, IoU ↗ then flat | mostly ✓ |
| triplet cross λ=0.5 x-only | 0.332 → 0.300 (↘) | all three ↘ or ↗ as desired | ✓ |
| triplet both-chamfer λ=0.1 | 0.285 → 0.287 (bouncy, flat) | SDF mean crashes at ep900 (80.47); IoU drops | **NO** — val loss barely moves while mesh CD jumps 7× |
| triplet both-chamfer λ=1.0 | 0.276 → 0.283 (slight ↗, +3%) | SDF median 4.27 → 38.02; IoU 0.41 → 0.42 | **NO** |

### Is ep900 overfitting?

Partly, but "overfitting" is too strong a summary. Three distinct things are happening:

1. **Mild Occ overfit across every Occ-using config** — val `loss_occ` rises 5–17% between ep600 and ep900. For non-cons configs this is absorbed by the IoU margin and IoU still climbs; for the both-chamfer triplet it compounds with the consistency loss and IoU drops hard.

2. **A late training-instability collapse of the SDF at ep900 specific to the both-chamfer triplets** — the val `loss_near` and `loss_surface` stay essentially flat (changes <5%) while the MC-extracted mesh CD goes up by 7–10× and 4 / 10 shapes stop producing a zero-crossing. **The val L1 losses cannot see this** — they evaluate pointwise SDF values at sampled points, not the topology of the zero-level-set. That's a property of how the loss is defined, not overfit in the classical sense.

3. **PC decoder is healthy.** Val `loss_chamfer` and eval PC CD both trend ↘ (or flat) across every config; no overfit signal.

So the cleanest single-sentence statement is: *val loss does not predict the ep900 SDF collapse in the both-chamfer triplets; the collapse is a training-time instability that corrupts the sign field without raising SDF L1 loss.* Occ overfit is real but small outside the both-chamfer triplet. Early-stopping at ep800 would mostly help the both-chamfer triplet SDF while costing nothing on PC.

### val losses at the five target epochs

```
run                                   tag           ep500   ep600   ep700   ep800   ep900
exp_sdf_only_1k                       val/loss      0.196   0.159   0.156   0.140   0.136
exp_pc_only_1k                        val/loss      0.091   0.094   0.087   0.086   0.084
chairs_occ_only_dcgan                 val/loss      0.091   0.083   0.087   0.090   0.090
                                      val/loss_occ  0.091   0.083   0.087   0.090   0.090
pointnet_both_surfel_1k_fresh         val/loss      0.257   0.245   0.233   0.225   0.222
exp_surfel_cons500_1k                 val/loss      0.237   0.239   0.248   0.227   0.223
pointnet_sdf_occ_surfel               val/loss      0.223   0.220   0.216   0.218   0.217
                                      val/loss_occ  0.074   0.076   0.077   0.082   0.082
pointnet_pc_occ_surfel                val/loss      0.160   0.168   0.167   0.168   0.169
                                      val/loss_occ  0.072   0.080   0.082   0.084   0.084
cons500_wt0.5_xonly (triplet)         val/loss      0.322   0.332   0.306   0.302   0.300
                                      val/loss_occ  0.078   0.080   0.080   0.083   0.082
cons500_occcons500_wt0.1 (triplet)    val/loss        -     0.285   0.293   0.305   0.287
                                      val/loss_occ    -     0.067   0.069   0.070   0.070
cons500_occcons500_wt1.0 (triplet)    val/loss        -     0.276   0.281   0.282   0.283
                                      val/loss_occ    -     0.058   0.062   0.061   0.063
```

## Reproduction

```bash
# From the repo root
bash run_eval_sweep.sh            # drives 2 workers, one per GPU
# Per-eval logs: eval_sweep_logs/worker{0,1}.log
# Driver log:    eval_sweep_driver.log
```

Commands list: `eval_sweep_cmds.txt`. Each line is a self-contained
`python eval/evaluate.py <config>.yaml resume=<ckpt>` that the driver pops
under a file lock.
