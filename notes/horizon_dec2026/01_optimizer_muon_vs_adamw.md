# 01 — Optimizer: Muon vs AdamW (SDF-only and joint_nvf)

## Setup
- Script: `crossdecode_reimpl/submit_horizon_muon.slurm` (`MODE` sdf | joint_nvf, `OPTIM` muon | adamw, `PC_WEIGHT`, `SEED`). Output dir `output/<mode>_<optim>[_pcw<W>]_s<seed>`.
- Shared: effective batch 256 (bs 32 × accum 2 × 4 GPU), warmup 5, grad clip 1, 1000 epochs, ckpt every 5 epochs.
- Muon: muon_lr 1.5e-4 (2-D trunk weights), adamw_lr 5e-5 (rest). AdamW: blr 5e-5.
- joint_nvf loss: `vol + 10·near + surface + pc_weight·pc`. The SDF head sees [1024 vol, 1024 near] + surface points; the point head sees 2048 extra NVF queries (closest-point displacement, plain L1).
- Metrics: val loss (total), val vol/near IoU (occupancy sdf<0 vs GT sign), val loss_pc (L1 displacement; a head predicting zero gets 0.0031).

## Final validation (last logged epoch; "best" = epoch with max near IoU)
| run | last ep | val loss | vol IoU | near IoU | pc L1 | best ep, near IoU |
|---|---|---|---|---|---|---|
| sdf_muon_s0 | 999 | 0.0177 | 0.9646 | 0.9029 | – | 980, 0.9031 |
| sdf_muon_s1 | 999 | 0.0166 | 0.9653 | 0.9077 | – | 995, 0.9078 |
| sdf_muon_s2 | 515 | 3.2285 | 0.5030 | 0.5676 | – | 275, 0.8330 (collapsed ~ep 290, cancelled) |
| joint_nvf_muon_s0 | 999 | 0.0183 | 0.9655 | 0.9102 | 0.0022 | 965, 0.9102 |
| joint_nvf_muon_s1 | 750 | 0.7563 | 0.0000 | 0.0000 | 0.1526 | 420, 0.8518 (collapsed ~ep 460, cancelled) |
| joint_nvf_muon_s2 | 999 | 0.0192 | 0.9627 | 0.9042 | 0.0020 | 990, 0.9045 |
| joint_nvf_muon_pcw10_s0 | 999 | 0.0316 | 0.9609 | 0.8919 | 0.0011 | 995, 0.8921 |
| joint_nvf_muon_pcw10_s1 | 999 | 0.0560 | 0.9461 | 0.8550 | 0.0024 | 700, 0.8836 (degraded after ~ep 775) |
| joint_nvf_muon_pcw10_s2 | 999 | 0.0709 | 0.9374 | 0.8224 | 0.0032 | 815, 0.8582 (degraded after ~ep 800) |
| sdf_adamw_s0 | 999 | 0.0283 | 0.9490 | 0.8646 | – | 955, 0.8648 |
| sdf_adamw_s1 | 999 | 0.0237 | 0.9528 | 0.8767 | – | 985, 0.8770 |
| sdf_adamw_s2 | 999 | 0.0250 | 0.9506 | 0.8703 | – | 905, 0.8722 |
| joint_nvf_adamw_s0 | 999 | 0.0238 | 0.9565 | 0.8819 | 0.0012 | 985, 0.8820 |
| joint_nvf_adamw_s1 | 999 | 0.0261 | 0.9530 | 0.8700 | 0.0012 | 985, 0.8700 |
| joint_nvf_adamw_s2 | 999 | 0.0252 | 0.9540 | 0.8740 | 0.0012 | 980, 0.8741 |
| *reference (Vista):* shp_v2_sdf1 | 999 | 0.0235 | 0.9537 | 0.8777 | – | 985, 0.8778 |
| *reference (Vista):* joint_nvf_v1 | 999 | 0.0227 | 0.9559 | 0.8849 | 0.0012 | 990, 0.8849 |

joint_nvf_adamw_pcw10_s{0,1,2} were cancelled at launch (no results).

## Seed means (near IoU, ep 999)
| | SDF-only | joint_nvf | joint − SDF |
|---|---|---|---|
| Muon (surviving seeds: sdf s0,s1; joint s0,s2) | 0.9053 | 0.9072 | +0.002 |
| AdamW (3 vs 3 seeds) | 0.8705 | 0.8753 | +0.005 |
| Vista original pair (1 vs 1) | 0.8777 | 0.8849 | +0.007 |

## Per seed, AdamW (ep 999)
| seed | SDF near IoU | joint near IoU | joint − SDF | SDF vol IoU | joint vol IoU |
|---|---|---|---|---|---|
| 0 | 0.8646 | 0.8819 | +0.0173 | 0.9490 | 0.9565 |
| 1 | 0.8767 | 0.8700 | −0.0067 | 0.9528 | 0.9530 |
| 2 | 0.8703 | 0.8740 | +0.0037 | 0.9506 | 0.9540 |
| mean | 0.8705 | 0.8753 | +0.0048 (SD 0.012) | 0.9508 | 0.9545 |

**The near-IoU gain is not established**: seed-to-seed spread (~0.012) is as large as the gain; joint loses on seed 1.

## Last-50-eval means (epochs 755–999, val every 5 epochs; ± = SD over the 50 evals)
Less sensitive to the single final checkpoint than the ep-999 numbers above.

| run | vol IoU | near IoU | val loss |
|---|---|---|---|
| sdf_adamw_s0 | 0.9484 ±0.0031 | 0.8621 ±0.0026 | 0.0285 |
| sdf_adamw_s1 | 0.9518 ±0.0030 | 0.8739 ±0.0028 | 0.0243 |
| sdf_adamw_s2 | 0.9512 ±0.0020 | 0.8700 ±0.0020 | 0.0251 |
| joint_nvf_adamw_s0 | 0.9556 ±0.0021 | 0.8791 ±0.0029 | 0.0244 |
| joint_nvf_adamw_s1 | 0.9519 ±0.0023 | 0.8665 ±0.0035 | 0.0268 |
| joint_nvf_adamw_s2 | 0.9533 ±0.0025 | 0.8711 ±0.0028 | 0.0258 |
| sdf_muon_s0 | 0.9633 ±0.0026 | 0.9001 ±0.0030 | 0.0183 |
| sdf_muon_s1 | 0.9631 ±0.0028 | 0.9052 ±0.0025 | 0.0172 |
| joint_nvf_muon_s0 | 0.9638 ±0.0031 | 0.9066 ±0.0034 | 0.0191 |
| joint_nvf_muon_s2 | 0.9623 ±0.0033 | 0.8997 ±0.0047 | 0.0202 |
| shp_v2_sdf1 (Vista) | 0.9517 ±0.0050 | 0.8743 ±0.0040 | 0.0242 |
| joint_nvf_v1 (Vista) | 0.9549 ±0.0021 | 0.8824 ±0.0023 | 0.0232 |

AdamW per seed, joint − SDF: vol IoU +0.0072 / +0.0001 / +0.0021 (mean +0.0031); near IoU +0.0170 / −0.0074 / +0.0011 (mean +0.0036).
Joint ≥ SDF-only on vol IoU for every seed, but seed 1 is a tie. Within-run SD (~0.003) ≪ between-seed spread: averaging removes checkpoint noise, not seed noise.

Mesh metrics (Chamfer, F-score) over the same 50 checkpoints and post-hoc averaged weights (SWA / EMA from snapshots; no EMA was kept during training): pending, `crossdecode_reimpl/eval_last50.py`.

## Observations
- Muon reaches a much lower loss when it survives (near IoU ~0.90–0.91 vs ~0.87–0.88), but 2 of 6 weight-1 runs collapsed and 2 of 3 weight-10 runs degraded late.
- **Not a weight-norm runaway**: sdf_muon_s2 checkpoints at ep 285 / 300 / 505 have total weight norm ~995 / 1000 / 957, no NaNs.
- The same seed (s2) that collapsed under Muon trained cleanly under AdamW.
- Point head: under Muon at weight 1 it reaches L1 0.0020–0.0022; under AdamW at weight 1 it reaches 0.0012 (zero-prediction baseline 0.0031). Muon weight 10 reaches 0.0011.
- AdamW joint was ahead of AdamW SDF-only throughout training (e.g. near IoU 0.715 vs 0.567 at ep 100 for s0).
