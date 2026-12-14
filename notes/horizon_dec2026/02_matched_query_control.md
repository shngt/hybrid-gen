# 02 — Matched-query control (IN PROGRESS)

**Question:** does joint_nvf beat SDF-only because of the point head, or just because it sees 2048 extra near-surface queries?
**Control:** SDF-only (`MODE=sdf_nvfq`) trained on the same layout as joint_nvf — [1024 vol, 1024 near] + surface + **2048 NVF queries** —
but the NVF slice gets an SDF L1 loss (true SDF labels at those points) instead of the point head's displacement L1.
Loss = `vol + 10·near + surface + w·nvf`, w ∈ {1, 10}. AdamW, same hyperparameters as 01. Seeds 0, 1, 2.

## Labels
- `data_prep/gen_nvf_sdf.py` (+ `gen_nvf_sdf_horizon.slurm`): CUDA mesh2sdf at the NVF query points, raw mesh, same shift/scale as the main set → `shapenet_v2_sdf_nvfsdf/<syn>/<id>.npz` (`nvf_sdf`).
- 52,472 shapes in 14 min, 0 errors. Median per-shape |‖sdf‖ − distance to NVF closest point| ≈ 1e-10. Sign agrees with the nearest `near_sdf` sample 99.96% of the time.
- Code: `utils/objaverse.py` (`nvf_sdf=True`), `engines/engine_ae.py` (`sdf_nvfq` branch; eval logs `nvf_iou`), `main_ae.py` (`--mode sdf_nvfq --nvf_sdf_weight`).

## Run status (Dec 14, ~20 h into a 41 h limit)
| run | last ep | val loss | vol IoU | near IoU | NVF-query IoU | status |
|---|---|---|---|---|---|---|
| nvfw1_s0 | 625 | 0.0351 | 0.9413 | 0.8409 | 0.7673 | running |
| nvfw1_s1 | 680 | 0.5755 | 0.4906 | 0.5536 | 0.5006 | **failed to train**: peaked 0.683 at ep 145, stuck ~0.5 since |
| nvfw1_s2 | 645 | 0.0301 | 0.9524 | 0.8601 | 0.7946 | running |
| nvfw10_s0 | 625 | 0.0526 | 0.9366 | 0.8516 | 0.7845 | running |
| nvfw10_s1 | 190 | 0.6884 | 0.5311 | 0.5247 | 0.4744 | collapsed ~ep 86, cancelled |
| nvfw10_s2 | 615 | 0.0868 | 0.9406 | 0.7454 | 0.6374 | running (0.850 at ep 600; last value is a val dip) |

## Interim comparison at matched epochs (mean val near IoU over ep 575–615)
| group | per seed | mean |
|---|---|---|
| SDF-only AdamW (s0, s1, s2) | 0.8290, 0.8501, 0.8518 | 0.8436 |
| joint_nvf AdamW (s0, s1, s2) | 0.8563, 0.8401, 0.8512 | 0.8492 |
| control w=1 (s0, s2) | 0.8311, 0.8474 | 0.8393 |
| control w=10 (s0, s2) | 0.8364, 0.8286 | 0.8325 |

Interim reading: control ≤ SDF-only so far, but joint's lead at this stage is seed 0 only (per seed joint − SDF: +0.027 / −0.010 / −0.001), so there is no robust joint gain for the control to reproduce yet. Val IoU is noisy before
the LR decays; final ep-999 numbers are needed. Two of six control runs failed (one collapse, one never trained) — the control seems less stable than plain SDF-only AdamW (0 of 3 failed).
