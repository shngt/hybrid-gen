# Training curves for the research-story page

One JSON per run: `{"run", "phase", "label", "epoch": [...], "metrics": {name: [...]}}`.
Exported by `crossdecode_reimpl/export_curves.py` from `crossdecode_reimpl/output/<run>/log.txt` (duplicate epochs from
resumes keep the last logged line). The epoch axis is the epochs where validation ran (every 5 epochs), downsampled
to ≤ 200 points; all metrics are read at those same epochs (`null` where not logged). Values rounded to 4 significant figures.

## Metrics (Horizon / VecSet runs)
| name | log key | meaning |
|---|---|---|
| near_iou | val_near_iou | occupancy IoU (sdf < 0) at near-surface val points |
| vol_iou | val_vol_iou | occupancy IoU at volume val points |
| val_loss | val_loss | total val loss |
| loss_vol | val_loss_vol | SDF L1 at volume points |
| loss_near | val_loss_near | SDF L1 at near-surface points |
| loss_pc | val_loss_pc | point-head displacement L1 (joint runs only) |
| train_loss | train_loss | total train loss at the same epoch |

`loss_near_p99` and `pred_neg_frac` are not logged by the crossdecode_reimpl training loop, so they are absent here.

## Exported from Horizon
| phase | runs | notes |
|---|---|---|
| 3 | sdf_adamw_s{0,1,2}, joint_nvf_adamw_s{0,1,2} | complete (ep 999) |
| 3 | sdf_muon_s{0,1,2}, joint_nvf_muon_s{0,1,2} | sdf_muon_s2 collapsed ~ep 290 (ends ep 515); joint_nvf_muon_s1 collapsed ~ep 460 (ends ep 750) |
| 3 | joint_nvf_muon_pcw10_s{0,1,2} | complete; s1/s2 degrade after ~ep 775/800 |
| 3 | sdf_nvfq_adamw_nvfw{1,10}_s{0,1,2} (matched-query control) | **snapshot 2026-12-14, ~ep 700, still training**; nvfw1_s1 never trained (cancelled ep 690), nvfw10_s1 collapsed (cancelled ep 190) |
| 2 | shp_v2_sdf1, joint_nvf_v1 | Vista checkpoints copied to Horizon; complete |

## Not on Horizon (exported from the machine that has them)
Phase 2: pc_v2_1, pc_v2_2, joint_pc_v2_2, the 2.5e-5 joint, joint_pc_nvf_v1 (near-only), pc-only near-only control,
pc_far_cap 0.25, pc_far_weight 0.05, sdf64/joint64, sdf_M2048/joint_M2048, sdf_sobolev.
Phase 1 (chairs): exp_sdf_only_1k, exp_pc_only_1k, pointnet_both, pointnet_both_surfel_1k_fresh, exp_surfel_cons500_1k,
exp_surfel_consramp_1k, pointnet_both_surfel_crosscons_fixed.
