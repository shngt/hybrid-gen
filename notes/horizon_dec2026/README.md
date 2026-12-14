# Horizon results, Dec 2026 — raw results for the consolidated presentation

All runs and analyses on Horizon (TACC, GB200 ×4/node). Model: crossdecode_reimpl VecSet AE, 400M params
(`point_vec1024x32_dim1024_depth24_nb` for SDF-only, `..._nb_joint_pc` for joint). Data: `$SCRATCH/rotsync/shapenet_v2_sdf`
(1zb/sdf_gen CUDA mesh2sdf on the raw `model_normalized.obj`, sphere-normalized, **no watertighting**), val = `data_prep/split_val.txt` (5,247 shapes).

| file | contents |
|---|---|
| [01_optimizer_muon_vs_adamw.md](01_optimizer_muon_vs_adamw.md) | Muon vs AdamW, SDF-only vs joint_nvf, all seeds, final val metrics |
| [02_matched_query_control.md](02_matched_query_control.md) | SDF-only trained on the NVF query points too (in progress) |
| [03_label_audit_no_crossing.md](03_label_audit_no_crossing.md) | how SDF and displacement targets are built; no-crossing fraction per shape/category |
| [04_gain_split_by_no_crossing.md](04_gain_split_by_no_crossing.md) | where joint_nvf's +0.008 near-IoU gain comes from: by shape, then by query |
| [05_point_head_by_no_crossing.md](05_point_head_by_no_crossing.md) | point-head (and SDF-projection) error near sheets / interior parts |

## Headlines
1. **Muon is unstable at this scale**: 4 of 9 Muon runs collapsed or degraded; AdamW is stable but converges to a worse loss at 1000 epochs. Not a weight-norm runaway.
2. **Joint vs SDF-only near-surface IoU is within seed noise.** AdamW 3 vs 3 seeds: 0.8753 vs 0.8705 (+0.005), but per seed +0.017 / −0.007 / +0.004 (SD 0.012). Vista pair (1 seed) +0.007. Vol IoU: joint higher on all 3 AdamW seeds (+0.0075 / +0.0002 / +0.0034).
3. **The gain concentrates at single-sided sheets.** 7.2% of near queries sit next to a sheet (SDF label "outside" on both sides) and carry 19.8% of the gain; queries next to interior parts ("inside" on both sides, 13.3%) carry 0%.
4. **At sheets the point head is unaffected; the SDF is not.** Interior parts are hard for every head equally.
5. Matched-query control (does the gain come from more near-surface queries?) — interim at ep ~600: control is not ahead of plain SDF-only, but joint's lead at that stage comes from seed 0 only. Final pending.

## Related notes
Chairs-era and earlier full-ShapeNet PointNet/VecSet results: `vecset/notes/` (`results_consolidated.md`, `results_sdf_pc.md`, …).

## Caveats common to 04/05
Inference on one checkpoint pair (Vista `shp_v2_sdf1` vs `joint_nvf_v1`, both ep 999, trained on Vista); one seed each. Repeatable on the AdamW 3 vs 3 seeds.
