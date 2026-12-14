# 04 — Where joint_nvf's near-surface gain comes from (reviewer item c)

Inference only, on Vista checkpoints `shp_v2_sdf1/checkpoint-999.pth` (SDF-only) vs `joint_nvf_v1/checkpoint-999.pth` (joint). One seed each.
Per val shape: 8,192 input surface points, 16,000 random `near_points` queries. Metric: occupancy (pred sdf < 0) vs GT sign, pooled IoU / accuracy
(same as `gain_decomp.py`). All 5,247 val shapes.

## A. Split by shape (`crossdecode_reimpl/gain_nocross.py`, output `output/analysis/gain_nocross/`)
Overall near IoU: SDF-only **0.8502**, joint **0.8585**, gain **+0.0084** (training-log val: 0.8777 vs 0.8849).

All near queries, quintiles of per-shape no-crossing fraction (δ = 0.0025):
| quintile | fraction range | SDF IoU | joint IoU | gain | share of gain | n |
|---|---|---|---|---|---|---|
| Q1 | 0.000–0.034 | 0.8956 | 0.9007 | +0.0051 | 12.4% | 1049 |
| Q2 | 0.034–0.117 | 0.8562 | 0.8630 | +0.0068 | 15.0% | 1049 |
| Q3 | 0.117–0.234 | 0.8408 | 0.8486 | +0.0077 | 19.2% | 1049 |
| Q4 | 0.234–0.391 | 0.8376 | 0.8470 | +0.0094 | 26.2% | 1050 |
| Q5 | 0.391–1.000 | 0.8282 | 0.8398 | +0.0116 | 27.2% | 1050 |

Spearman(no-crossing fraction, per-shape gain) = +0.132. Queries with |sdf| < 0.01 only: 0.8146 → 0.8237 (+0.0091), Spearman +0.089, same quintile trend.

**But this is confounded**: high-no-crossing shapes are also harder. Partial correlation controlling for difficulty (SDF-only IoU) ≈ 0.03; also controlling
for category ≈ 0. The sheet fraction alone: raw ≈ 0.23, partial ≈ 0. → No shape-level effect survives.

## B. Split by query within shape (`crossdecode_reimpl/gain_nocross_points.py`, job 134787, output `output/analysis/gain_nocross_points/`)
Each near query is tagged with the type (03) of its nearest surface sample (δ = 0.0025). Compared within the same shape and |sdf| band.

Error rate (1 − occupancy accuracy), SDF-only → joint (reduction in points), pooled:
| \|sdf\| band | crossing: n, err | sheet: n, err | interior: n, err |
|---|---|---|---|
| 0–0.0025 | 15,599,101: 0.205→0.199 (+0.61) | 1,306,983: 0.182→0.162 (+1.92) | 3,705,865: 0.093→0.095 (−0.17) |
| 0.0025–0.005 | 11,877,019: 0.073→0.065 (+0.77) | 994,102: 0.136→0.115 (+2.03) | 2,412,693: 0.053→0.053 (−0.05) |
| 0.005–0.01 | 11,921,907: 0.038→0.032 (+0.61) | 1,020,887: 0.105→0.088 (+1.77) | 2,138,098: 0.037→0.036 (+0.10) |
| 0.01–0.02 | 7,413,966: 0.019→0.015 (+0.36) | 633,086: 0.064→0.055 (+0.98) | 1,227,807: 0.030→0.027 (+0.21) |
| 0.02–0.05 | 12,007,663: 0.006→0.005 (+0.10) | 1,174,660: 0.025→0.022 (+0.32) | 1,323,972: 0.025→0.023 (+0.17) |
| 0.05–inf | 7,924,965: 0.002→0.002 (+0.02) | 891,333: 0.010→0.009 (+0.10) | 377,893: 0.022→0.021 (+0.15) |

Share of queries vs share of the gain (change in correct count):
| tag | queries | gain |
|---|---|---|
| crossing | 79.5% | 80.2% |
| sheet | 7.2% | **19.8%** |
| interior part | 13.3% | **0.0%** |

Within shape and band: accuracy gain at no-crossing minus at crossing queries (cells with ≥50 of each; weighted by the smaller count; bootstrap 95% CI over shapes):
| tag | difference | 95% CI | shapes | cells |
|---|---|---|---|---|
| sheet | **+0.745 pts** | [+0.515, +0.996] | 2,139 | 11,105 |
| interior part | **−0.762 pts** | [−0.862, −0.665] | 4,260 | 20,116 |
| any no-crossing | −0.344 pts | [−0.434, −0.246] | 4,621 | 24,249 |

## Reading
- The joint model's extra gain is localized at single-sided sheets, where the SDF label is a zero-touching "outside on both sides" valley. Consistent with the reviewer's mechanism, **for sheets only**.
- Next to interior parts there is no gain at all. Sheets and interior parts cancel when pooled, which is why the shape-level split (A) is null after controls.
- Can't separate "point head supplies a consistent target" from "shared latent localizes sheets more sharply" — both predict this.
- Gain at sheets = better agreement with the ray-stab labels themselves.
