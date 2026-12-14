# 05 — Is the point head also bad next to interior parts?

Script: `crossdecode_reimpl/pc_nocross_points.py` (+ `.slurm`), job 134949, output `crossdecode_reimpl/output/analysis/pc_nocross_points/`.
Same checkpoint pair as 04 (one seed each). All 5,247 val shapes; per shape 16,000 random **NVF queries** (the point head's own query distribution)
with their exact closest points. Each query is tagged by the type (03, δ = 0.0025) of the surface sample nearest its **true closest point**; bands by true distance |q − c|.

Error = distance from the prediction to the true closest point:
- **zero**: predict q itself (= distance to the surface; trivial baseline)
- **pc**: joint model's point head, q + pc(q)
- **proj_s**: SDF-only model, projection q − s(q)·∇s/|∇s|
- **proj_j**: joint model's SDF head, same projection

## Pooled mean error (×10⁻³)
| \|q−c\| band | tag | n | zero | pc | proj_s | proj_j |
|---|---|---|---|---|---|---|
| 0–0.0025 | crossing | 24,417,200 | 1.178 | 1.115 | 1.117 | 1.053 |
| | sheet | 2,092,687 | 1.158 | 1.245 | 1.548 | 1.443 |
| | interior | 5,489,603 | 1.142 | 1.604 | 2.502 | 2.308 |
| 0.0025–0.005 | crossing | 13,783,067 | 3.589 | 1.620 | 1.426 | 1.351 |
| | sheet | 1,160,540 | 3.590 | 1.816 | 1.939 | 1.808 |
| | interior | 2,736,858 | 3.571 | 2.863 | 3.230 | 3.001 |
| 0.005–0.01 | crossing | 9,725,914 | 7.054 | 2.520 | 2.043 | 1.934 |
| | sheet | 817,562 | 7.058 | 2.815 | 2.711 | 2.545 |
| | interior | 1,829,693 | 7.032 | 4.784 | 4.607 | 4.258 |
| 0.01–0.02 | crossing | 9,464,414 | 14.509 | 3.801 | 3.111 | 2.906 |
| | sheet | 866,914 | 14.623 | 4.419 | 3.949 | 3.663 |
| | interior | 1,488,639 | 14.266 | 7.892 | 6.725 | 6.164 |
| 0.02–0.05 | crossing | 7,762,808 | 28.993 | 5.161 | 4.199 | 3.869 |
| | sheet | 814,891 | 29.267 | 6.700 | 5.335 | 4.891 |
| | interior | 869,244 | 28.019 | 13.641 | 9.175 | 8.090 |
| 0.05–inf | crossing | 538,793 | 77.476 | 16.335 | 8.163 | 8.024 |
| | sheet | 60,420 | 77.458 | 22.642 | 10.272 | 10.079 |
| | interior | 32,753 | 69.398 | 42.240 | 15.870 | 15.256 |
| **all** | crossing | 65,692,196 | 8.387 | 2.419 | 2.028 | 1.903 |
| | sheet | 5,813,014 | 9.215 | 3.040 | 2.769 | 2.575 |
| | interior | 12,446,790 | 6.168 | 4.048 | 3.978 | 3.646 |

## Within shape and band: extra error vs crossing queries (×10⁻³)
Cells with ≥30 of each kind, weighted by the smaller count, bootstrap 95% CI over shapes.
| tag | pc | proj_s | proj_j | shapes |
|---|---|---|---|---|
| sheet | **+0.035** [−0.049, +0.127] | +0.200 [+0.112, +0.293] | +0.177 [+0.098, +0.274] | 2,391 |
| interior | **+1.539** [+1.503, +1.575] | +1.678 [+1.637, +1.717] | +1.489 [+1.452, +1.528] | 4,530 |

## Reading
- **Interior parts: every head is bad.** The point head's target there is perfectly consistent (it points at the buried surface), yet its extra error matches the SDF projections. Within 0.0025 of an interior surface every head is worse than not moving the query. Likely an input/encoder limit: the encoder only sees the surface point cloud, where buried parts are crowded against the outer shell.
- **Sheets: the point head is unaffected, the SDF is not.** Point-head error near sheets is indistinguishable from crossing surfaces; both SDF projections pay a cost, the joint SDF slightly less. Matches 04: the joint gain is at sheets.
- The point head is weaker than the SDF projection overall (2.4 vs 2.0 / 1.9), mostly far from the surface — it was trained at weight 1 with 1% far queries. The within-band comparisons are unaffected.

## Caveats
One seed per model. Tagging by the nearest surface sample can mislabel buried parts lying very close to the outer shell.
