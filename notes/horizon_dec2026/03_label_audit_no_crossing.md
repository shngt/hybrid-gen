# 03 — How the targets are built, and how often the SDF sign has no crossing

## Targets
**SDF labels** (`vol_sdf`, `near_sdf`, `_nvfsdf`): vendored 1zb CUDA mesh2sdf (`third_party/mesh2sdf_cuda/mesh2sdf_kernel.cu`) on the **raw** `model_normalized.obj`
(`process=False`), sphere-normalized, **no watertighting**. Magnitude = exact unsigned distance to the nearest triangle. Sign = ray stabbing along 13 directions
(26 half-rays): a point is inside only if **all 26** half-rays hit the mesh.

**Displacement targets** (point head; `crossdecode_reimpl/gen_nvf_points.py`): same raw mesh, same shift/scale.
100k queries per shape: area-uniform surface samples + Gaussian noise, σ = 0.003 / 0.02 / 0.08 with shares 50% / 49% / 1%.
Target = exact closest point on any triangle (`igl.point_mesh_squared_distance`); the head predicts `closest − query`. **No sign, no ray test.**
Checked: SDF-label magnitude at the NVF points matches the distance to these closest points to ~1e-10.

## No-crossing fraction (reviewer item b)
For 20,000 area-uniform surface samples per shape (pcu, seed 0), with face normals, evaluate the SDF sign at p ± δ·n.
- **crossing**: sign flips (normal surface).
- **sheet** (`both_out`): outside on both sides — single-sided / open surfaces.
- **interior part** (`both_in`): inside on both sides — surfaces enclosed by or overlapping other geometry.

Script: `data_prep/no_crossing_frac.py` (+ `.slurm`); output `crossdecode_reimpl/output/analysis/no_crossing/no_crossing_shard*.csv`. All 5,247 val shapes.

| δ | no-crossing median / mean | sheet median / mean | interior median / mean |
|---|---|---|---|
| 0.0025 | 0.170 / 0.221 | 0.003 / 0.069 | 0.099 / 0.152 |
| 0.005 | 0.187 / 0.230 | 0.007 / 0.082 | 0.094 / 0.149 |
| 0.01 | 0.210 / 0.247 | 0.018 / 0.110 | 0.082 / 0.137 |

### Per category (δ = 0.0025, mean fraction of surface samples), sorted by no-crossing
| synset | category | n | no-crossing | sheet | interior |
|---|---|---|---|---|---|
| 02954340 | cap | 6 | 0.620 | 0.613 | 0.007 |
| 03513137 | helmet | 17 | 0.413 | 0.303 | 0.110 |
| 02808440 | bathtub | 95 | 0.409 | 0.331 | 0.078 |
| 02958343 | car | 311 | 0.401 | 0.075 | 0.326 |
| 03337140 | file cabinet | 13 | 0.394 | 0.004 | 0.389 |
| 02843684 | birdhouse | 5 | 0.392 | 0.140 | 0.253 |
| 02933112 | cabinet | 151 | 0.351 | 0.078 | 0.273 |
| 03761084 | microwave | 13 | 0.341 | 0.077 | 0.264 |
| 03991062 | pot | 58 | 0.331 | 0.210 | 0.121 |
| 04460130 | tower | 11 | 0.319 | 0.171 | 0.149 |
| 04530566 | vessel | 206 | 0.317 | 0.110 | 0.207 |
| 02880940 | bowl | 19 | 0.317 | 0.300 | 0.017 |
| 02818832 | bed | 20 | 0.309 | 0.082 | 0.227 |
| 02924116 | bus | 105 | 0.308 | 0.053 | 0.255 |
| 03593526 | jar | 65 | 0.303 | 0.143 | 0.160 |
| 03636649 | lamp | 228 | 0.296 | 0.204 | 0.092 |
| 03207941 | dishwasher | 5 | 0.293 | 0.000 | 0.293 |
| 04468005 | train | 30 | 0.289 | 0.046 | 0.243 |
| 04554684 | washer | 20 | 0.286 | 0.041 | 0.245 |
| 04256520 | sofa | 360 | 0.265 | 0.044 | 0.221 |
| 03790512 | motorbike | 32 | 0.263 | 0.062 | 0.201 |
| 04330267 | stove | 22 | 0.254 | 0.051 | 0.202 |
| 02747177 | trash bin | 35 | 0.246 | 0.097 | 0.149 |
| 03691459 | loudspeaker | 149 | 0.243 | 0.042 | 0.202 |
| 03948459 | pistol | 30 | 0.242 | 0.009 | 0.233 |
| 03085013 | keyboard | 11 | 0.241 | 0.022 | 0.219 |
| 02773838 | bag | 9 | 0.227 | 0.156 | 0.071 |
| 03046257 | clock | 63 | 0.215 | 0.087 | 0.128 |
| 03759954 | microphone | 7 | 0.207 | 0.081 | 0.126 |
| 03928116 | piano | 30 | 0.205 | 0.024 | 0.182 |
| 02691156 | airplane | 394 | 0.204 | 0.052 | 0.152 |
| 02801938 | basket | 13 | 0.203 | 0.123 | 0.080 |
| 04090263 | rifle | 253 | 0.193 | 0.018 | 0.175 |
| 03710193 | mailbox | 10 | 0.184 | 0.051 | 0.134 |
| 04099429 | rocket | 13 | 0.180 | 0.067 | 0.114 |
| 02942699 | camera | 12 | 0.175 | 0.007 | 0.168 |
| 04004475 | printer | 17 | 0.168 | 0.037 | 0.131 |
| 03467517 | guitar | 83 | 0.167 | 0.031 | 0.136 |
| 03001627 | chair | 709 | 0.164 | 0.059 | 0.105 |
| 02876657 | bottle | 42 | 0.151 | 0.023 | 0.129 |
| 03261776 | earphone | 6 | 0.149 | 0.003 | 0.146 |
| 03325088 | faucet | 69 | 0.147 | 0.075 | 0.072 |
| 04379243 | table | 821 | 0.147 | 0.044 | 0.102 |
| 02946921 | can | 12 | 0.145 | 0.009 | 0.137 |
| 04401088 | telephone | 90 | 0.144 | 0.025 | 0.119 |
| 02828884 | bench | 195 | 0.140 | 0.057 | 0.083 |
| 03624134 | knife | 49 | 0.139 | 0.039 | 0.099 |
| 03211117 | display | 115 | 0.138 | 0.022 | 0.116 |
| 04074963 | remote | 9 | 0.137 | 0.006 | 0.131 |
| 02871439 | bookshelf | 39 | 0.136 | 0.048 | 0.088 |
| 02992529 | cellphone | 67 | 0.129 | 0.019 | 0.111 |
| 03797390 | mug | 27 | 0.124 | 0.047 | 0.077 |
| 04225987 | skateboard | 20 | 0.119 | 0.032 | 0.086 |
| 03642806 | laptop | 46 | 0.081 | 0.008 | 0.073 |
| 03938244 | pillow | 10 | 0.026 | 0.025 | 0.001 |

Note: interior parts are more common than sheets overall (mean 15% vs 7%), but sheets are concentrated in a few shapes (median 0.3%).
