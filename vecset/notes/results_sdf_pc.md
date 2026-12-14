# SDF + point cloud results (no-occ thread)

ShapeNet chairs (03001627), 413 val shapes. CD ×10³. As of 2026-12-14.
Cross-project context: `results_consolidated.md`.

## Why SDF + PC only

Occ was dropped on 2026-06-10. Three independent measurements say the occ head
takes from the shared latent without giving back.

**Occ dominates the encoder gradient ~9×.** At ep999 of `chairs_both_dcgan_seed1`
the λ-scaled ‖∂L/∂z‖ is 0.075 for occ vs 0.008 SDF and 0.019 chamfer. All pairwise
cosines 0.07–0.27 — occ pulls hardest *and* nearly orthogonal to the surface heads.

**Occ halves the latent's effective dimension.** Participation ratio of the 256-D
latent: 32.6 occ-only → 17.9 joint. In the PC basis SDF captures half its top-50
gradient energy in 2 dims while occ needs 22 and has 56% of its gradient outside
the top 50 components entirely.

**Occ never benefits from sharing.** Occ solo 0.563 median IoU; every joint run
0.52–0.556. A frozen-encoder control (`test2_freeze_triplet_occ`, occ decoder
retrained from scratch for 998 epochs on the frozen joint encoder) reaches 0.546 —
the gap is a property of the latent, not of decoder fitting.

And critically, **occ does not regularize SDF.** With encoder input held at
xyz-only, adding PC to SDF moves the median 4.13 → 3.61 and halves the catastrophic
tail (mean 31.9 → 17.5), while adding occ moves the median to 4.01 (noise) and
makes the tail *worse* (max CD 685 → 1109). The earlier belief that occ was the
dominant SDF regularizer came from a `use_normals` confound.

So SDF↔PC is the productive pair: sharing couples them (per-shape error correlation
0.63 → 0.72) and improves both. Occ is the odd one out.

## Setup

One PointNet encoder, 256-D latent, feeding a DeepSDF-style SDF head and an FC PC
head. Shared: `arch: pointnet_deepsdf`, `enc_dims [64, 128, 1024]`, `enc_fc_dim
512`, SDF head 8×512 with skip at 4 and dropout 0.2, PC head hidden 256 emitting
8192 points, `active: [sdf, pc]`. Training: 1000 ep, bs 32 accum 2, blr 5e-4,
wd 1e-4, 5 warmup ep, clip 1.0. Loss weights `lambda_near 10.0`, `lambda_pc 1.0`,
`lambda_normal_pc 0.1`, `sdf_clamp 0.1`, eikonal off.

SDF scored by marching cubes → Chamfer vs GT surface points; PC scored by direct
Chamfer of the 8192-pt output vs the 8192-pt GT cloud.

**Two protocol facts.** MC resolution is not comparable across runs, so 128³ and
256³ rows are kept apart below. And on SDF, read the median: in no-cons runs the
std exceeds the mean because a few shapes extract the wrong topology.

### Runs in this thread

| Run | Encoder input | Consistency | PC heads | Epochs |
|-----|---------------|-------------|----------|--------|
| `exp_sdf_only_1k` | xyz | — | SDF only | 1000 |
| `exp_pc_only_1k` | xyz | — | PC only | 1000 |
| `pointnet_both` | xyz | — | single | 1000 |
| `exp_both_nosurfel_1k` | xyz | — | single | 1000 |
| `pointnet_both_surfel_1k_fresh` | surfel | — | single | 1000 |
| `pointnet_both_surfel_1k_mh4096x2` | surfel | — | [4096, 4096] | 1000 |
| `pointnet_both_surfel_1k_mh2048_8192` | surfel | — | [2048, 8192] | 1000 |
| `pointnet_both_surfel_1k_cross100_wt0.5` | surfel | cross, ep100, λ=0.5 | single | 1000 |
| `pointnet_both_surfel_1k_mh4096x2_cross100_wt0.5` | surfel | cross, ep100, λ=0.5 | [4096, 4096] | 1000 |
| `exp_surfel_cons500_1k` | surfel | cross, ep500 | single | 1000 |
| `exp_surfel_consramp_1k` | surfel | cross, ramped | single | 1000 |
| `pointnet_both_surfel_crosscons_{ramp,unified,fixed}` | surfel | cross, variants | single | 1000 |
| `pointnet_both_surfel_then_crosscons{,_lc1}` | surfel | cross, staged | single | 500 |
| `pointnet_both_crosscons_bidir{,_lc01}` | xyz | cross, bidirectional | single | 500 |

`use_normals: true` means the encoder consumes surfels (xyz + normals). It changes
results enough to invalidate cross-family comparisons, so it is listed per run.

## Baselines: solo vs joint

All xyz-only encoder, 1000 epochs, same architecture.

| Run | Decoders | SDF mean | SDF med | PC mean | PC med |
|-----|----------|---------|---------|---------|--------|
| `exp_sdf_only_1k` | SDF | 31.82 | 4.10 | — | — |
| `exp_pc_only_1k` | PC | — | — | 3.01 | 2.24 |
| `pointnet_both` | SDF + PC | 17.52 | **3.61** | 2.91 | **2.16** |
| `exp_both_nosurfel_1k` | SDF + PC | 17.56 | 3.62 | **2.83** | 2.09 |

**Joint beats either solo model on both metrics.** SDF median −12.7% (4.13 → 3.61),
catastrophic tail roughly halves (mean 31.9 → 17.5). PC improves ~3% (2.23 → 2.16).
Two independent runs of the same config land within 0.04 on SDF mean and 0.01 on
median, so these are real, not seed noise.

The SDF gain is overwhelmingly tail suppression: 257/413 shapes improve, 156 get
worse; per-shape hardness is largely preserved (solo↔joint rank-corr 0.87 SDF,
0.93 PC). PC supplies a surface-consistency signal that keeps marching cubes from
extracting wrong topology on fragmented shapes.

**Normals in the encoder barely matter here.** Surfel input
(`pointnet_both_surfel_1k_fresh`: 16.51 / 3.57 SDF, 2.95 / 2.14 PC) is within
noise of xyz-only at the same epoch count. Worth stating plainly because the
`use_normals` difference *did* distort the occ-bearing comparisons; in the SDF+PC
pair it is close to a no-op.

**One number to distrust.** `pointnet_both/eval_mesh_r256_val.json` reports SDF
mean 5.80 with std 6.60. The failure-bin pipeline on the same checkpoint reports
17.52, and the independently trained `exp_both_nosurfel_1k` reports 17.56 at 256³.
Two sources agree and one does not, and std 6.60 is implausible for a family whose
std normally exceeds its mean. Treat 17.5 as the number of record; re-run the eval.

## Cross-consistency (SDF ↔ PC)

The loss pushes the PC decoder's cloud onto the SDF zero level set, with an
optional normal-alignment term weighted by `lambda_normal`. Always bidirectional in
this family. **When it is switched on decides whether it helps or destroys the run.**

### MC 256³

| Run | Start / schedule | λ | SDF mean | SDF med | PC mean | PC med |
|-----|------------------|---|---------|---------|---------|--------|
| `exp_surfel_cons500_1k` | epoch 500 | 1.0 | **10.11** | 3.70 | 2.96 | 2.19 |
| `pointnet_both_surfel_1k_fresh` | none (baseline) | — | 16.51 | **3.57** | 2.95 | **2.14** |
| `exp_surfel_consramp_1k` | ramp from 300 | 1.0 | 18.81 | 4.96 | 3.03 | 2.21 |
| `pointnet_both_crosscons_bidir` | epoch 500, 500ep run | default | 24.50 | 18.07 | — | — |
| `pointnet_both_surfel_crosscons_fixed` | **epoch 0** | 1.0 | **106.05** | 49.47 | 3.00 | 2.21 |

### MC 128³ (not comparable to the table above)

| Run | Start / schedule | λ | SDF mean | SDF med | PC mean | PC med |
|-----|------------------|---|---------|---------|---------|--------|
| `pointnet_both_surfel_crosscons_unified` | epoch 500 | 1.0 | **11.71** | 3.87 | 2.98 | 2.14 |
| `pointnet_both_surfel_crosscons_ramp` | ramp from 300 | 1.0 | 13.10 | 4.17 | 2.93 | **2.08** |
| `pointnet_both` | none (baseline) | — | 17.60 | **3.47** | 2.90 | 2.18 |
| `pointnet_both_surfel_then_crosscons` | staged | 0.1 | 20.43 | 3.41 | 3.00 | 2.28 |
| `pointnet_both_surfel_then_crosscons_lc1` | staged | **1.0** | **93.03** | 38.40 | 3.04 | 2.30 |

### What the pattern says

**Activating at epoch 500 at λ=1.0 is the working recipe**, and it reproduces the
gain seen in the occ-bearing family: SDF mean 16.51 → 10.11 (−39%), median
3.57 → 3.70. Same signature as everywhere else — the tail is bought with a small
median regression.

**Activating at epoch 0 at λ=1.0 destroys the SDF field.** `crosscons_fixed`
reaches mean 106.05, median 49.47, with 22/413 shapes producing no mesh.
`then_crosscons_lc1` is the same failure at 93.03 with 3 failing. The identical
schedule at λ=0.1 (`then_crosscons`, 20.43 / 3.41) is harmless but gains nothing.
So λ is not an independent knob: λ=1.0 is required for the gain and fatal before
the SDF field has formed.

**Ramping does not substitute for waiting.** Both ramp-from-300 runs are worse than
their baselines (18.81 vs 16.51 at 256³; 4.17 vs 3.47 median at 128³). A gradual
introduction starting too early is still too early.

The PC head is almost unmoved: every run in both tables sits 2.90–3.04 mean.
Cross-cons is an SDF intervention that happens to be computed through the PC head.

### Note on the epoch-463 deadlock

There is a recorded failure where `consistency_start_epoch: 500` with
`bidirectional_consistency: true` hangs at ep463 and never recovers, with the
advised fix being to activate by ep450. Several runs above use exactly that config
and completed 1000 epochs, so the deadlock is not a property of the schedule
alone. Treat it as an unresolved environment/version hazard — late activation is
the recipe that works.

## Multi-head PC decoder

arXiv 2505.19057 ("Less is More"). `decoder.pc_head_sizes: [n0, n1, ...]` builds M
parallel FC heads on the shared latent; output cloud = concat. Loss (Eq. 5) = mean
over heads of bidirectional Chamfer between *each head's* output and the full
8192-pt GT cloud, so every head must cover the whole shape.

| Run | `pc_head_sizes` | Concat | PC decoder params |
|-----|-----------------|--------|-------------------|
| `pointnet_both_surfel_1k_fresh` | single head | 8192 | 12.76M |
| `pointnet_both_surfel_1k_mh4096x2` | [4096, 4096] | 8192 | 12.90M |
| `pointnet_both_surfel_1k_mh2048_8192` | [2048, 8192] | 10240 | 16.05M |

### Round 1, no consistency (complete)

| Run | PC mean | PC med | PC std | SDF mean | SDF med | SDF std |
|-----|---------|--------|--------|---------|---------|---------|
| baseline, single head | 2.95 | 2.14 | 3.70 | 16.51 | 3.57 | 38.29 |
| `mh4096x2` | **2.73** | 1.98 | 3.24 | 17.63 | **3.44** | 49.71 |
| `mh2048_8192` | **2.73** | **1.97** | 3.28 | 17.46 | 3.50 | 43.72 |

**2.73 is the best PC number in the project**, beating every cross-cons and
occ-bearing run (previous best 2.85), for +0.13M params in the equal-split variant.

1. **Head-size allocation does not matter; parallelism does.** Equal split and
   coarse+fine are identical on PC. In the multi-scale run the coarse 2048-pt head
   is individually *better* than the fine head (CD 0.0789 vs 0.0827, normals 0.78
   vs 0.82) — each head genuinely covers the whole shape.
2. **The train-time proxy understates the gain 8×.** `val/loss_chamfer_concat`
   moved 0.0825 → 0.0816 (~1%) while full-cloud eval CD moved 8%. Both sides of the
   training Chamfer subsample to 2048 points, washing out exactly the coverage and
   uniformity gains the method produces.
3. **The PC decoder's structure does not perturb the shared encoder.** Val SDF
   losses are bit-identical across the three runs. The SDF mean differences are MC
   tail luck — the medians go the other way.
4. **Compare on `val/loss_chamfer_concat`, never `val/loss_chamfer`**, which in
   multi-head runs is the per-head average (the trained quantity) and is not
   comparable to single-head logs. Per-head scalars: `loss_chamfer_h{i}`,
   `loss_normal_pc_h{i}`.

### Round 2, multi-head × consistency (trained, NOT evaluated)

Both runs completed 1000 epochs cleanly — 15h57m and 16h47m, final val logged at
ep999 — and **neither has been evaluated.** No `eval_mesh_r256_val.json`, no
`eval_pc_val.json`. The ep999 val scalars are all that exists:

| | no cons (mh4096x2) | single-head + cross | mh4096x2 + cross |
|---|---|---|---|
| `val/loss_chamfer_concat` | 0.0816 | 0.0830 (single-head) | 0.0820 |
| `val/loss_vol` | 0.0100 | 0.0103 | 0.0102 |
| `val/loss_near_p99` | 0.0734 | 0.0746 | **0.0737** |
| `val/pred_neg_frac` | 0.4347 | **0.3415** | 0.4792 |
| `val/loss_normal_pc` | 0.811 | 0.850 | 0.824 |

**One signal worth acting on.** `pred_neg_frac` is the project's most reliable
detector of field collapse and contraction. Cross-cons on a single head drops it
21% below the no-cons reference (0.342 vs 0.435) — the contraction signature seen
across the occ-bearing family. With multi-head it moves the *other* way, to 0.479.
If that holds under marching cubes, the multi-head decoder does not merely stack
with cross-cons, it protects against the contraction cross-cons otherwise induces.
Unconfirmed — a prediction from one scalar.

`loss_near_p99`, the best proxy for SDF Chamfer median, slightly favours
multi-head + cross (0.0737 vs 0.0746).

### Implementation

- `models/pointnet_ae.py`: `MultiHeadPointCloudDecoder` (ModuleList of
  `PointCloudDecoder`), built when `decoder.pc_head_sizes` is set, else the exact
  single-head module tree (old checkpoints load unchanged). `forward()` returns the
  concat (drop-in for all eval/viz callers); model forward also emits
  `result['pc_heads']` for the engine.
- `engines/engine_ae.py`: `multihead_pc_loss()` (Eq. 5, normals normalized per
  head); train/val branches on `'pc_heads' in outputs`. Cross-cons keeps consuming
  the concat cloud.
- Config key wired in both `train.py` and `utils/model_builder.py`.
- `eval/evaluate_mesh.py` PC path calls `model.pc_decoder(latent)`, which returns
  the concat — directly comparable across single- and multi-head runs.

### Why there is no multi-head SDF decoder

Assessed and deprioritized. The Eq. 5 trick depends on Chamfer's set-level slack —
each head may place points anywhere as long as the set covers the shape. SDF is
dense pointwise regression with no such freedom. Separately, the SDF tail is an
encoder/latent problem (cross-cons fixes it), not decoder capacity.

## Generation quality

Rectified flow over cached latents; 500 samples decoded and scored vs 413 val
shapes. All rows: 2048 points, res 128, 100 steps.

| AE | Decoders | Consistency | COV | MMD | 1-NNA |
|----|----------|-------------|-----|-----|-------|
| `pointnet_both_surfel_crosscons_unified` | SDF+PC | ep500 | **0.547** | 13.45 | **0.620** |
| `pointnet_both_surfel_crosscons_ramp` | SDF+PC | ramp 300 | 0.545 | **13.41** | 0.660 |
| `exp_surfel_cons500_1k` | SDF+PC | ep500 | 0.533 | 13.63 | 0.624 |
| `pointnet_both_surfel_1k` | SDF+PC | — | 0.521 | 13.67 | 0.618 |
| `pointnet_sdf_1k` | SDF | — | 0.508 | 14.90 | 0.639 |
| `pointnet_both` (ep499) | SDF+PC | — | 0.499 | 14.55 | 0.656 |
| `pointnet_both_surfel_1k_fresh` | SDF+PC | — | 0.482 | 14.41 | 0.658 |
| `pointnet_sdf` (ep499) | SDF | — | 0.455 | 15.41 | 0.692 |

For reference the occ-bearing family spans 0.462 / 14.96 / 0.653
(`chairs_both_dcgan`, no cons) to 0.554 / 13.29 / 0.612
(`chairs_both_dcgan_cons500_wt0.5_xonly`). **Dropping occ costs nothing in
generation quality.**

**Cross-cons improves the latent space for generation, and this is the one place
it has no downside.** The three best COV and MMD rows are all cons runs; the two
SDF-only AEs are worst on every metric. Everywhere else cons buys the SDF tail at
a cost to the median; here it simply helps.

**Adding PC to SDF also helps generation on its own**, independent of consistency:
`pointnet_sdf_1k` → `pointnet_both_surfel_1k` moves COV 0.508 → 0.521 and MMD
14.90 → 13.67 with no cons loss involved. A latent serving two decoders is a
smoother target for a flow — untested as an explanation.

Caveats: rows are not all at the same AE epoch (two are ep499, flattering the
1000-ep runs), and **no flow has been trained over any multi-head run**, so the
best PC autoencoder in the project has never been tested as a generative prior.

## Cross-decoder consistency checks

Decode one latent through both heads, mesh the SDF, Chamfer the mesh against the
predicted cloud. All rows res 128, 2048 pts. `encode` = latents from the 413 real
val shapes; `flow` = 500 latents from that run's trained flow.

| AE | Consistency | Encode mean / med / p95 | Flow mean / med / p95 |
|----|-------------|------------------------|----------------------|
| `pointnet_both_surfel_crosscons_ramp` | ramp 300 | **3.25** / 2.68 / **7.22** | 3.14 / 2.71 / 6.97 |
| `pointnet_both` | — | 3.69 / 2.88 / 9.20 | 3.34 / 2.77 / 6.65 |
| `pointnet_both_surfel_crosscons_unified` | ep500 | 3.92 / 2.95 / 10.96 | 3.54 / 2.64 / 8.83 |
| `exp_surfel_cons500_1k` | ep500 | 5.64 / 2.88 / 20.90 | 5.48 / 2.72 / 18.37 |
| `pointnet_both_surfel` (ep499) | — | 5.66 / 2.98 / 18.67 | not run |
| `pointnet_both_surfel_1k_fresh` | — | 8.18 / 3.08 / 27.77 | 8.03 / 2.91 / 25.58 |
| `exp_surfel_consramp_1k` | ramp 300 | 8.88 / 3.46 / 35.60 | 8.35 / 3.08 / 29.94 |
| `exp_both_nosurfel_1k` | — | 9.14 / 3.09 / 28.72 | 5.41 / 2.77 / 23.40 |
| **`pointnet_sdf` + `pointnet_pc`, separate encoders** | n/a | **14.99** / 4.18 / 42.72 | n/a |

**The shared latent is real.** The control — an SDF model and a PC model trained
independently, each with its own encoder, scored on the same shapes — reaches
14.99 mean / 4.18 median. Every jointly trained run beats it, the best by 4.6× on
the mean. Strongest single piece of evidence that joint training produces one
shared geometric representation rather than two decoders sharing a vector by
accident.

**The differences live in the tail, not the median.** Agreement medians cluster
tightly 2.68–3.46 across every run. The p95 column separates them properly: 7.22
for the best cons run vs 27.77 for the no-cons surfel baseline.

**Flow-sampled latents agree better than encoded ones, in every run where both
were measured.** Sometimes substantially (`exp_both_nosurfel_1k` 9.14 → 5.41).
Flow samples land in the high-density interior where both heads are well trained,
while encoded val shapes include genuinely OOD geometry. Remember this against
manifold-consistency experiments: synthetic flow latents are the *easiest* latents
to decode consistently.

**Cons training and cons measurement are not cleanly aligned.** `crosscons_ramp`
tops the table at 3.25, but `exp_surfel_consramp_1k` uses the same ramp-from-300
schedule and sits near the bottom at 8.88, while the no-cons `pointnet_both` is
second at 3.69. Encoder input differs (xyz for `pointnet_both`, surfel for the
others) and is not controlled here. Do not read this table as "cons loss improves
agreement" without that control; read it as "joint training improves agreement,
substantially, over independent models".

No consistency check exists for any multi-head run or for either round-2 run.

## Status and gaps

### Where the thread stands

- **PC: solved well enough.** Multi-head gives 2.73 / 1.98, best in the project,
  for free. Head configuration does not matter.
- **SDF: a trade, not a fix.** Cross-cons at ep500, λ=1.0 cuts the mean 39%
  (16.51 → 10.11) and costs ~0.13 on the median. No setting improves both.
- **Shared latent: confirmed.** Cross-decoder agreement 4.6× better than two
  independently trained models.
- **Generation: consistency wins outright.** COV 0.547 / MMD 13.41 with cons vs
  0.482–0.521 / 14.4–13.7 without.
- **Occ: dropped**, with no cost to generation quality.

### The one blocking gap

The round-2 2×2 is trained and unevaluated. One invocation scores SDF and PC
together, since both decoders are active:

```bash
conda activate vecset && cd vecset
python eval/evaluate_mesh.py configs/pointnet_both_surfel_1k_cross100_wt0.5.yaml --resolution 256
python eval/evaluate_mesh.py configs/pointnet_both_surfel_1k_mh4096x2_cross100_wt0.5.yaml --resolution 256
```

Results land as `eval_mesh_r256_val.json` and `eval_pc_val.json` in each run
directory, directly comparable to the round-1 table. Questions answered:

1. Does cross-cons fix the SDF tail without occ in the loop? (occ-bearing family
   went 17.3 → 8.1; no-occ baseline is 16.5)
2. Does multi-head stack with cross-cons on PC, or do the gains overlap?
3. Does feeding cross-cons the concat cloud make it stronger or weaker?
4. Does `pred_neg_frac` (0.342 single-head vs 0.479 multi-head) predict
   contraction as it does elsewhere?

### Other open items

- [ ] Re-run `pointnet_both` SDF eval at 256³ — stored mean 5.80 contradicts two
      other sources that both say 17.5
- [ ] Train a flow over `pointnet_both_surfel_1k_mh4096x2` — the best PC AE has
      never been tested as a generative prior
- [ ] Run cross-decoder consistency checks on any multi-head run; none exist
- [ ] Control encoder input when comparing cons runs on agreement; the current
      table mixes xyz and surfel
- [ ] Settle whether the ep463 deadlock is still reachable, given that several
      runs use the config said to trigger it and completed

### Not worth doing

- A multi-head SDF decoder. Eq. 5 needs Chamfer's set-level slack; SDF has none,
  and its tail is an encoder problem.
- Raising `latent_dim` above 256, or lowering `lambda_occ` if occ ever returns.
  The encoder doesn't fill the dimensions it already has.
- Ramped consistency from ep300. Both attempts are worse than their baselines;
  waiting until 500 is what works.
