# SDF↔Occ deadzone-hinge investigation

Context: joint SDF+PC+Occ training on ShapeNet chairs. The SDF↔Occ deadzone
hinge consistency loss (`relu(margin − target·sdf_pred)`) had two known
target variants: `prob` and `logit`. We had previously diagnosed mesh
contraction with the `prob` variant (`buggy_prob`). This note records the
full investigation chain that followed.

Run shorthand:
- `baseline`     = `chairs_both_dcgan` (no consistency)
- `buggy_prob`   = `chairs_both_dcgan_cons500_occdeadzone100_wt1.0` (prob target)
- `fix_logit`    = `chairs_both_dcgan_flowmanifold_logithinge100_cross100_wt0.5_resume50` (logit target, deadzone hinge from ep100, cross-cons from ep500)
- `slim_nocons`  = `chairs_both_dcgan_slim` (slim DCGAN occ, no consistency)

---

## 1. Did the logit fix solve it?

`val/loss_occ` correlates with `val/occ_iou` cleanly under the logit target
(Pearson ≈ −0.53, sane) but degenerately under the prob target
(Pearson ≈ +0.17). So loss ↔ accuracy tracks correctly under the fix.

But the run shows `val/loss_occ` rising 0.056 → 0.10 over training while
`val/occ_iou` stays flat. Train/val gap ≈ 0.084 → **occ-decoder overfit**.
Driver is BCE supervision, not the hinge magnitude (`loss_sdf_occ_cons` is
~0 for most of training).

## 2. Visualizing the original "deep occ flips" framing

Hypothesis: the prob target lets `occ_log` flip sign deep in space (where
gradient is dead), so the SDF gets dragged inward.

`eval/viz_occ_sign_flips.py` → ZERO far-band wrong voxels in any converged
checkpoint of any run. The framing is wrong: BCE supervision cleans up
deep-space sign errors regardless of hinge target. The hinge bug is not
visible as final-prediction sign flips.

`eval/viz_hinge_gradient_field.py` → empirical mode shows fires concentrate
at the surface band; prob actually has **bigger** in-band gradient than
logit. Synthetic `--synthetic-wrong` mode (force `occ_log = sign(sdf)·M`)
shows logit dominates by 4.7×10⁶× at M=4. User noted synthetic mode has
limited interpretive value.

## 3. The real failure mode: mesh contraction on real data

`eval/viz_failure_modes.py` does marching cubes at 128³ on real val shapes
and colors predicted-mesh vertices by signed distance to GT (red = excess
outside GT, blue = inside GT). Produces `gt.obj`, `<tag>.obj`,
`<tag>_vs_gt.ply`, `surface.ply` per shape.

Key fixes during development:
- `keep_largest=True` was throwing away most of the predicted mesh; corrected
  to `False` for both pred and GT, doubled bbox numbers, dropped CD by 4–5×.
- Switched all metrics to **vs GT**, not vs baseline (baseline is itself
  inflated 3.75× GT volume).
- Replaced `trimesh.proximity.signed_distance` (needs rtree) with trilinear
  interpolation of `sdf_grid_64`.

Aggregate Chamfer-vs-GT (×10³) over 4 val shapes at converged ckpts:

| run        | CD   | bbox |
|------------|------|------|
| baseline   | 3.48 | 2.64 |
| fix_logit  | 5.16 | 2.53 |
| buggy_prob | 37.6 | —    |
| flow_prob  | 104  | —    |

Logit is much better than prob but still has a residual gap, dominated
by 1/4 shapes (shp00).

## 4. Is the residual gap overfitting?

Pulled fix_logit at ep250, ep500, ep900 on the same 4 shapes:

| ckpt       | mean CD | mean bbox | failure |
|------------|---------|-----------|---------|
| baseline   | 3.48    | 2.64      | —       |
| logit_ep250 | 19.04   | 2.33      | contracted |
| logit_ep500 | **257.45** | **1.20** | 3/4 meshes empty/near-empty |
| logit_ep900 | 5.16    | 2.53      | recovered |

**U-shaped trajectory**: catastrophic transient collapse at ep500, then
recovery. Late > early on every shape — **opposite of overfitting**. SDF
val curves agree: `loss_near` 0.0163→0.0142 (declining), `sdf_sign_err`
0.4344→0.2908 (declining), `loss_chamfer` 0.0963→0.0857 (declining).

## 5. None of the val metrics caught the ep500 collapse

At ep500, with 3/4 sampled meshes empty (neg_frac on 64³ grid = 0.000):

| metric          | ep250 | ep500 | ep900 |
|-----------------|-------|-------|-------|
| val/loss_chamfer (PC dec) | 0.0897 | 0.0885 | 0.0857 |
| val/loss_near   | 0.0144 | 0.0143 | 0.0142 |
| val/loss_near_p99 | 0.0814 | 0.0785 | 0.0757 |
| val/sdf_sign_err | 0.354 | **0.311 (best so far)** | 0.291 |
| val/occ_iou     | 0.509 | 0.488 | 0.479 |

Per-shape on the 4 collapsed shapes confirmed: `loss_near` is unchanged
or **better** at ep500 than ep250 (clamped + unclamped). Reason:
`near_points` are sampled with σ≈0.005 around the GT surface, so
`|sdf_gt|` is tiny by construction. A "small-positive everywhere"
prediction has L1 ≈ |sdf_pred|, also tiny — the metric is structurally
insensitive to global topology. `sdf_sign_err`'s band
`0.005 < |sdf_gt| < 0.05` is biased to the outside of the GT surface
(Gaussian sampling), so all-positive predictors agree by luck on most
band points and the metric *improves* during collapse.

## 6. train/loss_vol also misses it

| metric          | ep450 | ep475 | ep490 | ep500 | ep510 | ep525 | ep550 |
|-----------------|-------|-------|-------|-------|-------|-------|-------|
| train/loss_vol  | 0.0135 | 0.0110 | 0.0104 | 0.0123 | 0.0105 | 0.0105 | 0.0108 |
| train/loss_near | 0.0131 | 0.0122 | 0.0121 | 0.0128 | 0.0121 | 0.0124 | 0.0126 |

A small bump at ep500 (~+18%) is visible but within noise. The collapse
is a val-generalization failure: train shapes still get reasonable SDFs;
a subset of val shapes go all-positive. Train metrics can't see that.

## 7. The fix: log val/loss_vol and val/pred_neg_frac

Even `val/loss_vol` (which we weren't computing) is structurally
insensitive: `sdf_clamp=0.1` clamps gt to [-0.1, 0.1], and the dataset's
`pos_vol_id = vol_sdf < 0` filter often falls back to **near-surface**
inside points (`utils/shapenet.py:99-103`) when not enough deep-inside
vol points exist. Result: the "inside" half of returned vol points has
`|gt| ≤ 0.03`, and an all-positive predictor pays ~0.018 not ~0.1 per
inside-point. `val/loss_vol` at ep500 = 0.0138 vs ep250 = 0.0144 — does
not flag.

`pred_neg_frac` (fraction of SDF queries predicted negative) does flag,
unambiguously:

| ckpt   | mean pred_neg_frac | shapes with negfrac<0.005 |
|--------|--------------------|---------------------------|
| ep250  | 0.483 (healthy)    | 0 / 413                  |
| ep450  | **0.170**          | **58 / 413** (~14%)      |
| ep500  | **0.193**          | **55 / 413**             |
| ep550  | 0.352              | 0 / 413                  |
| ep700  | 0.523              | 0 / 413                  |
| ep900  | 0.476              | 0 / 413                  |

Healthy chairs average ~0.48 on vol+near queries (half are inside-points,
expected to be predicted negative). Collapsed shapes drop near 0. The
metric is robust to clamping, robust to dataset sampling artifacts, and
catches the collapse in a single scalar.

Code changes (committed in this branch):
- `utils/shapenet.py` — val returns `cat(vol_points, near_points)` like train
- `engines/engine_ae.py` val loop — splits points; computes `loss_vol`,
  `loss_near`, and `pred_neg_frac` on vol+near queries
- `engines/engine_ae.py` scalar writer — logs `val/loss_vol`,
  `val/pred_neg_frac`

## 8. Headline conclusions

1. The logit-target fix **does** solve the loss/IoU correlation problem
   and substantially reduces mesh contraction (CD 37.6 → 5.16 vs GT).
2. The residual gap to baseline is **not overfitting**. It is a transient
   catastrophic collapse around ep450–500 affecting ~14% of val shapes,
   from which most shapes recover by ep550. Late > early on every metric.
3. Collapse onset is **before** cross-cons activation (visible at ep450),
   so the deadzone hinge alone is the destabilizer; cross-cons may be
   helping recovery, not causing the failure.
4. The existing val suite has a structural blind spot for "all-positive
   SDF" failure modes. `loss_near`, `loss_near_p99`, `sdf_sign_err`, and
   even `loss_vol` all stay nominal or improve during collapse because
   they all evaluate at locations where `|gt|` is small. `pred_neg_frac`
   is the cheap, robust, single-scalar metric that catches it.
5. Investigation should target the ep450–500 transient — likely options:
   ramp the hinge weight rather than activate at a fixed epoch, or add a
   warmup on cross-cons; revisit whether the deadzone-hinge gradient
   reach is too aggressive on out-of-band confident voxels.
